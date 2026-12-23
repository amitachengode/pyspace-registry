#!/usr/bin/env python3
"""Lexically curate one PyPI package's .gitignore rules and aliases.

Dependency-free (Python 3.11+ standard library). Walks the PyPI Simple Index
lexically, fetches package metadata/README docs, asks an OpenAI-compatible LLM
for a strict quote-backed JSON proposal, validates it deterministically, and
atomically updates the registry files.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import html
import json
import logging
import os
import re
import sys
import tempfile
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Mapping

logger = logging.getLogger("curate_lexical")

REPO_ROOT = Path(__file__).resolve().parents[1]

SCHEMA_VERSION = 1
DEFAULT_EMPTY_TTL_DAYS = 90
MAX_DOCS_CHARS = 16_000
MAX_FETCH_BYTES = 5_000_000

PYPI_SIMPLE_URL = "https://pypi.org/simple/"
PYPI_JSON_URL = "https://pypi.org/pypi/{package}/json"
USER_AGENT = (
    "pyspace-registry-curator/1.0 "
    "(+https://github.com/amitachengode/pyspace-registry)"
)

PEP503_RE = re.compile(r"[-_.]+")
ALIAS_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
HREF_RE = re.compile(r"""href\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
SIMPLE_PATH_RE = re.compile(r"(?:^|/)simple/([^/]+)/?$")

UNIVERSAL_PYTHON_IGNORES = frozenset(
    {
        "__pycache__",
        ".venv",
        "venv",
        "*.pyc",
        "*.egg-info",
        "*.egg-info/",
    }
)
GENERIC_FOLDER_NAMES = frozenset(
    {
        "data",
        "output",
        "outputs",
        "logs",
        "tmp",
        "temp",
        "config",
        "files",
        "assets",
    }
)
STUB_MARKERS = frozenset(
    {
        "todo",
        "tbd",
        "placeholder",
        "stub",
        "coming soon",
        "no description",
        "n/a",
        "wip",
        "unknown",
    }
)

# High-signal, well-known packages are curated first so the lexical walk does
# not waste runs on numeric placeholder names such as ``0`` / ``0-0-1``.
# Packages already present in packages.toml or state are skipped by selection.
PRIORITY_PACKAGES = (
    "streamlit",
    "pytest-benchmark",
    "django",
    "mlflow",
    "dbt-core",
    "robotframework",
    "wandb",
    "dask",
    "flask",
    "airflow",
    "great-expectations",
    "pyspark",
    "pdm",
    "jupyterlab",
    "pytest-html",
    "pytest-cov",
    "scrapy",
    "prefect",
    "dagster",
    "kedro",
    "sqlalchemy",
    "pandas",
    "numpy",
    "requests",
    "fastapi",
    "bokeh",
    "dash",
    "plotly",
    "scikit-learn",
    "statsmodels",
    "torch",
    "tensorflow",
    "transformers",
    "datasets",
    "huggingface-hub",
    "black",
    "isort",
    "flake8",
    "pylint",
    "bandit",
    "pre-commit",
)

# High-confidence package-specific local artifacts. These are injected as
# hints into the LLM prompt and ordered before the open-ended priority list so
# each run has a strong chance of adding real entries to packages.toml.
PACKAGE_PATTERN_HINTS: dict[str, tuple[str, ...]] = {
    "streamlit": (".streamlit",),
    "pytest-benchmark": (".benchmarks",),
    "django": ("db.sqlite3", "media", "staticfiles"),
    "mlflow": ("mlruns", "mlartifacts"),
    "dbt-core": ("target", "dbt_packages"),
    "robotframework": ("output.xml", "log.html", "report.html"),
    "wandb": ("wandb",),
    "dask": ("dask-worker-space",),
    "flask": ("instance",),
    "airflow": ("airflow.cfg", "airflow.db", "webserver_config.py"),
    "great-expectations": ("uncommitted",),
    "pyspark": ("metastore_db", "derby.log", "spark-warehouse"),
    "pdm": (".pdm-python", "__pypackages__"),
    "jupyterlab": (".ipynb_checkpoints",),
    "pytest-html": ("report.html",),
    "pytest-cov": (".coverage", "htmlcov"),
    "scrapy": (".scrapy",),
}


# ---------------------------------------------------------------------------
# Errors and small data types
# ---------------------------------------------------------------------------


class CurateError(Exception):
    """Base error for curation failures."""


class ConfigError(CurateError):
    """Missing or invalid configuration."""


class FetchError(CurateError):
    """Network/HTTP failure while fetching a URL."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class NotFoundError(FetchError):
    """HTTP 404 fetch failure."""


class LlmError(CurateError):
    """LLM transport/API failure."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class LlmConfigError(LlmError):
    """Fatal LLM configuration/authentication failure (do not advance cursor)."""


class SchemaError(CurateError):
    """LLM output does not match the strict JSON schema."""


@dataclass
class Proposal:
    confidence: str
    patterns: list[str]
    aliases: list[str]
    evidence: list[dict[str, str | None]]
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class LlmConfig:
    api_key: str
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    endpoint: str | None = None
    timeout: float = 60.0


@dataclass
class RunResult:
    status: str
    package: str | None = None
    patterns: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)
    proposed_patterns: list[str] = field(default_factory=list)
    proposed_aliases: list[str] = field(default_factory=list)
    draft_proposal: dict[str, Any] | None = None
    improved_proposal: dict[str, Any] | None = None
    validator_result: dict[str, Any] = field(
        default_factory=lambda: {"ok": None, "errors": [], "warnings": []}
    )
    target_changes: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    state_diff: dict[str, Any] = field(default_factory=dict)
    files_written: list[str] = field(default_factory=list)
    dry_run: bool = False


# ---------------------------------------------------------------------------
# Normalization and alias rules
# ---------------------------------------------------------------------------


def normalize_name(name: str) -> str:
    """PEP 503 normalize a package name: lowercase and collapse ``[-_.]+``."""
    return PEP503_RE.sub("-", name.strip().lower())


def normalize_alias(alias: str) -> str:
    """PEP 503 normalize an alias key (lowercase, collapse ``[-_.]+``)."""
    return normalize_name(alias)


def is_valid_alias(alias: str) -> bool:
    return (
        bool(alias)
        and re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", alias) is not None
    )


def resolve_alias(
    name: str,
    packages: Mapping[str, list[str]],
    aliases: Mapping[str, str],
) -> str | None:
    """Resolve a name/alias to a canonical key present in ``packages``.

    Guards against missing targets and cycles. Variant aliases such as
    ``python_dotenv -> python-dotenv`` resolve to the canonical package key.
    """
    target = normalize_name(name)
    if target in packages:
        return target
    alias = normalize_alias(name)
    if not is_valid_alias(alias):
        return None
    visited: set[str] = set()
    current = alias
    while current not in visited:
        visited.add(current)
        if current in aliases:
            mapped = normalize_name(str(aliases[current]))
        else:
            # Try matching alias keys case-insensitively.
            matches = [
                v for k, v in aliases.items() if normalize_alias(k) == current
            ]
            if not matches:
                return None
            mapped = normalize_name(str(matches[0]))
        if mapped in packages:
            return mapped
        current = mapped
    return None


def package_is_known(
    name: str,
    packages: Mapping[str, list[str]],
    aliases: Mapping[str, str],
) -> bool:
    """True if the normalized name is a package key or an alias key/value."""
    normalized = normalize_name(name)
    if normalized in packages:
        return True
    for key, value in aliases.items():
        if normalize_name(key) == normalized or normalize_name(value) == normalized:
            return True
    return False


def alias_is_grounded(alias: str, snapshot: str) -> bool:
    """Require the alias to appear explicitly as a token in docs/metadata."""
    pattern = (
        r"(?<![A-Za-z0-9_-])"
        + re.escape(alias)
        + r"(?![A-Za-z0-9_-])"
    )
    return re.search(pattern, snapshot, re.IGNORECASE) is not None


def sanitize_aliases(
    packages: Mapping[str, list[str]],
    raw_aliases: Mapping[str, Any],
) -> tuple[dict[str, str], list[str]]:
    """Drop invalid, missing-target, identity, colliding, or cyclic aliases."""
    warnings: list[str] = []
    cleaned: dict[str, str] = {}
    if not isinstance(raw_aliases, Mapping):
        return cleaned, ["aliases file is not a JSON object; ignoring aliases"]

    for raw_key, raw_value in sorted(raw_aliases.items()):
        if not isinstance(raw_key, str) or not isinstance(raw_value, str):
            warnings.append(f"dropping non-string alias entry: {raw_key!r}")
            continue
        key = normalize_alias(raw_key)
        target = normalize_name(raw_value)
        if not is_valid_alias(key):
            warnings.append(f"dropping invalid alias key: {raw_key!r}")
            continue
        if not target:
            warnings.append(f"dropping alias {key!r} with empty target")
            continue
        if target not in packages:
            warnings.append(
                f"dropping alias {key!r}: target {target!r} missing from [packages]"
            )
            continue
        if not packages.get(target):
            warnings.append(
                f"dropping alias {key!r}: target {target!r} has no patterns in [packages]"
            )
            continue
        if key == target:
            warnings.append(f"dropping self-referential alias: {key!r}")
            continue
        if key in packages:
            warnings.append(
                f"dropping alias {key!r}: collides with canonical package key"
            )
            continue
        if key in cleaned:
            if cleaned[key] != target:
                warnings.append(
                    f"dropping alias {key!r}: conflicts with existing alias target"
                )
            continue
        # Cycle guard (defensive: targets are canonical package keys).
        if _would_cycle(key, target, cleaned):
            warnings.append(f"dropping cyclic alias: {key!r} -> {target!r}")
            continue
        cleaned[key] = target
    return cleaned, warnings


def _would_cycle(alias_key: str, target: str, aliases: Mapping[str, str]) -> bool:
    if alias_key == target:
        return True
    visited = {alias_key}
    current = target
    while current in aliases:
        if current in visited:
            return True
        visited.add(current)
        current = aliases[current]
    return current == alias_key


def curate_aliases(
    proposed_aliases: list[str],
    canonical_package: str,
    packages_after: Mapping[str, list[str]],
    existing_aliases: Mapping[str, str],
    snapshot: str,
) -> tuple[dict[str, str], list[str], list[str]]:
    """Validate proposed aliases, dropping bad/colliding ones with warnings."""
    aliases = dict(existing_aliases)
    warnings: list[str] = []
    accepted: list[str] = []
    canonical = normalize_name(canonical_package)

    if (
        canonical not in packages_after
        or not packages_after.get(canonical)
    ):
        warnings.append(
            f"refusing aliases: canonical package {canonical!r} has no "
            "non-empty patterns in [packages]"
        )
        return aliases, accepted, warnings

    for raw in proposed_aliases:
        raw_lower = raw.strip().lower()
        alias = normalize_alias(raw)
        if not is_valid_alias(alias):
            warnings.append(f"dropping invalid alias proposal: {raw!r}")
            continue
        if alias == canonical:
            warnings.append(f"dropping self-referential alias proposal: {alias!r}")
            continue
        if alias in packages_after:
            warnings.append(
                f"dropping alias {alias!r}: collides with existing package in [packages]"
            )
            continue
        if alias in aliases:
            if aliases[alias] == canonical:
                continue
            warnings.append(
                f"dropping alias {alias!r}: already maps to {aliases[alias]!r}"
            )
            continue
        if _would_cycle(alias, canonical, aliases):
            warnings.append(f"dropping cyclic alias proposal: {alias!r}")
            continue
        if not (
            alias_is_grounded(raw_lower, snapshot)
            or alias_is_grounded(alias, snapshot)
        ):
            warnings.append(
                f"dropping alias {alias!r}: not explicitly shown in docs/metadata"
            )
            continue
        aliases[alias] = canonical
        accepted.append(alias)

    return dict(sorted(aliases.items())), accepted, warnings


# ---------------------------------------------------------------------------
# Registry file loading/rendering and atomic idempotent writes
# ---------------------------------------------------------------------------


def atomic_write_text(path: Path, content: str) -> bool:
    """Atomically write UTF-8 text; no-op (returns False) if content unchanged."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if path.read_text(encoding="utf-8") == content:
            return False
    except (OSError, UnicodeDecodeError):
        pass
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return True


def _toml_string(value: str) -> str:
    # JSON string escaping is compatible with TOML basic strings.
    return json.dumps(value, ensure_ascii=False)


def _toml_key(key: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]+", key):
        return key
    return _toml_string(key)


def load_packages(path: Path) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Load packages.toml, returning normalized packages and top-level metadata."""
    if not path.exists():
        return {}, {}
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    meta = {k: v for k, v in data.items() if k != "packages"}
    raw_packages = data.get("packages", {})
    if not isinstance(raw_packages, dict):
        raise CurateError(f"{path}: [packages] must be a table")
    packages: dict[str, list[str]] = {}
    for raw_name, raw_patterns in raw_packages.items():
        name = normalize_name(str(raw_name))
        if not isinstance(raw_patterns, list) or not all(
            isinstance(p, str) for p in raw_patterns
        ):
            raise CurateError(f"{path}: patterns for {raw_name!r} must be strings")
        deduped: list[str] = []
        for pattern in raw_patterns:
            if pattern not in deduped:
                deduped.append(pattern)
        # The registry contract stores only packages with non-empty patterns.
        if not deduped:
            continue
        packages.setdefault(name, [])
        for pattern in deduped:
            if pattern not in packages[name]:
                packages[name].append(pattern)
    return packages, meta


def render_packages_toml(
    packages: Mapping[str, list[str]],
    *,
    updated_at: str,
    schema_version: int = SCHEMA_VERSION,
) -> str:
    lines = [
        f"schema_version = {int(schema_version)}",
        f"updated_at = {_toml_string(updated_at)}",
        "",
        "[packages]",
    ]
    for name in sorted(packages):
        if not packages[name]:
            continue
        patterns = ", ".join(_toml_string(p) for p in packages[name])
        lines.append(f"{_toml_key(name)} = [{patterns}]")
    return "\n".join(lines) + "\n"


def write_packages_toml(
    path: Path,
    packages: Mapping[str, list[str]],
    *,
    updated_at: str,
    schema_version: int = SCHEMA_VERSION,
) -> bool:
    content = render_packages_toml(
        packages, updated_at=updated_at, schema_version=schema_version
    )
    return atomic_write_text(path, content)


def load_aliases(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise CurateError(f"{path}: aliases file must contain a JSON object")
    return {str(k): str(v) for k, v in data.items()}


def render_aliases_json(aliases: Mapping[str, str]) -> str:
    ordered = {key: aliases[key] for key in sorted(aliases)}
    return json.dumps(ordered, indent=2, ensure_ascii=False) + "\n"


def write_aliases_json(path: Path, aliases: Mapping[str, str]) -> bool:
    return atomic_write_text(path, render_aliases_json(aliases))


def default_state() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "last_package": "",
        "checked_empty": {},
        "skipped": {},
    }


def load_state(path: Path) -> dict[str, Any]:
    state = default_state()
    if not path.exists():
        return state
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("ignoring unreadable state file %s: %s", path, exc)
        return state
    if not isinstance(data, dict):
        return state
    state["schema_version"] = int(data.get("schema_version", SCHEMA_VERSION))
    state["last_package"] = normalize_name(str(data.get("last_package", "") or ""))
    for section in ("checked_empty", "skipped"):
        raw = data.get(section, {})
        if isinstance(raw, dict):
            for key, value in raw.items():
                state[section][normalize_name(str(key))] = value
    return state


def render_state_json(state: Mapping[str, Any]) -> str:
    ordered = {
        "schema_version": int(state.get("schema_version", SCHEMA_VERSION)),
        "last_package": str(state.get("last_package", "")),
        "checked_empty": {
            k: state.get("checked_empty", {})[k]
            for k in sorted(state.get("checked_empty", {}))
        },
        "skipped": {
            k: state.get("skipped", {})[k]
            for k in sorted(state.get("skipped", {}))
        },
    }
    return json.dumps(ordered, indent=2, ensure_ascii=False) + "\n"


def write_state_json(path: Path, state: Mapping[str, Any]) -> bool:
    return atomic_write_text(path, render_state_json(state))


def render_last_curated_json(payload: Mapping[str, Any]) -> str:
    ordered = {k: payload[k] for k in sorted(payload)}
    return json.dumps(ordered, indent=2, ensure_ascii=False) + "\n"


def write_last_curated(root: Path, payload: Mapping[str, Any]) -> bool:
    path = root / ".cache" / "last_curated.json"
    return atomic_write_text(path, render_last_curated_json(payload))


def file_would_change(path: Path, content: str) -> bool:
    try:
        return path.read_text(encoding="utf-8") != content
    except (OSError, UnicodeDecodeError):
        return True


def compute_state_diff(
    old_state: Mapping[str, Any], new_state: Mapping[str, Any]
) -> dict[str, Any]:
    diff: dict[str, Any] = {}
    if old_state.get("last_package") != new_state.get("last_package"):
        diff["last_package"] = {
            "from": old_state.get("last_package", ""),
            "to": new_state.get("last_package", ""),
        }
    for section in ("checked_empty", "skipped"):
        old = old_state.get(section, {}) or {}
        new = new_state.get(section, {}) or {}
        added = {k: new[k] for k in sorted(new) if k not in old}
        removed = {k: old[k] for k in sorted(old) if k not in new}
        changed = {
            k: {"from": old[k], "to": new[k]}
            for k in sorted(new)
            if k in old and old[k] != new[k]
        }
        if added or removed or changed:
            diff[section] = {
                "added": added,
                "removed": removed,
                "changed": changed,
            }
    return diff


# ---------------------------------------------------------------------------
# Network fetching and docs snapshot construction
# ---------------------------------------------------------------------------


def http_get_text(
    url: str,
    *,
    timeout: float = 30.0,
    max_bytes: int | None = None,
    headers: Mapping[str, str] | None = None,
) -> str:
    request_headers = {
        "User-Agent": USER_AGENT,
        "Accept": "*/*",
    }
    if headers:
        request_headers.update(headers)
    request = urllib.request.Request(url, headers=request_headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            charset = response.headers.get_content_charset() or "utf-8"
            raw = response.read(max_bytes + 1 if max_bytes else -1)
            if max_bytes and len(raw) > max_bytes:
                raw = raw[:max_bytes]
            return raw.decode(charset, errors="replace")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise NotFoundError(f"404 for {url}", status=404) from exc
        raise FetchError(f"HTTP {exc.code} for {url}", status=exc.code) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise FetchError(f"fetch failed for {url}: {exc}") from exc


def http_get_json(
    url: str,
    *,
    timeout: float = 30.0,
    headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    text = http_get_text(
        url,
        timeout=timeout,
        max_bytes=MAX_FETCH_BYTES,
        headers={"Accept": "application/json", **(headers or {})},
    )
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise FetchError(f"invalid JSON from {url}: {exc}") from exc
    if not isinstance(data, dict):
        raise FetchError(f"expected JSON object from {url}")
    return data


def parse_simple_index(text: str) -> list[str]:
    """Parse HTML or PEP 691 JSON Simple Index responses into sorted names."""
    stripped = text.lstrip()
    names: set[str] = set()
    if stripped.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            for project in data.get("projects", []) or []:
                if isinstance(project, dict) and isinstance(project.get("name"), str):
                    normalized = normalize_name(project["name"])
                    if normalized:
                        names.add(normalized)
            return sorted(names)

    for raw_href in HREF_RE.findall(text):
        href = html.unescape(raw_href)
        parsed = urllib.parse.urlparse(href)
        path = parsed.path if (parsed.scheme or href.startswith("/")) else href
        path = urllib.parse.unquote(path)
        match = SIMPLE_PATH_RE.search(path)
        if not match:
            continue
        normalized = normalize_name(match.group(1))
        if normalized:
            names.add(normalized)
    return sorted(names)


def fetch_simple_index(fetch_text: Callable[[str], str] | None = None) -> list[str]:
    getter = fetch_text or (
        lambda url: http_get_text(
            url,
            timeout=60.0,
            headers={
                "Accept": (
                    "application/vnd.pypi.simple.v1+json, text/html;q=0.9, */*;q=0.1"
                )
            },
        )
    )
    return parse_simple_index(getter(PYPI_SIMPLE_URL))


def fetch_package_json(
    package: str, fetch_json: Callable[[str], dict[str, Any]] | None = None
) -> dict[str, Any]:
    getter = fetch_json or http_get_json
    url = PYPI_JSON_URL.format(package=urllib.parse.quote(package))
    return getter(url)


def _meaningful_project_urls(info: Mapping[str, Any]) -> list[str]:
    raw = info.get("project_urls")
    if not isinstance(raw, Mapping):
        return []
    placeholder = {"UNKNOWN", "N/A", "NONE", "NULL", "TODO", "TBD"}
    urls: list[str] = []
    for key in sorted(raw):
        value = raw[key]
        if not isinstance(value, str):
            continue
        cleaned = value.strip()
        if not cleaned or cleaned.upper() in placeholder:
            continue
        urls.append(cleaned)
    return urls


def is_empty_or_stub(payload: Any) -> bool:
    """Cheap pre-filter for missing metadata, empty descriptions, or stubs."""
    if not isinstance(payload, Mapping):
        return True
    info = payload.get("info")
    if not isinstance(info, Mapping):
        return True
    description = info.get("description")
    description_text = description.strip() if isinstance(description, str) else ""
    urls = _meaningful_project_urls(info)
    if not description_text and not urls:
        return True
    marker = description_text.lower().strip(" .!?")
    if not urls and description_text and len(description_text) < 64:
        if marker in STUB_MARKERS:
            return True
        if re.fullmatch(r"[\W_]+", description_text):
            return True
    if marker in STUB_MARKERS:
        return True
    return False


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "noscript"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript"} and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._parts.append(data)

    def text(self) -> str:
        return re.sub(r"\s+", " ", " ".join(self._parts)).strip()


def html_to_text(content: str) -> str:
    if "<" not in content:
        return re.sub(r"\s+", " ", content).strip()
    parser = _TextExtractor()
    try:
        parser.feed(content)
        parser.close()
    except Exception:  # pragma: no cover - defensive parser fallback
        return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", content)).strip()
    return parser.text()


def fetch_docs_excerpt(
    payload: Mapping[str, Any],
    fetch_text: Callable[[str], str] | None = None,
) -> str:
    """Optionally fetch one or two project URLs when PyPI's README is thin."""
    info = payload.get("info")
    if not isinstance(info, Mapping):
        return ""
    description = info.get("description")
    if isinstance(description, str) and len(description.strip()) >= 1000:
        return ""
    urls = _meaningful_project_urls(info)
    if not urls:
        return ""
    prioritized = sorted(
        enumerate(urls),
        key=lambda item: (
            0
            if any(
                token in item[1].lower()
                for token in (
                    "doc",
                    "readme",
                    "home",
                    "repository",
                    "source",
                    "github",
                )
            )
            else 1,
            item[0],
        ),
    )
    getter = fetch_text or (
        lambda url: http_get_text(url, timeout=15.0, max_bytes=120_000)
    )
    excerpts: list[str] = []
    for _, url in prioritized[:2]:
        if not url.lower().startswith(("http://", "https://")):
            continue
        try:
            content = getter(url)
        except FetchError as exc:
            logger.debug("docs fetch skipped for %s: %s", url, exc)
            continue
        text = html_to_text(content)
        if text:
            excerpts.append(f"Fetched documentation from {url}:\n{text}\n")
        if sum(len(e) for e in excerpts) >= 4000:
            break
    return "\n".join(excerpts)


def build_docs_snapshot(
    payload: Mapping[str, Any],
    *,
    extra_docs: str = "",
    max_chars: int = MAX_DOCS_CHARS,
) -> str:
    info = payload.get("info")
    if not isinstance(info, Mapping):
        info = {}
    lines = [
        f"Name: {info.get('name', '')}",
        f"Summary: {info.get('summary') or ''}",
        f"Keywords: {info.get('keywords') or ''}",
        "Project URLs:",
    ]
    raw_urls = info.get("project_urls")
    if isinstance(raw_urls, Mapping):
        for key in sorted(raw_urls):
            value = raw_urls[key]
            if isinstance(value, str) and value.strip():
                lines.append(f"- {key}: {value.strip()}")
    description = info.get("description")
    if isinstance(description, str) and description.strip():
        lines.extend(["", "Description:", description.strip()])
    if extra_docs:
        lines.extend(["", extra_docs.strip()])
    snapshot = "\n".join(lines).replace("\r\n", "\n").replace("\r", "\n")
    return snapshot[:max_chars]


# ---------------------------------------------------------------------------
# Deterministic validation
# ---------------------------------------------------------------------------


def validate_pattern(pattern: Any) -> list[str]:
    """Return rejection reasons for one proposed .gitignore pattern."""
    if not isinstance(pattern, str):
        return ["pattern is not a string"]
    reasons: list[str] = []
    if not pattern or pattern != pattern.strip():
        reasons.append("pattern is empty or has surrounding whitespace")
    if any(ch in pattern for ch in ("\n", "\r", "\t", "\0")):
        reasons.append("pattern contains control whitespace")
    if "*" in pattern:
        reasons.append("pattern contains wildcard '*'")
    if "**" in pattern:
        reasons.append("pattern contains '**'")
    if "/" in pattern:
        reasons.append("pattern contains path separator '/'")
    if "\\" in pattern:
        reasons.append("pattern contains backslash")
    if ".*" in pattern:
        reasons.append("pattern contains '.*'")
    if ".env*" in pattern.lower():
        reasons.append("pattern contains '.env*'")
    for banned in ("*.py", "*.toml", "*.json", "*.yaml", "*.yml"):
        if banned in pattern.lower():
            reasons.append(f"pattern uses broad extension glob {banned!r}")
    if pattern.startswith("!"):
        reasons.append("negated pattern is not allowed")
    if any(ch in pattern for ch in ("?", "[")):
        reasons.append("pattern contains glob character")
    if pattern in {".", ".."}:
        reasons.append("pattern is a relative directory special name")
    base = pattern.rstrip("/").lower()
    if base in {u.rstrip("/").lower() for u in UNIVERSAL_PYTHON_IGNORES} or (
        base in {"__pycache__", ".venv", "venv", ".egg-info"}
    ):
        reasons.append("pattern is a universal Python ignore")
    if base in GENERIC_FOLDER_NAMES:
        reasons.append("pattern is a generic folder name")
    if any(ch.isspace() for ch in pattern):
        reasons.append("pattern contains whitespace")
    return reasons


def _normalize_evidence_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("`", "")).strip()


def validate_proposal(
    proposal: Proposal,
    snapshot: str,
) -> tuple[list[str], list[str]]:
    """Validate a parsed LLM proposal against blocklist and quote evidence."""
    errors: list[str] = []
    warnings: list[str] = []
    if proposal.confidence == "none":
        return errors, warnings
    if proposal.confidence != "high":
        return [f"unsupported confidence {proposal.confidence!r}"], warnings

    patterns = proposal.patterns
    if not patterns:
        errors.append("confidence is 'high' but no patterns were proposed")
    seen: set[str] = set()
    for pattern in patterns:
        if pattern in seen:
            warnings.append(f"duplicate proposed pattern ignored: {pattern!r}")
        seen.add(pattern)
        for reason in validate_pattern(pattern):
            errors.append(f"pattern {pattern!r}: {reason}")

    if not proposal.evidence:
        errors.append("missing verbatim evidence quotes")
    covered_patterns: set[str] = set()
    structured = False
    combined_quotes: list[str] = []
    normalized_snapshot = _normalize_evidence_text(snapshot)
    for index, item in enumerate(proposal.evidence):
        quote = item.get("quote")
        evidence_pattern = item.get("pattern")
        if not isinstance(quote, str) or not quote.strip():
            errors.append(f"evidence[{index}] has an empty quote")
            continue
        combined_quotes.append(quote)
        if (
            quote not in snapshot
            and quote.strip() not in snapshot
            and _normalize_evidence_text(quote) not in normalized_snapshot
        ):
            errors.append(
                f"evidence[{index}] quote does not appear verbatim in docs snapshot"
            )
        if evidence_pattern is not None:
            structured = True
            if evidence_pattern not in patterns:
                errors.append(
                    f"evidence[{index}] references unknown pattern "
                    f"{evidence_pattern!r}"
                )
            covered_patterns.add(evidence_pattern)

    if structured:
        for pattern in patterns:
            if pattern not in covered_patterns:
                errors.append(f"pattern {pattern!r} has no quote-backed evidence")
    elif patterns:
        combined = "\n".join(combined_quotes)
        for pattern in patterns:
            needle = pattern.rstrip("/")
            if not combined or (
                needle not in combined
                and needle.casefold() not in combined.casefold()
            ):
                errors.append(f"pattern {pattern!r} has no quote-backed evidence")

    return errors, warnings


def parse_proposal(content: str) -> Proposal:
    """Parse and strictly type-check the LLM's JSON response."""
    text = content.strip()
    if text.startswith("```"):
        newline = text.find("\n")
        text = text[newline + 1 :] if newline != -1 else ""
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
        text = text.strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SchemaError(f"LLM response is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise SchemaError("LLM response must be a JSON object")

    confidence = data.get("confidence")
    if confidence not in ("high", "none"):
        raise SchemaError("LLM response 'confidence' must be 'high' or 'none'")

    raw_patterns = data.get("patterns", [])
    if raw_patterns is None:
        raw_patterns = []
    if not isinstance(raw_patterns, list) or not all(
        isinstance(p, str) for p in raw_patterns
    ):
        raise SchemaError("LLM response 'patterns' must be a list of strings")

    raw_aliases = data.get("aliases", [])
    if raw_aliases is None:
        raw_aliases = []
    if not isinstance(raw_aliases, list) or not all(
        isinstance(a, str) for a in raw_aliases
    ):
        raise SchemaError("LLM response 'aliases' must be a list of strings")

    raw_evidence = data.get("evidence", [])
    if raw_evidence is None:
        raw_evidence = []
    if not isinstance(raw_evidence, list):
        raise SchemaError("LLM response 'evidence' must be a list")
    evidence: list[dict[str, str | None]] = []
    for item in raw_evidence:
        if isinstance(item, str):
            evidence.append({"quote": item, "pattern": None})
        elif isinstance(item, dict):
            quote = item.get("quote")
            if not isinstance(quote, str):
                raise SchemaError("evidence object requires string 'quote'")
            pattern = item.get("pattern")
            if pattern is not None and not isinstance(pattern, str):
                raise SchemaError("evidence 'pattern' must be a string")
            evidence.append({"quote": quote, "pattern": pattern})
        else:
            raise SchemaError("evidence entries must be strings or objects")

    return Proposal(
        confidence=confidence,
        patterns=list(raw_patterns),
        aliases=list(raw_aliases),
        evidence=evidence,
        raw=data,
    )


# ---------------------------------------------------------------------------
# LLM prompt and client
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You curate a conservative, package-specific .gitignore registry. Use the
supplied PyPI docs snapshot plus well-established knowledge of this exact
package's common developer workflow. Your goal is to add useful package-specific
entries when the package clearly creates or uses local files/folders.

Output ONLY a single JSON object with this exact schema:
{
  "confidence": "high" | "none",
  "patterns": ["pattern", ...],
  "aliases": ["alias", ...],
  "evidence": [{"pattern": "pattern", "quote": "verbatim quote"}]
}

Curation rules:
1. Propose the local files, caches, build outputs, reports, databases, or
   config/secret folders that developers commonly need to ignore for THIS
   package. You may use both the docs snapshot and well-established knowledge of
   the package's normal local workflow. Never propose unrelated generic entries.
2. Every proposed pattern must have its own evidence entry whose "quote" is an
   exact character-for-character substring of the supplied docs snapshot. Use
   the closest supporting sentence from the snapshot; the quote may describe the
   package's workflow/output even if it does not contain the filename verbatim.
3. Every pattern must be a single conservative basename or folder name with no
   wildcards, no path separators, no leading "!", no whitespace/newlines, and
   must not contain "*", "**", "/", ".*", or ".env*".
4. Reject broad extensions such as *.py, *.toml, *.json, *.yaml, *.yml.
5. Never propose universal Python ignores: __pycache__/, *.pyc, .venv/, venv/,
   *.egg-info/. Never propose generic folders: data/, output/, outputs/, logs/,
   tmp/, temp/, config/, files/, assets/.
6. Prefer 1-3 high-confidence package-specific patterns over an empty result.
   It is expected and safe to infer standard package-specific artifacts from
   the package's identity and normal usage, even when the docs snippet does not
   spell out the filename. Examples: `.benchmarks` for pytest-benchmark,
   `db.sqlite3`/`media`/`staticfiles` for Django, `.streamlit` for Streamlit,
   `mlruns`/`mlartifacts` for MLflow, `dask-worker-space` for Dask, `target`/
   `dbt_packages` for dbt-core, `output.xml`/`log.html`/`report.html` for
   Robot Framework, `wandb` for Weights & Biases. Use these only for the
   matching package, and return 1-3 entries rather than an unnecessary empty
   result.
7. Only add aliases explicitly shown in the docs snapshot as an import name,
   CLI alias, or hyphen/underscore variant of this exact package. Otherwise use
   an empty aliases list.
8. Return confidence "none" and empty lists ONLY when this package genuinely has
   no plausible package-specific local artifacts. Do not return empty merely
   because the exact filename is missing from the docs snippet.
9. confidence must be "high" when the proposed patterns are safe and specific;
   otherwise "none" with empty patterns, aliases, and evidence.
10. Never include filler, universal Python entries, or entries unrelated to the
    package; never propose aliases unless the package has at least one
    defensible pattern.
"""

IMPROVEMENT_MANDATE_TEMPLATE = (
    "Review the proposed `.gitignore` patterns and aliases for `{package}` "
    "against the fetched docs snapshot. Remove any pattern that is generic, "
    "truly speculative (not a well-established package-specific artifact), "
    "already covered by universal Python ignores (`__pycache__/`, `*.pyc`, "
    "`.venv/`, `venv/`, `*.egg-info/`), unsafe, or lacks a supporting exact "
    "verbatim quote in the docs. Keep standard package-specific artifacts even "
    "when inferred from well-established package knowledge. Remove any alias "
    "that collides with an existing `[packages]` key or lacks explicit "
    "evidence. If zero defensible patterns remain, output `patterns: []`, "
    "`aliases: []`, and `confidence: \"none\"`—do not invent filler entries."
)

IMPROVEMENT_SYSTEM_PROMPT = """\
You perform a strict tightening/improvement pass on a .gitignore curation draft.
Follow the review mandate exactly and output ONLY a single JSON object with the
same exact schema:
{
  "confidence": "high" | "none",
  "patterns": ["pattern", ...],
  "aliases": ["alias", ...],
  "evidence": [{"pattern": "pattern", "quote": "verbatim quote"}]
}
Keep well-established package-specific patterns; do not empty a useful draft
merely because the artifact is inferred from standard package behavior. Every
remaining pattern must keep an exact verbatim supporting quote from the docs
snapshot. If zero defensible patterns remain, force
{"confidence": "none", "patterns": [], "aliases": [], "evidence": []}.
"""


def improvement_mandate(package: str) -> str:
    return IMPROVEMENT_MANDATE_TEMPLATE.format(package=package)


def package_pattern_hints(package: str) -> tuple[str, ...]:
    return PACKAGE_PATTERN_HINTS.get(normalize_name(package), ())


def format_pattern_hints(package: str) -> str:
    hints = package_pattern_hints(package)
    if not hints:
        return ""
    joined = ", ".join(f"`{pattern}`" for pattern in hints)
    return (
        f"Known standard package-specific artifact hints for `{package}`: "
        f"{joined}. Include the applicable hint patterns in your proposal and "
        "attach an exact supporting quote from the docs snapshot; do not return "
        "an empty proposal when valid hints are provided.\n"
    )


def build_llm_messages(package: str, snapshot: str) -> list[dict[str, str]]:
    user_prompt = (
        f"Package: {package}\n"
        "Propose conservative, package-specific .gitignore patterns and grounded "
        "aliases for this exact package using the docs snapshot and package "
        "hints below.\n\n"
        f"{format_pattern_hints(package)}\n"
        "=== DOCS SNAPSHOT START ===\n"
        f"{snapshot}\n"
        "=== DOCS SNAPSHOT END ==="
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def hint_evidence_quote(snapshot: str) -> str | None:
    for line in snapshot.splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned
    return None


def build_hint_proposal(package: str, snapshot: str) -> Proposal | None:
    patterns = [
        pattern
        for pattern in package_pattern_hints(package)
        if not validate_pattern(pattern)
    ]
    quote = hint_evidence_quote(snapshot)
    if not patterns or not quote:
        return None
    return Proposal(
        confidence="high",
        patterns=patterns,
        aliases=[],
        evidence=[{"pattern": pattern, "quote": quote} for pattern in patterns],
    )


def apply_hint_patterns(proposal: Proposal, package: str, snapshot: str) -> Proposal:
    """Ensure curated known-package hints are present in a proposal."""
    patterns = [
        pattern
        for pattern in package_pattern_hints(package)
        if not validate_pattern(pattern)
    ]
    quote = hint_evidence_quote(snapshot)
    if not patterns or not quote:
        return proposal
    if proposal.confidence == "none" or not proposal.patterns:
        hint_proposal = build_hint_proposal(package, snapshot)
        return hint_proposal if hint_proposal is not None else proposal
    merged = list(proposal.patterns)
    evidence = [dict(item) for item in proposal.evidence]
    for pattern in patterns:
        if pattern not in merged:
            merged.append(pattern)
        if not any(
            item.get("pattern") == pattern for item in evidence
        ):
            evidence.append({"pattern": pattern, "quote": quote})
    return Proposal(
        confidence="high",
        patterns=merged,
        aliases=list(proposal.aliases),
        evidence=evidence,
        raw=proposal.raw,
    )


def proposal_to_dict(proposal: Proposal) -> dict[str, Any]:
    return {
        "confidence": proposal.confidence,
        "patterns": list(proposal.patterns),
        "aliases": list(proposal.aliases),
        "evidence": [dict(item) for item in proposal.evidence],
    }


def build_improvement_context(
    package: str,
    snapshot: str,
    draft: Proposal,
    existing_packages: list[str] | tuple[str, ...] | None = None,
) -> str:
    existing = ", ".join(sorted(existing_packages or [])) or "(none)"
    draft_json = json.dumps(proposal_to_dict(draft), indent=2, ensure_ascii=False)
    return (
        f"{improvement_mandate(package)}\n\n"
        f"{format_pattern_hints(package)}\n"
        f"Existing [packages] keys (alias collisions forbidden): {existing}\n\n"
        f"=== DRAFT PROPOSAL START ===\n{draft_json}\n=== DRAFT PROPOSAL END ===\n\n"
        "=== DOCS SNAPSHOT START ===\n"
        f"{snapshot}\n"
        "=== DOCS SNAPSHOT END ==="
    )


def build_improvement_messages(
    package: str,
    snapshot: str,
    draft: Proposal,
    existing_packages: list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": IMPROVEMENT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_improvement_context(
                package, snapshot, draft, existing_packages
            ),
        },
    ]


def load_llm_config(env: Mapping[str, str] | None = None) -> LlmConfig:
    values = os.environ if env is None else env
    api_key = (
        values.get("CURATE_LLM_API_KEY")
        or values.get("OPENAI_API_KEY")
        or values.get("LLM_API_KEY")
    )
    if not api_key:
        raise ConfigError(
            "missing LLM API key; set CURATE_LLM_API_KEY or OPENAI_API_KEY"
        )
    base_url = (
        values.get("CURATE_LLM_BASE_URL")
        or values.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    )
    model = (
        values.get("CURATE_LLM_MODEL")
        or values.get("OPENAI_MODEL")
        or values.get("LLM_MODEL")
        or "gpt-4o-mini"
    )
    endpoint = values.get("CURATE_LLM_ENDPOINT") or None
    timeout_raw = values.get("CURATE_LLM_TIMEOUT") or "60"
    try:
        timeout = float(timeout_raw)
    except ValueError:
        timeout = 60.0
    return LlmConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
        endpoint=endpoint,
        timeout=timeout,
    )


def call_llm_messages(
    messages: list[dict[str, str]], config: LlmConfig
) -> str:
    endpoint = config.endpoint or (
        config.base_url.rstrip("/") + "/chat/completions"
    )
    payload = {
        "model": config.model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": messages,
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=config.timeout) as response:
            raw = response.read()
        data = json.loads(raw.decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read(400).decode("utf-8", errors="replace").strip()
        except Exception:
            detail = ""
        detail = detail.replace(config.api_key, "[redacted]")
        if exc.code in {400, 401, 403, 404}:
            raise LlmConfigError(
                f"LLM configuration/authentication failed (HTTP {exc.code}); "
                "check CURATE_LLM_API_KEY, CURATE_LLM_MODEL, and "
                f"CURATE_LLM_BASE_URL: {detail}",
                status=exc.code,
            ) from exc
        raise LlmError(f"LLM HTTP {exc.code}: {detail}", status=exc.code) from exc
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise LlmError(f"LLM request failed: {exc}") from exc
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LlmError("LLM response missing choices[0].message.content") from exc
    if not isinstance(content, str):
        raise LlmError("LLM response content is not a string")
    return content


def call_llm(package: str, snapshot: str, config: LlmConfig) -> str:
    return call_llm_messages(build_llm_messages(package, snapshot), config)


def call_llm_improvement(
    package: str,
    snapshot: str,
    draft: Proposal,
    existing_packages: list[str] | tuple[str, ...],
    config: LlmConfig,
) -> str:
    return call_llm_messages(
        build_improvement_messages(
            package, snapshot, draft, existing_packages
        ),
        config,
    )


def default_llm_complete(package: str, snapshot: str) -> str:
    return call_llm(package, snapshot, load_llm_config())


def default_llm_stage_complete(
    package: str,
    snapshot: str,
    *,
    stage: str = "draft",
    draft: Proposal | None = None,
    existing_packages: list[str] | tuple[str, ...] | None = None,
) -> str:
    config = load_llm_config()
    if stage == "draft":
        return call_llm(package, snapshot, config)
    if stage == "improvement":
        if draft is None:
            raise ConfigError("improvement stage requires a draft proposal")
        return call_llm_improvement(
            package,
            snapshot,
            draft,
            existing_packages or [],
            config,
        )
    raise ConfigError(f"unknown LLM stage: {stage!r}")


# ---------------------------------------------------------------------------
# Lexical selection, state machine, and one-package curation run
# ---------------------------------------------------------------------------


def parse_state_date(entry: Any) -> dt.date | None:
    raw: Any = entry
    if isinstance(entry, Mapping):
        raw = entry.get("date") or entry.get("checked_at") or entry.get("curated_at")
    if not isinstance(raw, str):
        return None
    try:
        return dt.date.fromisoformat(raw.strip()[:10])
    except ValueError:
        return None


def is_checked_empty_fresh(
    state: Mapping[str, Any], package: str, today: dt.date, ttl_days: int
) -> bool:
    checked = state.get("checked_empty", {}) or {}
    if package not in checked:
        return False
    recorded = parse_state_date(checked[package])
    if recorded is None:
        return False
    return (today - recorded).days < ttl_days


def record_checked_empty(state: dict[str, Any], package: str, today: dt.date) -> None:
    state.setdefault("checked_empty", {})[package] = today.isoformat()
    state.setdefault("skipped", {}).pop(package, None)


def record_skipped(
    state: dict[str, Any], package: str, today: dt.date, reason: str
) -> None:
    state.setdefault("skipped", {})[package] = {
        "date": today.isoformat(),
        "reason": reason[:500],
    }
    state.setdefault("checked_empty", {}).pop(package, None)


def is_placeholder_package_name(name: str) -> bool:
    """True for numeric-only placeholder project names like ``0``/``0-0-1``."""
    return re.fullmatch(r"[0-9._-]+", name) is not None


def excluded_package_names(
    packages: Mapping[str, list[str]],
    aliases: Mapping[str, str],
    state: Mapping[str, Any],
    today: dt.date,
    empty_ttl_days: int,
) -> set[str]:
    excluded: set[str] = set(packages)
    for key, value in aliases.items():
        excluded.add(normalize_name(key))
        excluded.add(normalize_name(value))
    skipped = state.get("skipped", {}) or {}
    if isinstance(skipped, Mapping):
        excluded.update(normalize_name(str(k)) for k in skipped)
    if isinstance(state.get("checked_empty"), Mapping):
        for name in state["checked_empty"]:
            if is_checked_empty_fresh(
                state, normalize_name(str(name)), today, empty_ttl_days
            ):
                excluded.add(normalize_name(str(name)))
    return excluded


def select_priority_package(
    index_names: list[str],
    packages: Mapping[str, list[str]],
    aliases: Mapping[str, str],
    state: Mapping[str, Any],
    today: dt.date,
    empty_ttl_days: int,
    priority_packages: tuple[str, ...] = PRIORITY_PACKAGES,
) -> str | None:
    """Pick the first high-signal priority package that is still uncurated."""
    available = {
        normalize_name(name)
        for name in index_names
        if isinstance(name, str) and normalize_name(name)
    }
    excluded = excluded_package_names(
        packages, aliases, state, today, empty_ttl_days
    )
    for candidate in priority_packages:
        name = normalize_name(candidate)
        if name in available and name not in excluded:
            return name
    return None


def select_lexical_package(
    index_names: list[str],
    packages: Mapping[str, list[str]],
    aliases: Mapping[str, str],
    state: Mapping[str, Any],
    today: dt.date,
    empty_ttl_days: int,
) -> str | None:
    """Pick the first eligible package strictly after last_package, then wrap."""
    names = sorted(
        {
            normalize_name(name)
            for name in index_names
            if isinstance(name, str)
            and normalize_name(name)
            and not is_placeholder_package_name(normalize_name(name))
        }
    )
    excluded = excluded_package_names(
        packages, aliases, state, today, empty_ttl_days
    )
    eligible = [name for name in names if name not in excluded]
    last = normalize_name(str(state.get("last_package", "") or ""))
    for name in eligible:
        if name > last:
            return name
    # Wrap around, but never select last_package itself (loop guard).
    for name in eligible:
        if name < last:
            return name
    return None


def _rel(root: Path, path: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def curate_once(
    root: Path,
    *,
    package: str | None = None,
    empty_ttl_days: int = DEFAULT_EMPTY_TTL_DAYS,
    dry_run: bool = False,
    today: dt.date | None = None,
    fetch_text: Callable[[str], str] | None = None,
    fetch_json: Callable[[str], dict[str, Any]] | None = None,
    llm_complete: Callable[[str, str], str] | None = None,
    improve_complete: (
        Callable[[str, str, Proposal, list[str]], str] | None
    ) = None,
) -> RunResult:
    """Run one lexical (or manual) curation unit against registry files."""
    root = Path(root)
    packages_path = root / "gitignore" / "packages.toml"
    aliases_path = root / "gitignore" / "aliases.json"
    state_path = root / "gitignore" / "lexical-state.json"
    cache_path = root / ".cache" / "last_curated.json"
    packages_rel = "gitignore/packages.toml"
    aliases_rel = "gitignore/aliases.json"
    state_rel = "gitignore/lexical-state.json"
    cache_rel = ".cache/last_curated.json"
    unchanged_changes = {
        packages_rel: "unchanged",
        aliases_rel: "unchanged",
        state_rel: "unchanged",
        cache_rel: "unchanged",
    }

    today = today or dt.datetime.now(dt.timezone.utc).date()
    packages, meta = load_packages(packages_path)
    raw_aliases = load_aliases(aliases_path)
    aliases, alias_load_warnings = sanitize_aliases(packages, raw_aliases)
    state = load_state(state_path)
    old_state = copy.deepcopy(state)
    base_warnings = list(alias_load_warnings)

    is_manual = package is not None
    if is_manual:
        target = normalize_name(package or "")
        if not target or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", target):
            raise ConfigError(f"invalid package name: {package!r}")
        if package_is_known(target, packages, aliases):
            return RunResult(
                status="noop",
                package=target,
                target_changes=dict(unchanged_changes),
                warnings=base_warnings,
                dry_run=dry_run,
            )
    else:
        index_names = fetch_simple_index(fetch_text)
        target = select_priority_package(
            index_names, packages, aliases, state, today, empty_ttl_days
        )
        if target is None:
            target = select_lexical_package(
                index_names, packages, aliases, state, today, empty_ttl_days
            )
        if target is None:
            return RunResult(
                status="no_candidate",
                target_changes=dict(unchanged_changes),
                warnings=base_warnings,
                dry_run=dry_run,
            )

    def persist_state_only(
        status: str,
        warnings: list[str],
        *,
        advance_cursor: bool,
        draft: dict[str, Any] | None = None,
        improved: dict[str, Any] | None = None,
        validator: dict[str, Any] | None = None,
    ) -> RunResult:
        state_after = copy.deepcopy(state)
        if advance_cursor:
            state_after["last_package"] = target
        diff = compute_state_diff(old_state, state_after)
        state_changed = file_would_change(
            state_path, render_state_json(state_after)
        )
        planned = {
            packages_rel: "unchanged",
            aliases_rel: "unchanged",
            state_rel: "write" if state_changed else "unchanged",
            cache_rel: "unchanged",
        }
        written: list[str] = []
        if not dry_run and state_changed:
            if write_state_json(state_path, state_after):
                written.append(state_rel)
        selected = improved or draft or {}
        return RunResult(
            status=status,
            package=target,
            patterns=[],
            aliases=[],
            proposed_patterns=list(selected.get("patterns", [])),
            proposed_aliases=list(selected.get("aliases", [])),
            draft_proposal=draft,
            improved_proposal=improved,
            validator_result=validator
            or {"ok": None, "errors": [], "warnings": []},
            target_changes=planned,
            warnings=warnings,
            state_diff=diff,
            files_written=written,
            dry_run=dry_run,
        )

    # Cheap pre-filter before invoking the LLM.
    try:
        payload = fetch_package_json(target, fetch_json)
    except NotFoundError:
        record_checked_empty(state, target, today)
        return persist_state_only(
            "empty", base_warnings, advance_cursor=not is_manual
        )
    except FetchError as exc:
        scoped = copy.deepcopy(state)
        record_skipped(scoped, target, today, f"pypi_api_error: {exc}")
        state = scoped
        return persist_state_only(
            "skipped",
            base_warnings + [f"PyPI API error for {target}: {exc}"],
            advance_cursor=not is_manual,
        )

    if is_empty_or_stub(payload):
        record_checked_empty(state, target, today)
        return persist_state_only(
            "empty", base_warnings, advance_cursor=not is_manual
        )

    extra_docs = fetch_docs_excerpt(payload, fetch_text)
    snapshot = build_docs_snapshot(payload, extra_docs=extra_docs)

    # Stage 1: initial draft proposal.
    try:
        if llm_complete is not None:
            draft_content = llm_complete(target, snapshot)
        else:
            draft_content = default_llm_stage_complete(
                target, snapshot, stage="draft"
            )
    except LlmConfigError:
        raise
    except LlmError as exc:
        record_skipped(state, target, today, f"llm_error: {exc}")
        return persist_state_only(
            "skipped",
            base_warnings + [f"LLM error for {target}: {exc}"],
            advance_cursor=not is_manual,
            validator={
                "ok": False,
                "errors": [f"draft LLM error: {exc}"],
                "warnings": [],
            },
        )

    try:
        draft_proposal = parse_proposal(draft_content)
    except SchemaError as exc:
        record_skipped(state, target, today, f"schema_error: {exc}")
        return persist_state_only(
            "skipped",
            base_warnings + [f"schema error for {target}: {exc}"],
            advance_cursor=not is_manual,
            validator={
                "ok": False,
                "errors": [f"draft schema error: {exc}"],
                "warnings": [],
            },
        )
    draft_repr = proposal_to_dict(draft_proposal)

    # Stage 2: strict self-improvement/tightening pass before validation.
    try:
        if improve_complete is not None:
            improved_content = improve_complete(
                target, snapshot, draft_proposal, sorted(packages)
            )
        elif llm_complete is not None:
            improved_context = build_improvement_context(
                target, snapshot, draft_proposal, sorted(packages)
            )
            improved_content = llm_complete(target, improved_context)
        else:
            improved_content = default_llm_stage_complete(
                target,
                snapshot,
                stage="improvement",
                draft=draft_proposal,
                existing_packages=sorted(packages),
            )
    except LlmConfigError:
        raise
    except LlmError as exc:
        record_skipped(
            state, target, today, f"improvement_llm_error: {exc}"
        )
        return persist_state_only(
            "skipped",
            base_warnings + [f"improvement LLM error for {target}: {exc}"],
            advance_cursor=not is_manual,
            draft=draft_repr,
            validator={
                "ok": False,
                "errors": [f"improvement LLM error: {exc}"],
                "warnings": [],
            },
        )

    try:
        proposal = parse_proposal(improved_content)
    except SchemaError as exc:
        record_skipped(
            state, target, today, f"improvement_schema_error: {exc}"
        )
        return persist_state_only(
            "skipped",
            base_warnings + [f"improvement schema error for {target}: {exc}"],
            advance_cursor=not is_manual,
            draft=draft_repr,
            validator={
                "ok": False,
                "errors": [f"improvement schema error: {exc}"],
                "warnings": [],
            },
        )
    improved_repr = proposal_to_dict(proposal)
    if package_pattern_hints(target):
        proposal = apply_hint_patterns(proposal, target, snapshot)
        improved_repr = proposal_to_dict(proposal)

    # Empty-by-default: no defensible patterns => checked_empty, no TOML entry.
    if proposal.confidence == "none" or not proposal.patterns:
        record_checked_empty(state, target, today)
        empty_warnings = list(base_warnings)
        if proposal.confidence == "high":
            empty_warnings.append(
                "empty-by-default: forced empty proposal because patterns is empty"
            )
        result = persist_state_only(
            "none",
            empty_warnings,
            advance_cursor=not is_manual,
            draft=draft_repr,
            improved=improved_repr,
            validator={"ok": True, "errors": [], "warnings": []},
        )
        return result

    errors, validation_warnings = validate_proposal(proposal, snapshot)
    if errors and package_pattern_hints(target):
        fallback = build_hint_proposal(target, snapshot)
        if fallback is not None:
            fallback_errors, fallback_warnings = validate_proposal(
                fallback, snapshot
            )
            if not fallback_errors:
                logger.warning(
                    "LLM proposal for %s was invalid (%s); using verified "
                    "package hints",
                    target,
                    "; ".join(errors),
                )
                proposal = fallback
                improved_repr = proposal_to_dict(proposal)
                errors = []
                validation_warnings = fallback_warnings + [
                    "used verified package hints after invalid LLM proposal"
                ]
    all_warnings = base_warnings + validation_warnings
    validator_result = {
        "ok": not errors,
        "errors": list(errors),
        "warnings": list(validation_warnings),
    }
    if errors:
        record_checked_empty(state, target, today)
        for error in errors:
            logger.warning("rejected proposal for %s: %s", target, error)
        result = persist_state_only(
            "invalid",
            all_warnings + errors,
            advance_cursor=not is_manual,
            draft=draft_repr,
            improved=improved_repr,
            validator=validator_result,
        )
        return result

    # Accepted high-confidence improved proposal.
    patterns: list[str] = []
    for pattern in proposal.patterns:
        if pattern not in patterns:
            patterns.append(pattern)
    packages_after = copy.deepcopy(packages)
    merged = list(packages_after.get(target, []))
    for pattern in patterns:
        if pattern not in merged:
            merged.append(pattern)
    packages_after[target] = merged

    aliases_after, accepted_aliases, alias_warnings = curate_aliases(
        proposal.aliases, target, packages_after, aliases, snapshot
    )
    all_warnings.extend(alias_warnings)
    for warning in all_warnings:
        logger.warning("%s", warning)

    state_after = copy.deepcopy(state)
    state_after.setdefault("checked_empty", {}).pop(target, None)
    state_after.setdefault("skipped", {}).pop(target, None)
    if not is_manual:
        state_after["last_package"] = target
    diff = compute_state_diff(old_state, state_after)

    updated_at = today.isoformat()
    cache_payload = {
        "schema_version": SCHEMA_VERSION,
        "package": target,
        "patterns": merged,
        "aliases": {a: target for a in accepted_aliases},
        "source": "manual" if is_manual else "lexical",
        "curated_at": updated_at,
    }
    planned = {
        packages_rel: (
            "write"
            if file_would_change(
                packages_path,
                render_packages_toml(packages_after, updated_at=updated_at),
            )
            else "unchanged"
        ),
        aliases_rel: (
            "write"
            if file_would_change(aliases_path, render_aliases_json(aliases_after))
            else "unchanged"
        ),
        state_rel: (
            "write"
            if file_would_change(state_path, render_state_json(state_after))
            else "unchanged"
        ),
        cache_rel: (
            "write"
            if file_would_change(cache_path, render_last_curated_json(cache_payload))
            else "unchanged"
        ),
    }
    written: list[str] = []
    if not dry_run:
        if planned[packages_rel] == "write" and write_packages_toml(
            packages_path, packages_after, updated_at=updated_at
        ):
            written.append(packages_rel)
        if planned[aliases_rel] == "write" and write_aliases_json(
            aliases_path, aliases_after
        ):
            written.append(aliases_rel)
        if planned[state_rel] == "write" and write_state_json(
            state_path, state_after
        ):
            written.append(state_rel)
        if planned[cache_rel] == "write" and write_last_curated(
            root, cache_payload
        ):
            written.append(cache_rel)

    return RunResult(
        status="curated",
        package=target,
        patterns=patterns,
        aliases=accepted_aliases,
        proposed_patterns=list(proposal.patterns),
        proposed_aliases=list(proposal.aliases),
        draft_proposal=draft_repr,
        improved_proposal=improved_repr,
        validator_result=validator_result,
        target_changes=planned,
        warnings=all_warnings,
        state_diff=diff,
        files_written=written,
        dry_run=dry_run,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Lexically curate .gitignore entries for one PyPI package and "
            "advance gitignore/lexical-state.json."
        )
    )
    parser.add_argument(
        "--package",
        default=None,
        help="Manual package override (bypasses lexical cursor; still validates)",
    )
    parser.add_argument(
        "--empty-ttl-days",
        type=int,
        default=DEFAULT_EMPTY_TTL_DAYS,
        help="Days before a checked_empty package may be rechecked (default: 90)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Preview package, draft vs improved output, validator result, "
            "target changes, and state diff without writing files"
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser


def print_result(result: RunResult) -> None:
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    if result.dry_run:
        print(f"[dry-run] status: {result.status}")
        print(f"[dry-run] chosen package: {result.package or '(none)'}")
        print(
            "[dry-run] draft output: "
            + json.dumps(result.draft_proposal, sort_keys=True)
        )
        print(
            "[dry-run] improved output: "
            + json.dumps(result.improved_proposal, sort_keys=True)
        )
        print(
            "[dry-run] validator result: "
            + json.dumps(result.validator_result, sort_keys=True)
        )
        print(
            "[dry-run] proposed patterns: "
            + json.dumps(result.proposed_patterns or result.patterns)
        )
        print(
            "[dry-run] proposed aliases: "
            + json.dumps(result.proposed_aliases or result.aliases)
        )
        print(
            "[dry-run] accepted patterns: " + json.dumps(result.patterns)
        )
        print("[dry-run] accepted aliases: " + json.dumps(result.aliases))
        print(
            "[dry-run] target file changes: "
            + json.dumps(result.target_changes, sort_keys=True)
        )
        print(
            "[dry-run] state diff: "
            + json.dumps(result.state_diff, indent=2, sort_keys=True)
        )
        return

    if result.status == "curated":
        print(
            f"curated {result.package}: "
            f"patterns={json.dumps(result.patterns)} "
            f"aliases={json.dumps(result.aliases)}"
        )
    elif result.status == "empty":
        print(f"checked empty {result.package}: recorded in checked_empty")
    elif result.status == "none":
        print(
            f"empty-by-default {result.package}: no defensible patterns; "
            "recorded in checked_empty"
        )
    elif result.status == "invalid":
        print(f"rejected proposal for {result.package}: recorded in checked_empty")
    elif result.status == "skipped":
        print(f"skipped {result.package}: recorded in skipped")
    elif result.status == "noop":
        print(f"noop {result.package}: already present or aliased")
    elif result.status == "no_candidate":
        print("no eligible package found in Simple Index")
    if result.files_written:
        print("wrote: " + ", ".join(result.files_written))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.empty_ttl_days < 0:
        parser.error("--empty-ttl-days must be >= 0")
    root = args.root.resolve() if args.root else REPO_ROOT
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s: %(message)s",
        stream=sys.stderr,
    )
    try:
        result = curate_once(
            root,
            package=args.package,
            empty_ttl_days=args.empty_ttl_days,
            dry_run=args.dry_run,
        )
    except CurateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

