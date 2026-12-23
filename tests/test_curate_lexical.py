"""Unit tests for scripts/curate_lexical.py (stdlib unittest only)."""

from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
import os
import sys
import tempfile
import textwrap
import tomllib
import unittest
import urllib.error
import urllib.parse
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import curate_lexical as cl  # noqa: E402


TODAY = dt.date(2026, 12, 20)


def make_repo(
    root: Path,
    *,
    packages: dict[str, list[str]] | None = None,
    aliases: dict[str, str] | None = None,
    state: dict | None = None,
    updated_at: str = "2026-01-01",
) -> None:
    gitignore = root / "gitignore"
    gitignore.mkdir(parents=True, exist_ok=True)
    packages = packages if packages is not None else {"python-dotenv": [".env"]}
    aliases = aliases if aliases is not None else {"dotenv": "python-dotenv"}
    state = state if state is not None else cl.default_state()
    (gitignore / "packages.toml").write_text(
        cl.render_packages_toml(packages, updated_at=updated_at),
        encoding="utf-8",
    )
    (gitignore / "aliases.json").write_text(
        cl.render_aliases_json(aliases), encoding="utf-8"
    )
    (gitignore / "lexical-state.json").write_text(
        cl.render_state_json(state), encoding="utf-8"
    )


def index_html(names: list[str]) -> str:
    links = "\n".join(
        f'<a href="/simple/{urllib.parse.quote(name)}/">{name}</a>'
        for name in names
    )
    return f"<!DOCTYPE html><html><body>{links}</body></html>"


def payload(
    name: str = "demo-pkg",
    description: str = (
        "Demo-Pkg writes cache file demo-cache and creates .demo_state file. "
        "Import as demo_cli from Python applications."
    ),
    project_urls: dict[str, str] | None = None,
) -> dict:
    return {
        "info": {
            "name": name,
            "summary": "A demo package",
            "description": description,
            "project_urls": project_urls or {},
        }
    }


def valid_llm_response() -> str:
    return json.dumps(
        {
            "confidence": "high",
            "patterns": ["demo-cache", ".demo_state"],
            "aliases": ["demo_cli"],
            "evidence": [
                {"pattern": "demo-cache", "quote": "writes cache file demo-cache"},
                {"pattern": ".demo_state", "quote": "creates .demo_state file"},
            ],
        }
    )


class NormalizationTests(unittest.TestCase):
    def test_pep503_normalization(self) -> None:
        self.assertEqual(cl.normalize_name("Python_Dotenv"), "python-dotenv")
        self.assertEqual(cl.normalize_name("  Foo..__--Bar  "), "foo-bar")
        self.assertEqual(cl.normalize_name("A.B_C-d"), "a-b-c-d")
        self.assertEqual(cl.normalize_name("Pytest"), "pytest")

    def test_parse_simple_index_html_and_json(self) -> None:
        html_names = cl.parse_simple_index(
            index_html(["Python_Dotenv", "beta", "alpha"])
        )
        self.assertEqual(html_names, ["alpha", "beta", "python-dotenv"])
        json_names = cl.parse_simple_index(
            json.dumps(
                {
                    "meta": {"api-version": "1.1"},
                    "projects": [
                        {"name": "Requests"},
                        {"name": "zope.interface"},
                    ],
                }
            )
        )
        self.assertEqual(json_names, ["requests", "zope-interface"])


class AliasRuleTests(unittest.TestCase):
    def test_sanitize_drops_missing_identity_and_collisions(self) -> None:
        packages = {"python-dotenv": [".env"], "pytest": []}
        raw = {
            "python-dotenv": "python-dotenv",  # identity/self
            "python_dotenv": "python-dotenv",  # PEP 503 normalizes to canonical
            "dotenv_cli": "python-dotenv",  # valid normalized alias
            "ghost": "missing-package",  # missing target
            "pytest": "python-dotenv",  # overwrites canonical key
            "pytest_cli": "pytest",  # target has empty patterns
        }
        cleaned, warnings = cl.sanitize_aliases(packages, raw)
        self.assertEqual(cleaned, {"dotenv-cli": "python-dotenv"})
        self.assertTrue(any("self-referential" in w for w in warnings))
        self.assertTrue(any("missing from [packages]" in w for w in warnings))
        self.assertTrue(any("canonical package key" in w for w in warnings))
        self.assertTrue(
            any("has no patterns in [packages]" in w for w in warnings)
        )

    def test_sanitize_drops_normalized_canonical_collision(self) -> None:
        packages = {"foo-bar": [".foo"], "other-pkg": [".other"]}
        cleaned, warnings = cl.sanitize_aliases(
            packages, {"foo_bar": "other-pkg"}
        )
        self.assertEqual(cleaned, {})
        self.assertTrue(any("canonical package key" in w for w in warnings))

    def test_alias_cycle_guard_and_resolution(self) -> None:
        packages = {"python-dotenv": [".env"]}
        aliases = {
            "dotenv": "python-dotenv",
            "python_dotenv": "python-dotenv",
        }
        self.assertEqual(
            cl.resolve_alias("Python_Dotenv", packages, aliases),
            "python-dotenv",
        )
        self.assertEqual(
            cl.resolve_alias("dotenv", packages, aliases), "python-dotenv"
        )
        # Missing target is never resolvable.
        self.assertIsNone(cl.resolve_alias("ghost", packages, aliases))
        # Direct cycle (raw map violating canonical constraints) is guarded.
        self.assertTrue(cl._would_cycle("a", "b", {"b": "a"}))
        self.assertIsNone(
            cl.resolve_alias("a", {}, {"a": "b", "b": "a"})
        )

    def test_curate_aliases_drops_collision_and_ungrounded(self) -> None:
        packages_after = {
            "python-dotenv": [".env"],
            "pytest": [".pytest_cache"],
        }
        snapshot = (
            "Name: python-dotenv\n"
            "Use python_dotenv in code, dotenv CLI, dotenv_cli helper, "
            "and pytest plugin.\n"
        )
        existing = {"dotenv": "python-dotenv"}
        aliases, accepted, warnings = cl.curate_aliases(
            [
                "pytest",  # collides with canonical package
                "python_dotenv",  # PEP 503 normalizes to canonical collision
                "dotenv_cli",  # grounded -> normalized dotenv-cli
                "missing_alias",  # not in docs
                "python-dotenv",  # identity alias
                "bad/slash",  # invalid alias
            ],
            "python-dotenv",
            packages_after,
            existing,
            snapshot,
        )
        self.assertEqual(accepted, ["dotenv-cli"])
        self.assertEqual(
            aliases,
            {
                "dotenv": "python-dotenv",
                "dotenv-cli": "python-dotenv",
            },
        )
        self.assertTrue(any("collides with existing package" in w for w in warnings))
        self.assertTrue(any("not explicitly shown" in w for w in warnings))
        self.assertTrue(any("self-referential" in w for w in warnings))
        self.assertTrue(any("invalid alias" in w for w in warnings))

    def test_curate_aliases_refuses_missing_or_empty_canonical_target(self) -> None:
        aliases, accepted, warnings = cl.curate_aliases(
            ["demo_alias"],
            "not-in-packages",
            {"python-dotenv": [".env"]},
            {},
            "demo_alias not-in-packages",
        )
        self.assertEqual(aliases, {})
        self.assertEqual(accepted, [])
        self.assertTrue(any("no non-empty patterns" in w for w in warnings))

        aliases2, accepted2, warnings2 = cl.curate_aliases(
            ["demo_alias"],
            "empty-pkg",
            {"empty-pkg": []},
            {},
            "demo_alias empty-pkg",
        )
        self.assertEqual(aliases2, {})
        self.assertEqual(accepted2, [])
        self.assertTrue(any("no non-empty patterns" in w for w in warnings2))


class ValidatorTests(unittest.TestCase):
    def test_blocklist_rejections(self) -> None:
        rejected = [
            "*",
            "**",
            "/",
            ".*",
            ".env*",
            "*.py",
            "*.toml",
            "*.json",
            "*.yaml",
            "*.yml",
            "*",
            "foo*",
            "foo/bar",
            "foo/",
            "__pycache__/",
            "__pycache__",
            "*.pyc",
            ".venv/",
            ".venv",
            "venv/",
            "venv",
            "*.egg-info/",
            "*.egg-info",
            "data/",
            "data",
            "output/",
            "output",
            "outputs/",
            "logs/",
            "tmp/",
            "temp/",
            "config/",
            "files/",
            "assets/",
            " leading",
            "trailing ",
            "line\nbreak",
            "",
            "!negated",
            "glob?",
            ".",
            "..",
        ]
        for pattern in rejected:
            with self.subTest(pattern=pattern):
                self.assertTrue(
                    cl.validate_pattern(pattern),
                    f"expected rejection for {pattern!r}",
                )

    def test_safe_patterns_accepted(self) -> None:
        for pattern in [
            ".env",
            ".env.local",
            ".coverage",
            "celerybeat-schedule",
            ".pytest_cache",
            "playwright-report",
        ]:
            with self.subTest(pattern=pattern):
                self.assertEqual(cl.validate_pattern(pattern), [])

    def test_validate_proposal_quote_mismatch_rejected(self) -> None:
        snapshot = "Name: demo-pkg\nWrites cache file demo-cache."
        proposal = cl.Proposal(
            confidence="high",
            patterns=["demo-cache"],
            aliases=[],
            evidence=[{"pattern": "demo-cache", "quote": "not in the snapshot"}],
        )
        errors, _ = cl.validate_proposal(proposal, snapshot)
        self.assertTrue(any("does not appear verbatim" in e for e in errors))

    def test_validate_proposal_missing_evidence_and_blocklist(self) -> None:
        proposal = cl.Proposal(
            confidence="high",
            patterns=["demo-cache", "*.py"],
            aliases=[],
            evidence=[],
        )
        errors, _ = cl.validate_proposal(proposal, "Writes demo-cache")
        self.assertTrue(any("missing verbatim evidence" in e for e in errors))
        self.assertTrue(any("wildcard" in e for e in errors))
        self.assertTrue(any("no quote-backed evidence" in e for e in errors))

    def test_validate_proposal_accepts_structured_evidence(self) -> None:
        snapshot = "writes cache file demo-cache and creates .demo_state file."
        proposal = cl.Proposal(
            confidence="high",
            patterns=["demo-cache", ".demo_state"],
            aliases=[],
            evidence=[
                {"pattern": "demo-cache", "quote": "writes cache file demo-cache"},
                {"pattern": ".demo_state", "quote": "creates .demo_state file"},
            ],
        )
        errors, _ = cl.validate_proposal(proposal, snapshot)
        self.assertEqual(errors, [])

    def test_validate_proposal_requires_every_pattern_covered(self) -> None:
        snapshot = "Writes demo-cache."
        proposal = cl.Proposal(
            confidence="high",
            patterns=["demo-cache", ".demo_state"],
            aliases=[],
            evidence=[{"pattern": "demo-cache", "quote": "Writes demo-cache."}],
        )
        errors, _ = cl.validate_proposal(proposal, snapshot)
        self.assertTrue(any(".demo_state" in e for e in errors))

    def test_parse_proposal_defaults_aliases_and_schema_errors(self) -> None:
        parsed = cl.parse_proposal(
            '{"confidence": "none", "patterns": [], "evidence": []}'
        )
        self.assertEqual(parsed.aliases, [])
        self.assertEqual(parsed.confidence, "none")
        fenced = cl.parse_proposal(
            '```json\n{"confidence": "none", "patterns": [], "aliases": []}\n```'
        )
        self.assertEqual(fenced.confidence, "none")
        for bad in [
            "not json",
            "[]",
            '{"confidence": "maybe"}',
            '{"confidence": "high", "patterns": "x"}',
            '{"confidence": "high", "aliases": [1]}',
            '{"confidence": "high", "evidence": [{"pattern": "x"}]}',
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises(cl.SchemaError):
                    cl.parse_proposal(bad)

    def test_validate_proposal_tolerates_wrapped_markdown_quotes(self) -> None:
        snapshot = "Docs mention the shared `.streamlit` folder\nfor secrets.\n"
        proposal = cl.Proposal(
            confidence="high",
            patterns=[".streamlit"],
            aliases=[],
            evidence=[
                {
                    "pattern": ".streamlit",
                    "quote": "Docs mention the shared .streamlit folder for secrets.",
                }
            ],
        )
        errors, _ = cl.validate_proposal(proposal, snapshot)
        self.assertEqual(errors, [])

    def test_is_empty_or_stub(self) -> None:
        self.assertTrue(cl.is_empty_or_stub({}))
        self.assertTrue(
            cl.is_empty_or_stub(
                {"info": {"description": "", "project_urls": {}}}
            )
        )
        self.assertTrue(
            cl.is_empty_or_stub(
                {"info": {"description": "TODO", "project_urls": {}}}
            )
        )
        self.assertTrue(
            cl.is_empty_or_stub(
                {"info": {"description": "UNKNOWN", "project_urls": {}}}
            )
        )
        self.assertTrue(
            cl.is_empty_or_stub(
                {
                    "info": {
                        "description": "UNKNOWN",
                        "project_urls": {"Homepage": "UNKNOWN"},
                    }
                }
            )
        )
        self.assertFalse(cl.is_empty_or_stub(payload()))


class StorageTests(unittest.TestCase):
    def test_sorted_atomic_idempotent_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            packages_path = root / "gitignore" / "packages.toml"
            aliases_path = root / "gitignore" / "aliases.json"
            state_path = root / "gitignore" / "lexical-state.json"

            packages = {"zeta": ["z-cache"], "alpha": [".alpha", "b"]}
            self.assertTrue(
                cl.write_packages_toml(
                    packages_path, packages, updated_at="2026-12-20"
                )
            )
            packages_text = packages_path.read_text(encoding="utf-8")
            data = tomllib.loads(packages_text)
            self.assertEqual(data["schema_version"], 1)
            self.assertEqual(data["updated_at"], "2026-12-20")
            table = packages_text.split("[packages]", 1)[1]
            self.assertLess(table.index("alpha ="), table.index("zeta ="))
            mtime = packages_path.stat().st_mtime_ns
            self.assertFalse(
                cl.write_packages_toml(
                    packages_path, packages, updated_at="2026-12-20"
                )
            )
            self.assertEqual(packages_path.stat().st_mtime_ns, mtime)
            self.assertEqual(packages_path.read_text(encoding="utf-8"), packages_text)
            loaded, meta = cl.load_packages(packages_path)
            self.assertEqual(loaded, packages)
            self.assertEqual(meta["updated_at"], "2026-12-20")

            self.assertTrue(
                cl.write_aliases_json(aliases_path, {"zeta": "pkg", "alpha": "pkg"})
            )
            aliases_text = aliases_path.read_text(encoding="utf-8")
            self.assertLess(aliases_text.index('"alpha"'), aliases_text.index('"zeta"'))
            self.assertFalse(
                cl.write_aliases_json(aliases_path, {"zeta": "pkg", "alpha": "pkg"})
            )
            self.assertEqual(aliases_path.read_text(encoding="utf-8"), aliases_text)

            state = cl.default_state()
            state["checked_empty"] = {"zeta": "2026-01-02", "alpha": "2026-01-01"}
            state["skipped"] = {"beta": "reason", "aaa": "reason"}
            self.assertTrue(cl.write_state_json(state_path, state))
            text = state_path.read_text(encoding="utf-8")
            self.assertLess(text.index('"alpha"'), text.index('"zeta"'))
            self.assertLess(text.index('"aaa"'), text.index('"beta"'))
            self.assertFalse(cl.write_state_json(state_path, state))
            leftovers = [
                p for p in root.rglob("*") if p.is_file() and p.suffix == ".tmp"
            ]
            self.assertEqual(leftovers, [])


class SelectionAndStateTests(unittest.TestCase):
    def test_ttl_recheck_logic_on_checked_empty(self) -> None:
        state = {
            "schema_version": 1,
            "last_package": "",
            "checked_empty": {
                "fresh-pkg": "2026-12-01",
                "expired-pkg": "2026-09-01",
            },
            "skipped": {},
        }
        self.assertTrue(
            cl.is_checked_empty_fresh(state, "fresh-pkg", TODAY, 90)
        )
        self.assertFalse(
            cl.is_checked_empty_fresh(state, "expired-pkg", TODAY, 90)
        )
        # TTL of zero means always recheck.
        self.assertFalse(
            cl.is_checked_empty_fresh(state, "fresh-pkg", TODAY, 0)
        )
        self.assertFalse(
            cl.is_checked_empty_fresh(state, "unknown-pkg", TODAY, 90)
        )

    def test_selection_strictly_greater_dedup_exclusions_and_wrap(self) -> None:
        packages = {"alpha": []}
        aliases = {"gamma": "alpha"}
        state = {
            "last_package": "aaa",
            "checked_empty": {"beta": TODAY.isoformat()},
            "skipped": {"zulu": "hard-error"},
        }
        index = ["zulu", "beta", "gamma", "alpha"]
        self.assertIsNone(
            cl.select_lexical_package(
                index, packages, aliases, state, TODAY, 90
            )
        )
        # Stale checked_empty becomes eligible again (strictly > 'aaa').
        state["checked_empty"]["beta"] = "2026-01-01"
        self.assertEqual(
            cl.select_lexical_package(
                index, packages, aliases, state, TODAY, 90
            ),
            "beta",
        )
        # Cursor at beta cannot reselect itself when nothing else is past it.
        state["last_package"] = "beta"
        self.assertIsNone(
            cl.select_lexical_package(
                index, packages, aliases, state, TODAY, 90
            )
        )
        # Wrap around picks first eligible when cursor is at the end.
        state["last_package"] = "zzz"
        self.assertEqual(
            cl.select_lexical_package(
                index, packages, aliases, state, TODAY, 90
            ),
            "beta",
        )
        # Lexical ordering + alias value/key dedup.
        state["last_package"] = ""
        state["checked_empty"] = {}
        state["skipped"] = {}
        index2 = ["delta", "alpha", "charlie", "bravo", "gamma"]
        self.assertEqual(
            cl.select_lexical_package(
                index2, packages, aliases, state, TODAY, 90
            ),
            "bravo",
        )
        state["last_package"] = "charlie"
        self.assertEqual(
            cl.select_lexical_package(
                index2, packages, aliases, state, TODAY, 90
            ),
            "delta",
        )
        state["last_package"] = "delta"
        self.assertEqual(
            cl.select_lexical_package(
                index2, packages, aliases, state, TODAY, 90
            ),
            "bravo",
        )

    def test_priority_selection_skips_present_and_processed_packages(self) -> None:
        packages = {"streamlit": [".streamlit"]}
        state = {
            "last_package": "",
            "checked_empty": {"django": TODAY.isoformat()},
            "skipped": {"pytest-benchmark": {"date": TODAY.isoformat()}},
        }
        index = [
            "streamlit",
            "django",
            "pytest-benchmark",
            "mlflow",
            "alpha",
        ]
        self.assertEqual(
            cl.select_priority_package(
                index, packages, {}, state, TODAY, 90
            ),
            "mlflow",
        )
        self.assertIsNone(
            cl.select_priority_package(
                ["streamlit", "django", "pytest-benchmark", "alpha"],
                packages,
                {},
                state,
                TODAY,
                90,
            )
        )

    def test_lexical_selection_ignores_numeric_placeholder_names(self) -> None:
        index = ["0", "0-0", "0-0-1", "0-618", "alpha", "beta"]
        state = cl.default_state()
        self.assertEqual(
            cl.select_lexical_package(index, {}, {}, state, TODAY, 90),
            "alpha",
        )


class CurationFlowTests(unittest.TestCase):
    def _index_fetcher(self, names: list[str], calls: list[str] | None = None):
        html = index_html(names)

        def fetch_text(url: str) -> str:
            if calls is not None:
                calls.append(url)
            if url == cl.PYPI_SIMPLE_URL:
                return html
            raise AssertionError(f"unexpected fetch_text URL: {url}")

        return fetch_text

    def _json_fetcher(
        self,
        payloads: dict[str, dict] | None = None,
        not_found: set[str] | None = None,
        errors: dict[str, Exception] | None = None,
        calls: list[str] | None = None,
    ):
        payloads = payloads or {}
        not_found = not_found or set()
        errors = errors or {}

        def fetch_json(url: str) -> dict:
            if calls is not None:
                calls.append(url)
            parsed = urllib.parse.urlparse(url)
            parts = [p for p in parsed.path.split("/") if p]
            package = urllib.parse.unquote(parts[1])
            if package in errors:
                raise errors[package]
            if package in not_found:
                raise cl.NotFoundError(f"404 for {url}", status=404)
            return payloads.get(package, payload(name=package))

        return fetch_json

    def test_cursor_advances_on_not_found_empty_and_confidence_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_repo(root)
            packages_before = (root / "gitignore" / "packages.toml").read_text()
            calls: list[str] = []
            index = self._index_fetcher(["alpha", "beta", "gamma"])
            fetch_json = self._json_fetcher(
                payloads={
                    "beta": payload(
                        name="beta", description="", project_urls={}
                    ),
                    "gamma": payload(name="gamma"),
                },
                not_found={"alpha"},
                calls=calls,
            )

            result = cl.curate_once(
                root,
                today=TODAY,
                fetch_text=index,
                fetch_json=fetch_json,
                llm_complete=lambda _p, _s: (_ for _ in ()).throw(
                    AssertionError("LLM should not be called for 404")
                ),
            )
            self.assertEqual(result.status, "empty")
            self.assertEqual(result.package, "alpha")
            state = json.loads(
                (root / "gitignore" / "lexical-state.json").read_text()
            )
            self.assertEqual(state["last_package"], "alpha")
            self.assertEqual(state["checked_empty"]["alpha"], TODAY.isoformat())

            result2 = cl.curate_once(
                root,
                today=TODAY,
                fetch_text=index,
                fetch_json=fetch_json,
                llm_complete=lambda _p, _s: (_ for _ in ()).throw(
                    AssertionError("LLM should not be called for empty stub")
                ),
            )
            self.assertEqual(result2.status, "empty")
            self.assertEqual(result2.package, "beta")
            state = json.loads(
                (root / "gitignore" / "lexical-state.json").read_text()
            )
            self.assertEqual(state["last_package"], "beta")
            self.assertEqual(state["checked_empty"]["beta"], TODAY.isoformat())

            result3 = cl.curate_once(
                root,
                today=TODAY,
                fetch_text=index,
                fetch_json=fetch_json,
                llm_complete=lambda _p, _s: json.dumps(
                    {"confidence": "none", "patterns": [], "evidence": []}
                ),
            )
            self.assertEqual(result3.status, "none")
            self.assertEqual(result3.package, "gamma")
            state = json.loads(
                (root / "gitignore" / "lexical-state.json").read_text()
            )
            self.assertEqual(state["last_package"], "gamma")
            self.assertEqual(state["checked_empty"]["gamma"], TODAY.isoformat())
            self.assertEqual(
                (root / "gitignore" / "packages.toml").read_text(),
                packages_before,
            )
            self.assertFalse((root / ".cache" / "last_curated.json").exists())

    def test_invalid_schema_and_api_errors_advance_cursor(self) -> None:
        cases = [
            (
                "invalid",
                lambda _p, _s: json.dumps(
                    {
                        "confidence": "high",
                        "patterns": ["*.py"],
                        "aliases": [],
                        "evidence": [
                            {
                                "pattern": "*.py",
                                "quote": "writes cache file demo-cache",
                            }
                        ],
                    }
                ),
                {},
                "checked_empty",
                "invalid",
            ),
            (
                "schema",
                lambda _p, _s: '{"confidence": "unknown"}',
                {},
                "skipped",
                "skipped",
            ),
            (
                "llm-error",
                lambda _p, _s: (_ for _ in ()).throw(cl.LlmError("boom")),
                {},
                "skipped",
                "skipped",
            ),
            (
                "pypi-error",
                lambda _p, _s: (_ for _ in ()).throw(
                    AssertionError("LLM should not be called")
                ),
                {"alpha": cl.FetchError("HTTP 500", status=500)},
                "skipped",
                "skipped",
            ),
        ]
        for label, llm, json_errors, expected_section, status in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                make_repo(root)
                packages_before = (
                    root / "gitignore" / "packages.toml"
                ).read_text()
                result = cl.curate_once(
                    root,
                    today=TODAY,
                    fetch_text=self._index_fetcher(["alpha"]),
                    fetch_json=self._json_fetcher(
                        payloads={"alpha": payload(name="alpha")},
                        errors=json_errors,
                    ),
                    llm_complete=llm,
                )
                self.assertEqual(result.status, status)
                self.assertEqual(result.package, "alpha")
                state = json.loads(
                    (root / "gitignore" / "lexical-state.json").read_text()
                )
                self.assertEqual(state["last_package"], "alpha")
                self.assertIn("alpha", state[expected_section])
                if expected_section == "checked_empty":
                    self.assertEqual(
                        state["checked_empty"]["alpha"], TODAY.isoformat()
                    )
                else:
                    self.assertNotIn("alpha", state["checked_empty"])
                self.assertEqual(
                    (root / "gitignore" / "packages.toml").read_text(),
                    packages_before,
                )
                self.assertFalse((root / ".cache" / "last_curated.json").exists())

    def test_valid_curation_updates_sorted_files_and_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = cl.default_state()
            state["last_package"] = "aaa"
            state["checked_empty"]["demo-pkg"] = "2025-01-01"  # stale
            make_repo(
                root,
                packages={
                    "python-dotenv": [".env"],
                    "pytest": [".pytest_cache"],
                },
                aliases={"dotenv": "python-dotenv"},
                state=state,
            )
            response = json.dumps(
                {
                    "confidence": "high",
                    "patterns": ["demo-cache", ".demo_state"],
                    "aliases": [
                        "demo_cli",
                        "pytest",
                        "demo-pkg",
                        "ghost_alias",
                    ],
                    "evidence": [
                        {
                            "pattern": "demo-cache",
                            "quote": "writes cache file demo-cache",
                        },
                        {
                            "pattern": ".demo_state",
                            "quote": "creates .demo_state file",
                        },
                    ],
                }
            )
            result = cl.curate_once(
                root,
                today=TODAY,
                fetch_text=self._index_fetcher(["demo-pkg", "python-dotenv"]),
                fetch_json=self._json_fetcher(
                    payloads={"demo-pkg": payload(name="demo-pkg")}
                ),
                llm_complete=lambda _p, _s: response,
            )
            self.assertEqual(result.status, "curated")
            self.assertEqual(result.package, "demo-pkg")
            self.assertEqual(result.patterns, ["demo-cache", ".demo_state"])
            self.assertEqual(result.aliases, ["demo-cli"])
            self.assertTrue(any("collides" in w for w in result.warnings))
            self.assertTrue(
                any("not explicitly shown" in w for w in result.warnings)
            )
            self.assertTrue(
                any("self-referential" in w for w in result.warnings)
            )
            self.assertEqual(
                set(result.files_written),
                {
                    "gitignore/packages.toml",
                    "gitignore/aliases.json",
                    "gitignore/lexical-state.json",
                    ".cache/last_curated.json",
                },
            )

            packages_text = (
                root / "gitignore" / "packages.toml"
            ).read_text(encoding="utf-8")
            data = tomllib.loads(packages_text)
            self.assertEqual(data["updated_at"], TODAY.isoformat())
            self.assertEqual(
                data["packages"]["demo-pkg"], ["demo-cache", ".demo_state"]
            )
            self.assertEqual(data["packages"]["python-dotenv"], [".env"])
            table = packages_text.split("[packages]", 1)[1]
            self.assertLess(table.index("demo-pkg ="), table.index("pytest ="))
            self.assertLess(table.index("pytest ="), table.index("python-dotenv ="))

            aliases = json.loads(
                (root / "gitignore" / "aliases.json").read_text()
            )
            self.assertEqual(
                aliases,
                {"demo-cli": "demo-pkg", "dotenv": "python-dotenv"},
            )
            aliases_text = (root / "gitignore" / "aliases.json").read_text()
            self.assertLess(
                aliases_text.index('"demo-cli"'),
                aliases_text.index('"dotenv"'),
            )
            state_after = json.loads(
                (root / "gitignore" / "lexical-state.json").read_text()
            )
            self.assertEqual(state_after["last_package"], "demo-pkg")
            self.assertNotIn("demo-pkg", state_after["checked_empty"])
            cache = json.loads(
                (root / ".cache" / "last_curated.json").read_text()
            )
            self.assertEqual(cache["package"], "demo-pkg")
            self.assertEqual(cache["patterns"], ["demo-cache", ".demo_state"])
            self.assertEqual(cache["aliases"], {"demo-cli": "demo-pkg"})
            self.assertEqual(cache["source"], "lexical")

    def test_improvement_pass_prunes_speculative_and_generic_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_repo(
                root,
                packages={
                    "pytest": [".pytest_cache"],
                    "python-dotenv": [".env"],
                },
            )
            draft_response = json.dumps(
                {
                    "confidence": "high",
                    "patterns": ["demo-cache", "*.py", "speculative.dat"],
                    "aliases": ["demo_cli", "pytest"],
                    "evidence": [
                        {
                            "pattern": "demo-cache",
                            "quote": "writes cache file demo-cache",
                        },
                        {
                            "pattern": "*.py",
                            "quote": "Import as demo_cli",
                        },
                        {
                            "pattern": "speculative.dat",
                            "quote": "Import as demo_cli",
                        },
                    ],
                }
            )
            improved_response = json.dumps(
                {
                    "confidence": "high",
                    "patterns": ["demo-cache"],
                    "aliases": ["demo_cli"],
                    "evidence": [
                        {
                            "pattern": "demo-cache",
                            "quote": "writes cache file demo-cache",
                        }
                    ],
                }
            )
            captured: dict = {}

            def improve_complete(package, snapshot, draft, existing_packages):
                captured["package"] = package
                captured["draft_patterns"] = list(draft.patterns)
                captured["existing_packages"] = list(existing_packages)
                return improved_response

            result = cl.curate_once(
                root,
                today=TODAY,
                fetch_text=self._index_fetcher(["demo-pkg"]),
                fetch_json=self._json_fetcher(
                    payloads={"demo-pkg": payload(name="demo-pkg")}
                ),
                llm_complete=lambda _p, _s: draft_response,
                improve_complete=improve_complete,
            )
            self.assertEqual(result.status, "curated")
            self.assertEqual(result.patterns, ["demo-cache"])
            self.assertEqual(result.aliases, ["demo-cli"])
            self.assertEqual(
                result.draft_proposal["patterns"],
                ["demo-cache", "*.py", "speculative.dat"],
            )
            self.assertEqual(result.improved_proposal["patterns"], ["demo-cache"])
            self.assertTrue(result.validator_result["ok"])
            self.assertEqual(result.validator_result["errors"], [])
            self.assertEqual(captured["package"], "demo-pkg")
            self.assertEqual(
                captured["draft_patterns"],
                ["demo-cache", "*.py", "speculative.dat"],
            )
            self.assertEqual(
                captured["existing_packages"], ["pytest", "python-dotenv"]
            )
            packages, _ = cl.load_packages(
                root / "gitignore" / "packages.toml"
            )
            self.assertEqual(
                packages["demo-pkg"], ["demo-cache"]
            )
            self.assertNotIn("*.py", packages["demo-pkg"])

            mandate = cl.improvement_mandate("demo-pkg")
            self.assertIn(
                "Remove any pattern that is generic, truly speculative",
                mandate,
            )
            self.assertIn(
                "If zero defensible patterns remain, output `patterns: []`",
                mandate,
            )
            self.assertIn("do not invent filler entries", mandate)
            context = cl.build_improvement_context(
                "demo-pkg",
                "writes cache file demo-cache",
                cl.parse_proposal(draft_response),
                ["pytest", "python-dotenv"],
            )
            self.assertIn(mandate, context)
            self.assertIn("*.py", context)
            self.assertIn("pytest", context)

    def test_improvement_empty_by_default_skips_toml_entry(self) -> None:
        improved_cases = [
            (
                "confidence-none",
                json.dumps(
                    {
                        "confidence": "none",
                        "patterns": [],
                        "aliases": [],
                        "evidence": [],
                    }
                ),
                False,
            ),
            (
                "high-with-empty-patterns",
                json.dumps(
                    {
                        "confidence": "high",
                        "patterns": [],
                        "aliases": ["demo_cli"],
                        "evidence": [],
                    }
                ),
                True,
            ),
        ]
        for label, improved_response, expect_warning in improved_cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                make_repo(root)
                packages_before = (
                    root / "gitignore" / "packages.toml"
                ).read_text()
                aliases_before = (
                    root / "gitignore" / "aliases.json"
                ).read_text()
                result = cl.curate_once(
                    root,
                    today=TODAY,
                    fetch_text=self._index_fetcher(["demo-pkg"]),
                    fetch_json=self._json_fetcher(
                        payloads={"demo-pkg": payload(name="demo-pkg")}
                    ),
                    llm_complete=lambda _p, _s: valid_llm_response(),
                    improve_complete=lambda _p, _s, _d, _pkgs: improved_response,
                )
                self.assertEqual(result.status, "none")
                self.assertEqual(result.patterns, [])
                self.assertEqual(result.aliases, [])
                self.assertEqual(result.draft_proposal["patterns"], ["demo-cache", ".demo_state"])
                self.assertEqual(result.improved_proposal["patterns"], [])
                self.assertTrue(result.validator_result["ok"])
                self.assertEqual(
                    result.target_changes["gitignore/packages.toml"],
                    "unchanged",
                )
                self.assertEqual(
                    result.target_changes["gitignore/aliases.json"],
                    "unchanged",
                )
                self.assertEqual(
                    result.target_changes["gitignore/lexical-state.json"],
                    "write",
                )
                self.assertEqual(
                    result.target_changes[".cache/last_curated.json"],
                    "unchanged",
                )
                if expect_warning:
                    self.assertTrue(
                        any("empty-by-default" in w for w in result.warnings)
                    )
                packages_text = (
                    root / "gitignore" / "packages.toml"
                ).read_text()
                aliases_text = (root / "gitignore" / "aliases.json").read_text()
                self.assertEqual(packages_text, packages_before)
                self.assertNotIn("demo-pkg", packages_text)
                self.assertNotIn("= []", packages_text)
                self.assertEqual(aliases_text, aliases_before)
                self.assertNotIn("demo-cli", aliases_text)
                state = json.loads(
                    (root / "gitignore" / "lexical-state.json").read_text()
                )
                self.assertEqual(state["last_package"], "demo-pkg")
                self.assertEqual(
                    state["checked_empty"]["demo-pkg"], TODAY.isoformat()
                )
                self.assertFalse((root / ".cache" / "last_curated.json").exists())

    def test_known_package_hints_add_entries_when_model_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_repo(root)
            empty_response = json.dumps(
                {
                    "confidence": "none",
                    "patterns": [],
                    "aliases": [],
                    "evidence": [],
                }
            )
            result = cl.curate_once(
                root,
                today=TODAY,
                fetch_text=self._index_fetcher(["mlflow"]),
                fetch_json=self._json_fetcher(
                    payloads={"mlflow": payload(name="mlflow")}
                ),
                llm_complete=lambda _p, _s: empty_response,
                improve_complete=lambda _p, _s, _d, _pkgs: empty_response,
            )
            self.assertEqual(result.status, "curated")
            self.assertEqual(result.package, "mlflow")
            self.assertEqual(
                result.patterns, ["mlruns", "mlartifacts"]
            )
            packages, _ = cl.load_packages(
                root / "gitignore" / "packages.toml"
            )
            self.assertEqual(
                packages["mlflow"], ["mlruns", "mlartifacts"]
            )
            state = json.loads(
                (root / "gitignore" / "lexical-state.json").read_text()
            )
            self.assertEqual(state["last_package"], "mlflow")

    def test_known_package_hints_merge_with_valid_model_patterns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_repo(root)
            response = json.dumps(
                {
                    "confidence": "high",
                    "patterns": ["custom-streamlit-cache"],
                    "aliases": [],
                    "evidence": [
                        {
                            "pattern": "custom-streamlit-cache",
                            "quote": "Demo-Pkg writes cache file demo-cache",
                        }
                    ],
                }
            )
            result = cl.curate_once(
                root,
                today=TODAY,
                fetch_text=self._index_fetcher(["streamlit"]),
                fetch_json=self._json_fetcher(
                    payloads={"streamlit": payload(name="streamlit")}
                ),
                llm_complete=lambda _p, _s: response,
                improve_complete=lambda _p, _s, _d, _pkgs: response,
            )
            self.assertEqual(result.status, "curated")
            self.assertEqual(
                result.patterns, ["custom-streamlit-cache", ".streamlit"]
            )

    def test_llm_http_config_error_redacts_key_and_keeps_status(self) -> None:
        http_error = urllib.error.HTTPError(
            "https://example.test/chat/completions",
            401,
            "Unauthorized",
            {},
            io.BytesIO(b'{"error": "bad key secret-key-123"}'),
        )
        config = cl.LlmConfig(
            api_key="secret-key-123",
            base_url="https://example.test",
            model="demo-model",
        )
        with mock.patch.object(
            cl.urllib.request, "urlopen", side_effect=http_error
        ):
            with self.assertRaises(cl.LlmConfigError) as ctx:
                cl.call_llm_messages([], config)
        self.assertEqual(ctx.exception.status, 401)
        self.assertNotIn("secret-key-123", str(ctx.exception))
        self.assertIn("[redacted]", str(ctx.exception))

    def test_config_error_aborts_without_advancing_cursor(self) -> None:
        for stage in ("draft", "improvement"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                make_repo(root)
                before = {
                    path.name: path.read_bytes()
                    for path in (root / "gitignore").iterdir()
                }

                def fail_config_error(*_args):
                    raise cl.LlmConfigError(
                        "LLM configuration/authentication failed (HTTP 401)",
                        status=401,
                    )

                kwargs = {
                    "llm_complete": (
                        fail_config_error
                        if stage == "draft"
                        else lambda _p, _s: valid_llm_response()
                    )
                }
                if stage == "improvement":
                    kwargs["improve_complete"] = fail_config_error

                with self.assertRaises(cl.LlmConfigError):
                    cl.curate_once(
                        root,
                        today=TODAY,
                        fetch_text=self._index_fetcher(["demo-pkg"]),
                        fetch_json=self._json_fetcher(
                            payloads={"demo-pkg": payload(name="demo-pkg")}
                        ),
                        **kwargs,
                    )

                for name, content in before.items():
                    self.assertEqual(
                        (root / "gitignore" / name).read_bytes(), content
                    )
                self.assertFalse((root / ".cache").exists())

    def test_improvement_schema_and_llm_errors_skip_and_advance(self) -> None:
        def raise_llm_error(*_args):
            raise cl.LlmError("improvement boom")

        for label, improve in [
            ("schema", lambda _p, _s, _d, _pkgs: "not-json"),
            ("llm", raise_llm_error),
        ]:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                make_repo(root)
                packages_before = (
                    root / "gitignore" / "packages.toml"
                ).read_text()
                result = cl.curate_once(
                    root,
                    today=TODAY,
                    fetch_text=self._index_fetcher(["demo-pkg"]),
                    fetch_json=self._json_fetcher(
                        payloads={"demo-pkg": payload(name="demo-pkg")}
                    ),
                    llm_complete=lambda _p, _s: valid_llm_response(),
                    improve_complete=improve,
                )
                self.assertEqual(result.status, "skipped")
                self.assertFalse(result.validator_result["ok"])
                self.assertEqual(
                    (root / "gitignore" / "packages.toml").read_text(),
                    packages_before,
                )
                state = json.loads(
                    (root / "gitignore" / "lexical-state.json").read_text()
                )
                self.assertEqual(state["last_package"], "demo-pkg")
                self.assertIn("demo-pkg", state["skipped"])
                self.assertNotIn("demo-pkg", state["checked_empty"])

    def test_manual_override_bypasses_cursor_and_respects_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = cl.default_state()
            state["last_package"] = "zzz"
            make_repo(root, state=state)
            seen_json_urls: list[str] = []

            def fetch_text(url: str) -> str:
                raise AssertionError(f"simple index must not be fetched: {url}")

            def fetch_json(url: str) -> dict:
                seen_json_urls.append(url)
                self.assertTrue(url.endswith("/pypi/demo-pkg/json"))
                return payload(name="demo-pkg")

            result = cl.curate_once(
                root,
                package="Demo_Pkg",
                today=TODAY,
                fetch_text=fetch_text,
                fetch_json=fetch_json,
                llm_complete=lambda _p, _s: valid_llm_response(),
            )
            self.assertEqual(result.status, "curated")
            self.assertEqual(result.package, "demo-pkg")
            self.assertEqual(len(seen_json_urls), 1)
            state_after = json.loads(
                (root / "gitignore" / "lexical-state.json").read_text()
            )
            self.assertEqual(state_after["last_package"], "zzz")
            packages, _ = cl.load_packages(
                root / "gitignore" / "packages.toml"
            )
            self.assertEqual(
                packages["demo-pkg"], ["demo-cache", ".demo_state"]
            )
            cache = json.loads(
                (root / ".cache" / "last_curated.json").read_text()
            )
            self.assertEqual(cache["source"], "manual")

            packages_snapshot = (
                root / "gitignore" / "packages.toml"
            ).read_text()
            noop = cl.curate_once(
                root,
                package="Python_Dotenv",
                today=TODAY,
                fetch_text=fetch_text,
                fetch_json=lambda _url: (_ for _ in ()).throw(
                    AssertionError("known package must not be refetched")
                ),
                llm_complete=lambda _p, _s: (_ for _ in ()).throw(
                    AssertionError("known package must not call LLM")
                ),
            )
            self.assertEqual(noop.status, "noop")
            self.assertEqual(noop.package, "python-dotenv")
            self.assertEqual(noop.files_written, [])
            self.assertEqual(
                (root / "gitignore" / "packages.toml").read_text(),
                packages_snapshot,
            )

    def test_dry_run_prints_summary_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_repo(root)
            before = {
                path: path.read_bytes()
                for path in (root / "gitignore").iterdir()
            }
            result = cl.curate_once(
                root,
                dry_run=True,
                today=TODAY,
                fetch_text=self._index_fetcher(["demo-pkg"]),
                fetch_json=self._json_fetcher(
                    payloads={"demo-pkg": payload(name="demo-pkg")}
                ),
                llm_complete=lambda _p, _s: valid_llm_response(),
            )
            self.assertEqual(result.status, "curated")
            self.assertTrue(result.dry_run)
            self.assertEqual(result.files_written, [])
            self.assertEqual(result.patterns, ["demo-cache", ".demo_state"])
            self.assertEqual(result.aliases, ["demo-cli"])
            self.assertEqual(
                result.draft_proposal["patterns"],
                ["demo-cache", ".demo_state"],
            )
            self.assertEqual(
                result.improved_proposal["patterns"],
                ["demo-cache", ".demo_state"],
            )
            self.assertTrue(result.validator_result["ok"])
            self.assertEqual(result.target_changes["gitignore/packages.toml"], "write")
            self.assertEqual(result.target_changes["gitignore/lexical-state.json"], "write")
            for path, content in before.items():
                self.assertEqual(path.read_bytes(), content)
            self.assertFalse((root / ".cache").exists())

            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                cl.print_result(result)
            output = buffer.getvalue()
            self.assertIn("dry-run", output)
            self.assertIn("demo-pkg", output)
            self.assertIn("demo-cache", output)
            self.assertIn("demo_cli", output)
            self.assertIn("demo-cli", output)
            self.assertIn("draft output", output)
            self.assertIn("improved output", output)
            self.assertIn("validator result", output)
            self.assertIn("target file changes", output)
            self.assertIn("state diff", output)
            self.assertIn("last_package", output)


if __name__ == "__main__":
    unittest.main()

