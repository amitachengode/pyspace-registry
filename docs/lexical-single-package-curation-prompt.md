# Implementation Prompt: Lexical Single-Package `.gitignore` & Alias Curation Workflow (Empty-By-Default + Improvement Pass)

## 1. Objective

Implement a personal, single-package-per-trigger agentic workflow in `pyspace-registry` that walks PyPI packages **lexically** (no `candidates.txt` queue), fetches package docs/metadata for the next unvisited package, uses a strict quote-backed LLM prompt to propose conservative `.gitignore` entries and aliases, runs a self-improvement/refinement pass that **forces `patterns: []` (and skips TOML insertion)** whenever no recommended local files or folders are explicitly warranted, validates everything deterministically, and commits or opens a PR.

## 2. Core Empty-By-Default & Improvement Rule

- **Default to empty:** If a package has no recommended local files, caches, build outputs, or secret files explicitly backed by its docs/usage, **keep it empty** (`patterns: []`, `aliases: []`, `confidence: "none"`).

- **Do NOT add placeholder keys to `packages.toml`:** When `patterns` is empty, do **not** write `pkg = []` into `gitignore/packages.toml`. Instead, record the package in `gitignore/lexical-state.json` under `checked_empty` with today's ISO date (`YYYY-MM-DD`) so it is skipped until its recheck TTL expires.

- **Self-improvement / tightening pass (before validation):** After the initial LLM draft, run a second critique/improvement prompt (or strict revision step) with this exact mandate:

  > Review the proposed `.gitignore` patterns and aliases for `<package>` against the fetched docs snapshot. Remove any pattern that is generic, speculative, already covered by universal Python ignores (`__pycache__/`, `*.pyc`, `.venv/`, `venv/`, `*.egg-info/`), or lacks an explicit verbatim quote in the docs. Remove any alias that collides with an existing `[packages]` key or lacks explicit evidence. If zero defensible patterns remain, output `patterns: []`, `aliases: []`, and `confidence: "none"`—do not invent filler entries.

## 3. Repository Files & Contracts

- `gitignore/packages.toml` — `schema_version = 1`, `updated_at`, and alphabetically sorted `[packages]` table (only packages with non-empty validated patterns).

- `gitignore/aliases.json` — Sorted `{ "<alias>": "<canonical-package-name>" }` map pointing strictly to keys present in `[packages]`.

- `gitignore/lexical-state.json`:

```json
  {
    "schema_version": 1,
    "last_package": "",
    "checked_empty": {},
    "skipped": {}
  }
```

- `scripts/curate_lexical.py` — Python 3.11+ script implementing:

  - PEP 503 normalization (`lowercase`, trim, collapse `_`, `.`, `-` to `-`).

  - Lexical PyPI Simple Index cursor walk (one package per run, or `--package <name>` override).

  - Bounded PyPI JSON + README/docs snapshot fetcher with cheap pre-filter (stub/empty metadata -> `checked_empty` without LLM call).

  - Draft LLM proposal -> **Improvement/Refinement pass** -> Deterministic validator.

  - Atomic updates to `packages.toml`, `aliases.json`, `lexical-state.json`, and `.cache/last_curated.json`.

- `.github/workflows/curate-one-lexical.yml` — Daily `schedule` + `workflow_dispatch` (`package`, `direct_commit`), `concurrency` lock, branch/PR or direct commit on diff.

- `tests/test_curate_lexical.py` — Unit tests for empty-by-default behavior, improvement pass pruning, alias collision blocking, blocklist/quote validation, TTL rechecks, and cursor advancement.

## 4. Alias Rules

- Only record aliases for packages that actually have non-empty entries in `[packages]`.

- Normalize every alias with PEP 503 rules.

- Reject self-cycles, chains pointing to missing `[packages]` entries, and collisions with existing `[packages]` keys.

- Drop invalid aliases with a warning rather than aborting valid package updates.

## 5. Deterministic Validator Gates

- Reject patterns containing `*`, `**`, `/`, `.*`, `.env*`, `*.py`, `*.toml`, `*.json`, `*.yaml`, `*.yml`, universal Python ignores, or generic directories (`data/`, `output/`, `outputs/`, `logs/`, `tmp/`, `temp/`, `config/`, `files/`, `assets/`).

- Verify every `evidence` quote appears in the saved docs snapshot.

- Support `--dry-run` to preview the selected package, draft vs. improved output, validator result, and target file changes without writing disk state.
