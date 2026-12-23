# pyspace-registry

General-purpose data registry for [`pyspace`](https://github.com/amitachengode/Py-Space).

## Namespaces

### `gitignore/`
Package-specific `.gitignore` rules consumed by `pyspace add/remove/gitignore`.

- `gitignore/packages.toml` — canonical mapping (`normalized-package-name -> patterns`)
- `gitignore/aliases.json` — alias -> canonical package name
- `gitignore/lexical-state.json` — persisted lexical cursor and checked/skipped history

## Lexical curation workflow

One package is curated per trigger by `scripts/curate_lexical.py`:

- Drafts a quote-backed proposal, runs a strict improvement/tightening pass, then
  validates deterministically. Packages without defensible patterns stay empty
  and are recorded in `checked_empty` (never written as `pkg = []`).
- `.github/workflows/curate-one-lexical.yml` runs daily at 12:30 AM IST and on
  `workflow_dispatch` (optional `package` override and `direct_commit` boolean).
  Scheduled runs commit directly to `main`; manual runs open a PR unless
  `direct_commit` is true. Requires an LLM API key repository secret
  (`CURATE_LLM_API_KEY` or `OPENAI_API_KEY`).
- LLM configuration uses an OpenAI-compatible endpoint via `CURATE_LLM_API_KEY`
  (or `OPENAI_API_KEY`), `CURATE_LLM_MODEL`, and optional `CURATE_LLM_BASE_URL`.
  For Google Gemini, set `CURATE_LLM_MODEL=gemini-3.5-flash-lite` and
  `CURATE_LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`.
- High-signal packages with curated artifact hints are processed before the open
  lexical walk, so runs add meaningful entries instead of testing numeric
  placeholder packages.
- Local dry run: `python scripts/curate_lexical.py --dry-run`
- Manual package: `python scripts/curate_lexical.py --package Python_Dotenv`
- Tests: `python -m unittest discover -s tests -v`
- Implementation prompt: `docs/lexical-single-package-curation-prompt.md`

## Contract
- Files are served via raw GitHub URLs.
- Clients must cache with ETag/TTL and fall back to bundled defaults on failure.
- Patterns must be conservative/safe (no `*`, `**`, `/`, `.*`, no newlines).
