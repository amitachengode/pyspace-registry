# pyspace-registry

General-purpose data registry for [`pyspace`](https://github.com/amitachengode/Py-Space).

## Namespaces

### `gitignore/`
Package-specific `.gitignore` rules consumed by `pyspace add/remove/gitignore`.

- `gitignore/packages.toml` — canonical mapping (`normalized-package-name -> patterns`)
- `gitignore/aliases.json` — alias -> canonical package name

## Contract
- Files are served via raw GitHub URLs.
- Clients must cache with ETag/TTL and fall back to bundled defaults on failure.
- Patterns must be conservative/safe (no `*`, `**`, `/`, `.*`, no newlines).
