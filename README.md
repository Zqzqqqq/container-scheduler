# Container Schedule New

A clean, core-first monorepo for chapter-based scheduling research.

## Layout

- `data/`: shared raw and processed datasets
- `foundation/`: reusable simulation foundation
- `ch3/`, `ch4/`, `ch5/`: chapter-local code that depends on `foundation/`
- `tests/`: foundation and integration tests
- `docs/`: design and architecture notes

## Principles

- `foundation/` must stay chapter-agnostic
- chapters may import `foundation/`
- chapters may not import each other
- no global mutable config module in the new codebase

## Quick Start

```powershell
python -m pip install -e .[dev]
pytest
python -m foundation.smoke
python -m ch3.train.smoke
```

## Chapter Integration

For guidance on how new chapter code should reuse the current simulation core,
see `docs/foundation-integration-guide.md`.
