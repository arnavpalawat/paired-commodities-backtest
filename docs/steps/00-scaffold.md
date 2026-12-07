# Step 0: Scaffold

## What was built

Project structure, configuration, and documentation foundation:
- `.gitignore` — ignores `data/`, `__pycache__/`, generated reports, parquet files
- `README.md` — project overview, usage instructions
- `ASSUMPTIONS.md` — 17 documented assumptions covering data, options, execution, and walk-forward
- `config.yaml` — single source of truth for all configurable parameters
- `requirements.txt` — Python dependencies
- `src/__init__.py` — package marker with ROOT path helper
- `tests/__init__.py` — test package marker
- `docs/00-strategy-evaluation.md` — strategy description and prior evaluation findings

## Why

A config-driven design ensures all modules read the same parameters. Documenting assumptions upfront prevents silent inconsistencies between modules (e.g., fill timing, strike rounding).

## Key decisions

1. **Config-first**: Every tunable parameter lives in `config.yaml`, not scattered across source files.
2. **Parquet caching**: Faster than CSV for DataFrames with DatetimeIndex.
3. **No-lookahead as architecture**: The constraint is enforced at the data layer (rolling windows), signal layer (t/t+1 separation), and test layer (mutation tests).
