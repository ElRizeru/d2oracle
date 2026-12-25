## What changed

-

## Why

-

## Verification

- [ ] `uv run ruff check . && uv run ruff format --check .`
- [ ] `uv run pytest tests/ --ignore=tests/test_training_and_onnx.py` (or full suite with `--extra train` when touching `training/` or `shared/vocab.py`)
- [ ] `cd web && npm run fetch-models && npm run typecheck && npm test && npm run build` (when touching `web/`)

## Checklist

- [ ] One area per PR (`collector`, `shared`, `training`, `web`, `deploy`, or `docs`)
- [ ] Schema/model version constants bumped if Parquet, vocab, or ONNX contracts changed
- [ ] No secrets, `.env` values, or player-identifying fields (`steam_account_id`, nicknames) in public code/data
- [ ] No ML jargon or redundant toggles in user-facing UI copy
