# Project Guidelines (`d2oracle`)

These rules apply across `shared/`, `collector/`, `training/`, `web/`, `deploy/`, and `tests/`. Read them before changing architecture, code, workflows, or UI copy.

## 1. Product Scope & Architecture

`d2oracle` is a Dota 2 draft analytics tool for Immortal and pro matches on the active patch. Given up to 10 drafted heroes and positions (Safe carry, Mid lane, Offlane, Soft support, Hard support), it runs entirely in the browser to show win odds, match duration window, lane verdicts, `@10m` gold/XP leads, role-aware combat/economy/KDA projections, key items with timings, legal level `1–18` skill order, and tier `10/15/20/25` talents, plus match-pace recalculation.

Packages:
- `shared/`: single source of truth for URLs, enums, Arrow/Parquet schemas, Valve Dota 2 Datafeed and `dotaconstants` sync, and `vocab.json` generation.
- `collector/`: async Python daemon (targeted at a ~1 GB RAM VPS) discovering Immortal ranked and pro matches via Steam Web API, STRATZ GraphQL, and OpenDota REST, uploading zstd Parquet shards and `latest.json` to Hugging Face Hub (`rizeru/d2oracle-data`).
- `training/`: PyTorch training, evaluation, and ONNX export pipeline (`training/d2oracle_train.ipynb` for manual Google Colab T4 runs, ~12.7 GB system RAM).
- `web/`: static React + TypeScript + Vite SPA on GitHub Pages running client-side inference via `onnxruntime-web` (WASM).

Hard invariants:
- **Zero inference backend:** static hosting only, working without `COOP`/`COEP` headers (single-threaded WASM fallback). Keep browser model payload around 15–25 MB max.
- **Manual Colab training:** model changes must remain runnable end-to-end inside `training/d2oracle_train.ipynb`, pulling from HF and emitting ONNX files, `vocab.json`, and `model_config.json`.
- **Auto-patch lifecycle:** never hardcode patch names or game version IDs (`7.41f`, `7.42`, `190`, etc.). Collector detects the active patch from Valve `datafeed/patchnoteslist` plus STRATZ `GetGameVersions` (supporting Day-0 Valve-ahead collection) and switches cleanly; web reads patch metadata from the loaded bundle.
- **Ranked & Pro only:** never collect Unranked All Pick, Turbo, or custom lobbies. Enforce `lobbyType == "RANKED"` (`ALL_PICK_RANKED` / `CAPTAINS_MODE`) or league `CAPTAINS_MODE` with `leagueId`.
- **Unified Immortal + Pro pool:** do not add `is_pro` / `pro_emb` as a model input or ONNX tensor, and do not add an `Immortal pub | Pro match` switcher in the UI. Keep `is_pro` strictly as dataset metadata for diagnostics or optional loss weighting.
- **No static MMR ceilings:** MMR inflates over time. Use leaderboard discovery, Immortal bracket flags, and pro leagues.
- **No Telegram integration:** out of scope.
- **No blind trust in upstream telemetry:** upstream APIs emit missing IDs (`abilityId == 0` for new-hero talents), level truncation, delayed skill points, and secondary level `27–30` picks. Handle edge cases explicitly at ingestion/dataset boundaries and verify against real shards or responses.

## 2. Security, Secrets & Upstream APIs

This repository and the Hugging Face dataset are public.

- Never read, print, log, or commit `.env`, `STRATZ_TOKEN`, `STEAM_API_KEY`, `OPENDOTA_API_KEY`, or `HF_TOKEN`.
- Pass `STEAM_API_KEY` in the `x-webapi-key` header (never query strings) and redact secrets from exception messages and logs. Keep `.env.example` placeholder-only.
- Never write `steam_account_id`, Steam nicknames, or player-identifying fields into public Parquet shards (`PARQUET_ARROW_SCHEMA`). Keep `steam_account_id` strictly in local SQLite (`collector/db.py`).
- Respect API quotas and keep buffers below hard caps:
  - **Steam Web API (`IDOTA2Match_570`, `IGCVersion_570`):** 100k req/day cap; keep safe ceilings `rps <= 5`, `rpm <= 240`, `rpd <= 90000`. `GetMatchDetails/v1/` returns HTTP 500 on Dota 2 matches, so always use `GetMatchHistoryBySequenceNum/v1/` (keyed by STRATZ `sequenceNum`, coalesced into `matches_requested <= 100` batches).
  - **Valve Dota 2 Datafeed (`https://www.dota2.com/datafeed/`):** public constants (`patchnoteslist`, `patchnotes`, `herolist`, `herodata`, `itemlist`, `itemdata`, `abilitylist`), primary source for `shared/vocab.py`.
  - **STRATZ free token (live headers `x-ratelimit-limit-*`):** 8/s, 150/m, 1,500/h, 15,000/d (public docs quote different numbers). Keep `collector/config.py` ceilings at `le=15000` (`rps <= 6`, `rpm <= 130`, `rph <= 1350`, `rpd <= 14000`), trust `update_from_headers()`, and use a compact `soft_reserve`.
  - **OpenDota free tier:** 60/m, 3,000/d. Used for `proMatches`, `publicMatches`, and quota-guarded `matches/{id}` purchase recovery (pro down to 100/d, pub down to 400/d and 15/m).
- Verify GraphQL field names on STRATZ (`__type` introspection or live probes without leaking tokens) before changing queries. Prefer persisted fields (`abilities`, `stats.itemPurchases`) over `.dem` `playbackData` rebuild paths.

## 3. UI & Copy Rules

Target a sharp Dota 2 analytics UI (Dota2ProTracker / STRATZ caliber), not an ML demo.

- **No ML or dev jargon in user-facing copy:** avoid `quantiles`, `p25 / p50 / p75`, `interquartile range`, `autoregressive`, `softmax`, `multi-head`, `weights endpoint`, `onnxruntime-web`, `WASM`, `d128 / d192`, `2E/2D`, `gv 190`, `Use bundled`, latency badges (`8 ms`), `"Empty draft ready"`, `"curated matchup"`, or `"predicting from tensors"`.
- Present predictions in Dota 2 terms: win odds bar, duration window (`~38 min`, `37–41 min`), lane verdicts (`Won` / `Even` / `Lost`, `@10m +1.8k gold`), GPM/XPM/KDA ranges, damage/healing shares and DPM, level `1–18` skill grids, talents, and item progression with expected minutes.
- Keep branding crisp (`d2oracle`), with no marketing fluff.
- **Empty initial state:** `/` starts empty and compact (no auto-filled random draft, no tall black void). Hide `×` / remove buttons on empty slots.
- **No redundant controls or clutter:** no `Immortal pub | Pro match` switcher; do not repeat the header patch badge in the footer; no `P1..P5` codes next to role names; no outdated Valve hero role tags; no manual `Swap` button (use drag-and-drop) or manual `Recalculate` button. Footer links use inline SVG icons.
- **Numerical & layout sanity:** never render `NaN`, `Infinity`, `-0`, weirdly summing rounded percentages (`51% / 50%`), or unaligned bars. Zero horizontal overflow at `375px`, `1040px`, and `1440px`.

## 4. ML, Data Schema & ONNX Rules

- **Strict versioning:** bump `PARQUET_SCHEMA_VERSION`, `VOCAB_SCHEMA_VERSION`, `MODEL_SCHEMA_VERSION`, or `ENCODER_ARCH_VERSION` whenever schemas, vocab layout, model signatures, or architecture change. Fail loudly on mismatched artifacts across loading, resume, export, and browser startup.
- Keep `shared/`, `training/`, and `web/src/` aligned on slot ordering (Radiant pos 1–5 = `0..4`, Dire pos 1–5 = `5..9`), class encodings, and unit scales.
- **No train/val leakage:** split chronologically or grouped by `match_id`, never mixing players or mirror views across splits, and assert zero duplicate `match_id` overlap.
- **Loss scaling & Stage-2 conditioning:** normalize regression targets before loss computation so large counts (damage) do not drown out smaller heads. Detach Stage-1 representations and use scheduled teacher forcing into Stage-2; keep Stage-2 signals team-relative (`is_radiant`) and `duration_override` responsive at inference.
- **Build weights vs unbiased stats:** discrete build heads (`item_ce`, `skill`, `talent`) may down-weight losers (e.g., `0.35`) to recommend stronger builds while retaining rare-hero coverage. Continuous forecast heads (`duration`, `econ_kda`, `combat_rates`, `combat_shares`, `item_time`) must stay unweighted by match result.
- **Dataset sanitation:** handle `ability_id == 0` talent inference strictly from `train` data, keep level `27–30` secondary picks from overwriting tier `10/15/20/25` choices, and mask rare out-of-order delayed skill points to `IGNORE_INDEX` inside `training/dataset.py` while keeping inference masks legal.
- **ONNX parity & memory:** stay opset-17 safe (explicit attention projections and static matrix/index ops, no fused fastpaths or `GRU`/`Scan`). Use streaming shard loading (`build_streaming_datasets`) for Colab memory limits. Preserve hero-specific legal ability masks, `NON_LEVELABLE_ABILITY_NAMES`, and `LINKED_ABILITY_NAME_ALIASES`. Every model change requires `training/verify_onnx.py` parity checks and `web/tests/` updates.

## 5. Code & Prose Hygiene

- Leave no scratch scripts, debug prints, dead comments, unused imports, or commented-out experiments.
- Keep functions focused and avoid duplicating constants or lookup helpers across packages. Do not append blindly to already oversized files (`web/src/styles/app.css`, `web/src/components/BuildInspector.tsx`, `collector/validator.py`, `training/train.py`); extract clean helpers/components when changing those areas.
- Narrow `except` clauses to concrete expected errors (e.g., HTTP/parse/IO errors) instead of broad `except Exception` catches that hide real bugs.
- Do not add dead linter suppressions (e.g., `eslint-disable` without ESLint) or unchecked `# type: ignore` comments.
- Keep docs, PR descriptions, and commit messages direct and specific: state what changed and why, with no filler, fake contrasts ("not just X, it's Y"), or buzzwords.

## 6. Development Workflow & Verification Gates

- **Do not commit, push to GitHub, start long-running VPS collection, or upload to Hugging Face** unless the user explicitly asks.
- **Branches & small PRs:** work on short topic branches, keep one area per PR (`collector`, `training`, `web`, or `docs`), and merge via squash PRs into `main` rather than pushing directly. Use Conventional Commits (`feat(collector): ...`, `fix(web): ...`, `chore(ci): ...`, `docs: ...`).
- **Model binary policy:** do not commit historical copies of `*.onnx` in feature PRs; keep only the active deployed bundle in `web/public/models/` (target end state: host versioned weights on Hugging Face or GitHub Releases and fetch them during `deploy-pages.yml`).
- **CI & security:** pin GitHub Actions to full commit SHAs, avoid duplicating test/build steps across workflows, and keep Dependabot (`.github/dependabot.yml`), CodeQL (`.github/workflows/codeql.yml`), CodeRabbit (`.coderabbit.yaml`), and secret scanning push protection active. Keep `.coderabbit.yaml` in sync with architectural invariants above.
- **Local pre-commit:** `.pre-commit-config.yaml` runs file checks, `ruff check`, `ruff format --check`, and `gitleaks`.
- **Verification before claiming completion:**
  1. Python lint & format: `uv run ruff check . && uv run ruff format --check .`
  2. Python tests: `uv run pytest tests/ --ignore=tests/test_training_and_onnx.py` (collector & shared; run `uv sync --extra train && uv run pytest tests/test_training_and_onnx.py` when touching `training/` or `shared/vocab.py`).
  3. ONNX parity (when touching `shared/vocab.py` or `training/`): run export + `training/verify_onnx.py`.
  4. Frontend (when touching `web/`): `cd web && npm run typecheck && npm test && npm run build`.
  5. Browser check on `vite preview` (when changing UI): `375px`, `1040px`, and `1440px` — zero console/page errors, zero 404s, zero horizontal overflow, empty and populated 10-hero states checked.
- Report only observed command outputs, exact file paths, verified symbols, and verified API fields.
