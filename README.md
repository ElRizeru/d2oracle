<p align="center">
  <img src="web/public/logo.png" alt="d2oracle" width="96">
</p>

<h1 align="center">d2oracle</h1>

<p align="center">
  Dota 2 draft analysis on Immortal and pro matches from the current patch.<br>
  Pick ten heroes and get lanes, game length, win odds, and a build for every hero. Runs entirely in your browser.
</p>

<p align="center">
  <a href="https://github.com/ElRizeru/d2oracle/actions/workflows/ci.yml"><img src="https://github.com/ElRizeru/d2oracle/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
  <a href="https://huggingface.co/datasets/rizeru/d2oracle-data"><img src="https://img.shields.io/badge/dataset-Hugging%20Face-ffcc4d" alt="Dataset on Hugging Face"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776ab" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/web-React%20%2B%20ONNX-61dafb" alt="React + ONNX">
</p>

<p align="center">
  <b>English</b> · <a href="README.ru.md">Русский</a> · <a href="README.uk.md">Українська</a>
</p>

<p align="center">
  <a href="https://elrizeru.github.io/d2oracle/">
    <img src="docs/preview.png" alt="d2oracle draft analysis screenshot" width="900">
  </a>
</p>

---

## What you get

Put heroes into the ten slots (Radiant and Dire, positions 1–5). The forecast updates every time you change a pick:

- **Win odds** for both teams.
- **Lanes**: who is favored on top, mid, and bot, plus the expected gold and XP difference at 10:00.
- **Game length**: a typical window, e.g. "around 38 minutes, usually 33–44".
- **For each hero**: expected GPM, XPM, last hits, K/D/A, hero and tower damage, damage taken, healing, and that hero's share of the team total.
- **Build**: key items in order with the minute you'd usually finish them, skills for levels 1–18, and talents at 10/15/20/25.
- **Match pace**: switch between Auto, 25, 35, and 50 minutes to see how builds and stats change if the game turns out faster or slower than expected.

## Why it exists

Dota analytics sites are good at answering questions about **heroes**. Dotabuff, STRATZ and Dota2ProTracker show how a hero does in a given role, which heroes it beats in lane or pairs well with, and what high-ranked players build on it, filtered by bracket and position.

d2oracle tries to answer questions about **one specific match**: these ten heroes, in these roles. How will the lanes go, how long will the game last, and what should each hero build in this game?

Everything comes from a single model, so the answers fit together. If the model expects the carry to lose the lane, that hero's projected farm, item timings and build shift to match, because the item and stat predictions take the lane forecast into account.

The dataset is public and the whole pipeline is in this repo, from collecting data to the web page.

---

## How it works

```mermaid
flowchart LR
    A["Steam + Valve Datafeed + STRATZ + OpenDota"] --> B["Collector"]
    B --> C["Parquet shards on Hugging Face"]
    C --> D["Training (PyTorch)"]
    D --> E["ONNX + vocab.json"]
    E --> F["Static site (onnxruntime-web)"]
```

### 1. Collecting matches

The collector is an async Python service. It runs on its own, finds new matches, checks them, and publishes them to the dataset.

**Where matches come from.** It combines Steam, OpenDota, and STRATZ discovery sources:

1. **Steam & OpenDota live games (`GetTopLiveGame` / `GetLiveLeagueGames` and OpenDota `/live`)**: discovers active Immortal and tournament players along with delayed match IDs directly from live lobbies.
2. **OpenDota `proMatches` & `/explorer`**: fetches league games, including SQL Explorer pro discovery and backfill to the start of the patch.
3. **OpenDota `publicMatches`**: pulls recent ranked games with an Immortal average rank, looking 1–3 hours back so replays have time to parse.
4. **Snowball through players**: adds all ten players from each accepted match to a local queue, then polls STRATZ in batches of ten (falling back to Steam `GetMatchHistory`) for their recent games from the current patch.
5. **Leaderboard fallback**: seeds players from the regional leaderboards (Europe, Americas, SEA, China) whenever the queue runs dry and restarts the snowball.

There is no fixed MMR threshold anywhere. MMR inflates over time, so the collector relies on the Immortal bracket flag and league IDs instead.

**Combining Steam, STRATZ, and OpenDota.** By default (`COLLECTOR_BACKEND=hybrid`), match details are fetched in batches of 20 from STRATZ GraphQL and enriched by Steam `GetMatchHistoryBySequenceNum` (coalescing adjacent sequence numbers). An OpenDota fallback backend (`COLLECTOR_BACKEND=opendota`, still enriched by Steam when `STEAM_API_KEY` is set) and an optional `OPENDOTA_API_KEY` are also supported:

- **Steam Web API** supplies match and player stats (K/D/A, GPM, XPM, damage, final items) and complete `ability_upgrades` (fixing STRATZ's missing talent IDs on newer heroes and level truncation).
- **STRATZ** supplies replay-parsed signals: Immortal bracket verification, player roles (1–5), lane verdicts, `@10m` gold/XP leads, damage received, and purchase timestamps.
- **OpenDota `/matches/{id}`** supplements purchase timestamps on demand (within spare daily/minute quota) for pro and pub matches where final Steam inventories include key items that STRATZ missed. With `ENABLE_SHARD_REPAIR=true` (default), `collector/repair.py` also repairs historical Hugging Face shards in the background using spare STRATZ and OpenDota quota.

**What gets thrown out.** A match is kept only if:

- it's from the active patch, and is either a ranked game in the Immortal bracket (All Pick / Captains Mode) or a league Captains Mode game;
- it lasted at least 15 minutes;
- it's a clean 5v5 with no abandons, and every player has their own position from 1 to 5;
- item purchases and skill upgrades are present for all ten players.

Matches STRATZ hasn't finished parsing or Steam hasn't indexed yet go back into the queue for a retry. Everything else is rejected with a logged reason.

**What gets stored.** Heroes and positions, result, duration, lane results, gold and XP lead at 10:00, final stats per player, the full purchase history with timestamps, and the order of skill and talent upgrades. Player accounts and nicknames never reach the public dataset. Steam IDs live only in the collector's local SQLite and are used only for discovery.

Matches go out in batches as zstd-compressed Parquet files to [rizeru/d2oracle-data](https://huggingface.co/datasets/rizeru/d2oracle-data). Hero, item, ability, and talent metadata for the patch is built primarily from Valve's official Dota 2 Datafeed, merged with STRATZ and [dotaconstants](https://github.com/odota/dotaconstants) into `vocab.json`.

**Patches.** Every hour the collector checks both Valve's official `patchnoteslist` and STRATZ `gameVersions`. When a new patch drops, it flushes the old patch buffer and switches immediately (even on Day 0 before third-party trackers update). Patch names are never hard-coded.

API limits are tracked separately per second, minute, hour, and day, with margins below the official caps (including Steam's 100k/day limit and live STRATZ/OpenDota headers).

### 2. The model

The model is a Transformer in two stages: first it predicts the match as a whole, then each hero within that match.

#### Input

Each of the ten slots is a hero and a position embedding summed together (side-neutral in Stage 1), prepended with a learned `cls_token` (11 tokens total). A 2-layer side-equivariant Transformer (6 attention heads, width 192, default FFN 512; exact deployed dimensions live in `model_config.json`) passes messages with learned same-team, opponent, lane-partner, direct-lane-opponent, self, and CLS relative attention biases instead of an absolute Radiant/Dire token, while masking out empty slots. That keeps Stage-1 evaluations consistent when Radiant and Dire are swapped.

#### Stage 1: the match

| What | How it's computed |
|---|---|
| **Win** | An L2-regularized Bilinear Factorization Machine (hero and hero×role biases, teammate synergy factors, antisymmetric overall and direct-lane counter factors, and a map-side (Radiant/Dire) bias) plus a bounded (`tanh`) antisymmetric Transformer residual for higher-order team-comp synergies, calibrated on validation with scalar temperature scaling before Stage 2 runs. |
| **Duration** | Three numbers: a lower bound, a typical value, and an upper bound, pooled symmetrically so team swaps don't shift match length. |
| **Lanes** | A mirror safelane-vs-offlane head shared across Top and Bot plus an antisymmetric/symmetric Mid head predict STRATZ's 5 ordinal lane levels (stomp / win / tie), calibrate them with scalar `lane_temperature`, and collapse them into three probabilities: Radiant wins, even, Dire wins. |
| **Leads at 10:00** | Antisymmetric gold and XP difference between the teams. |

#### Stage 2: each hero

The Stage-1 forecast becomes a short vector per slot from that team's perspective ("we're expected to win at 58%, my lane is probably lost, the game is around 40 minutes"). Dedicated Stage-2 hero and position embeddings (with nonlinear hero×role mixing for flex picks) are combined with the detached Stage-1 draft summary, modulated by the scenario via FiLM, and refined by a 3-layer Stage-2 Transformer with learned same-team, opponent, lane-partner, direct-lane-opponent, and self relative attention biases before the hero heads run.

The Match pace buttons on the site plug straight into this spot. They replace the predicted duration with the user's selected pace, and the Stage-2 encoder + item decoder re-evaluate.

Items are generated by a separate small decoder (3 layers by default), one at a time, like words in a sentence. Each next item looks at what's already bought and at the whole draft. Along with each item it predicts the minute of purchase.

### 3. Training: what the model gets penalized for

Each output has its own loss. Before anything is added up, values are brought to a comparable scale (minutes in tens, gold in thousands, damage per minute in hundreds). Otherwise hero damage, measured in tens of thousands, would drown out everything else.

**Win.** The model outputs a probability. The penalty is log loss with 1% label smoothing, paired with decoupled active-batch L2 regularization on the Bilinear FM biases and pairwise synergy/counter factors so rare matchups don't overfit into extreme odds.

**Duration.** Pinball loss, a separate one for each of the three numbers. For the lower bound, overshooting costs three times more than undershooting. For the upper bound it's the reverse, and the middle number is penalized symmetrically. As a result, about half of real games land inside the predicted window, and the window gets wider for drafts where the outcome is less clear.

**Lanes.** Multi-class log loss blending the collapsed 3-class probabilities (`Radiant / Even / Dire`) with STRATZ's full 5-class ordinal outcome labels (stomp vs. regular win vs. tie), plus a squared-CDF EMD term. Lanes STRATZ has no result for are skipped.

**Leads at 10:00.** Huber loss on the gold and XP gap in thousands. Small errors are penalized quadratically, large ones linearly, so a single match with an 8k lead doesn't pull the whole model toward itself. If a match has no leads data, that term is skipped.

**Damage and healing per minute.** Also Huber, but each stat has its own scale. For tower damage and healing the quadratic zone is wider: most heroes have nearly zero there, and a regular loss would teach the model to always answer "zero".

**Share of team total.** For each team, the model gives a split of damage, tower damage, damage taken, and healing across its five heroes, adding up to 100%. The penalty is KL divergence between the predicted split and the real one.

**Economy and K/D/A.** GPM, XPM, last hits per minute, and kills, deaths, and assists per 10 minutes, each as a range with pinball loss, the same as duration. The per-10-minute form lets the site rescale them to any game length.

**Skills.** At each of the 18 levels the model chooses among this hero's abilities and attributes (with talents selected independently at levels 10, 15, 20, and 25). Other heroes' abilities are masked out completely. A causal attention block lets each level see earlier picks, and the loss combines per-level cross-entropy with a soft cumulative rank-cap penalty (handling hero-specific exceptions like Invoker or Meepo). The site then enforces exact game rules: ultimate at 6/12/18 and ability rank ceilings.

**Talents.** Left or right on each of the four tiers, cross-entropy.

**Items.** Cross-entropy on the next item, plus Huber on its purchase minute with a monotonicity penalty. Per-position `<EOS>` stopping thresholds are tuned on validation, stored in `model_config.json`, and applied at inference. Only key items count: finished items from 800 gold and up, plus Blink, Shard, Rapier, Moon Shard, and Ghost Scepter. Consumables are dropped, upgrade variants (Dagon 2–5, Boots of Travel 2, and Aghanim's Blessing) are merged into their base items, and components that auto-combined into an item within 5 seconds are removed.

#### Winners' builds vs. honest stats

Items, skills, and talents are **recommendations**, so the losing team's builds count with weight 0.35. The model learns mostly from builds that won, but still sees losing games for rarely picked heroes.

Duration, economy, damage, and item timings are **forecasts**, so they're trained on everyone equally. Otherwise a hero in a bad draft would get projections that are too rosy.

#### Training schedule

1. **Phase one**: only the Stage-1 backbone, Bilinear FM, and match-level heads, trained on pruned Stage-1 tensors with early stopping. By default Stage 1 takes 35% of total epochs (7 of 20); the Colab notebook enables `auto_schedule`, which scales batch size and Phase-1/Phase-2 epoch budgets to the dataset size.
2. Next, scalar `win_temperature` and `lane_temperature` are fitted on validation NLL for the best Phase-one checkpoint, and Stage 1 is **frozen** so Stage-2 gradients cannot corrupt its calibration.
3. **Phase two**: dedicated Stage-2 backbone, hero heads, and the item decoder, with early stopping and EMA weight evaluation. At first they're often given the true game situation instead of the predicted one (true result, true lanes). That share decays from 50% down to 0% over training, so by the end the model relies on its own forecasts. True duration with slight noise is mixed in throughout, so the Match pace buttons keep having an effect.

Optimizer: AdamW (separate LR and weight-decay groups for the Bilinear FM and Transformers, excluding 1D biases and LayerNorm weights from decay) with warmup and cosine decay, mixed precision, gradient clipping, compact `int16`/`int8`/`bool` tensor storage, and GPU tensor caching when VRAM allows. Exact hyperparameters live in `training/config.py` and `training/d2oracle_train.ipynb`.

#### How quality is checked

The newest 10% of matches go to validation. The split is by date, duplicates are removed by `match_id`, and the code fails if the same match ends up on both sides. Tracked metrics: win accuracy, ROC-AUC, ECE and Brier score, mean error in minutes for duration, lane accuracy, mean error in gold and XP at 10:00, error and interval coverage for GPM/XPM/KDA and damage, next-item accuracy and greedy item-set F1, skill accuracy at each level, raw skill rank legality, and error in item purchase minute. Pro and pub matches are also reported separately.

### 4. On the site

The trained model is exported to ONNX (opset 17) as two files: the encoder (~9.1 MiB) and the item decoder (~3.9 MiB). Together with `vocab.json` (~0.5 MiB), the bundle is ~13.5 MiB total, and the browser downloads it once.

The site is a static React + TypeScript app built with Vite, hosted on GitHub Pages. Inference happens on your device via `onnxruntime-web` in single-threaded WebAssembly, so it doesn't need special server headers and works on plain static hosting. Your draft never leaves your browser.

To make the model export cleanly and run in the browser, attention is written out as plain matrix multiplications, with no fused PyTorch kernels or recurrent layers. After each export, `verify_onnx.py` checks that PyTorch and ONNX Runtime give the same numbers. The browser also checks the schema versions of the model, the vocabulary, and the dataset, and refuses to start on a mismatched set instead of quietly giving nonsense.

The draft is saved in the page URL, so you can share a link.

---

## Repository layout

```
d2oracle/
├── shared/            # constants, Parquet schema, Valve Datafeed & vocab.json builder
├── collector/         # collector service
│   ├── cli.py             # CLI entrypoint and argument parsing
│   ├── config.py          # pydantic settings and rate-limit ceilings
│   ├── db.py              # SQLite WAL queues, match buffer, repair state
│   ├── main.py            # CollectorRunner orchestration loop
│   ├── ingestion.py       # match/batch ingestion and Steam/OpenDota enrichment
│   ├── discovery.py       # Steam/OpenDota live, pro/explorer, public, BFS, leaderboard discovery
│   ├── validator.py       # Steam+STRATZ merge, filters, Parquet rows
│   ├── validator_common.py    # shared validation and upgrade-alignment helpers
│   ├── validator_opendota.py  # OpenDota+Steam validation and position/lane inference
│   ├── patch_manager.py   # Valve+STRATZ patch tracking and switching
│   ├── parquet_writer.py  # zstd Parquet shard writer
│   ├── repair.py          # background repair of historical HF shards
│   ├── rate_limit.py      # multi-window API rate limiters
│   └── clients/           # Steam, STRATZ, OpenDota, Hugging Face
├── training/          # model, losses, training, ONNX export
│   ├── config.py
│   ├── model.py
│   ├── losses.py
│   ├── dataset.py
│   ├── train.py
│   ├── checkpointing.py
│   ├── calibration.py
│   ├── diagnostics.py
│   ├── export_onnx.py
│   ├── verify_onnx.py
│   └── d2oracle_train.ipynb
├── web/               # website (React + Vite + onnxruntime-web)
│   ├── scripts/           # fetch-models.mjs (weights download), sync-ort.mjs (WASM runtime copy)
│   └── tests/             # frontend unit tests
├── deploy/            # Dockerfile, docker-compose, systemd unit for the collector
└── tests/             # Python tests
```

## Running it

You'll need Python 3.11+ and [uv](https://docs.astral.sh/uv/). For the site you'll also need Node.js.

**Collector**

```bash
uv sync
cp .env.example .env   # add HF_TOKEN, STRATZ_TOKEN for hybrid mode, and optional STEAM_API_KEY

uv run d2oracle-collector --dry-run --no-upload   # ~20 matches, local only
uv run d2oracle-collector                          # continuous collection
```

To run it as a service: `docker compose -f deploy/docker-compose.yml up -d`.

**Training**

The simplest option is to open `training/d2oracle_train.ipynb` in any Jupyter environment with a GPU. The notebook downloads the dataset from Hugging Face, trains the model, checks the export, and packages the finished bundle for the site. Or from the command line:

```bash
uv sync --extra train
uv run python -m training.train --epochs 20
```

**Site**

```bash
cd web
npm install
npm run fetch-models   # download and verify ONNX weights from GitHub Releases
npm run dev            # dev server
npm run build          # build into web/dist
```

Metadata files (`vocab.json`, `model_config.json`, `weights-manifest.json`) are tracked in `web/public/models/`, while `npm run fetch-models` downloads and verifies `d2oracle_encoder.onnx` and `d2oracle_item_decoder.onnx` from GitHub Releases.

**Checks**

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest tests/ --ignore=tests/test_training_and_onnx.py   # collector & shared
# Full suite (requires PyTorch / ONNX from the train extra):
uv sync --extra train && uv run pytest
cd web && npm run fetch-models && npm run typecheck && npm test && npm run build
```

## Thanks

- [Valve / Steam Web API](https://developer.valvesoftware.com/wiki/Steam_Web_API) and Dota 2 Datafeed: official match stats, skill/talent upgrades, and Day-0 hero/item constants.
- [STRATZ](https://stratz.com/): parsed match analytics, roles, lane results, and `@10m` leads.
- [OpenDota](https://www.opendota.com/): finding public and pro matches, and the [dotaconstants](https://github.com/odota/dotaconstants) project.
- [ONNX Runtime](https://onnxruntime.ai/): running the model in the browser.

d2oracle is not affiliated with Valve. Dota 2 is a trademark of Valve Corporation.

## License

[MIT](LICENSE) © ElRizeru
