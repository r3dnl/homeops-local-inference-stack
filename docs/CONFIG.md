# CONFIG.md

## `.env` keys

Both `docker compose` and `setup.sh` read the root `.env`. Bench-side knobs
live separately in `benchmarks/.env` (see *Bench keys* below).

### Active (basalt engine)

| Key | Value on this host (2026-12-19) | Notes |
|---|---|---|
| `COMPOSE_PROFILES` | `basalt` | engine selection; `./switch.sh basalt/ninfer/infernix` flips it, tears down, brings up, smoke tests |
| `BASALT_MODELS` | `"qwen4-35b-a3b qwen3.8-27b qwen3.8-flash-next inkling-2-mini mistral5 muse-glimmer-1.5"` | space-separated pack aliases; `setup.sh` downloads the selection and generates `basalt_config.json`. Empty = skip basalt. Available ids + sizes/behavior: `.env.example` (qwen3.8-27b 19.7 GiB · qwen4-35b-a3b 32 GiB + ngram · inkling-2-mini 18.3 GiB · qwen3.6-35b-a3b 21.1 GiB · gemma-4-26b-a4b 17.2 GiB · qwen3.8-flash-next 122.6 GiB, experts tier to RAM+SSD · hy4-flash 139.7 GiB · mistral5 55.2 GiB, locally converted, needs a v0.9.0+ engine checkout, pinned: v0.10.0 · muse-glimmer-1.5 17.98 GiB, dense NVFP4 + vision + DFlash 2 drafter, native since v0.10.0) |
| `MODEL_DIR` | `/mnt/zdata/ai-models/stack` | model files for every engine: packs, `.ninfer` artifacts, tokenizer dir |
| `BASALT_DATA_DIR` | `/mnt/zdata/ai-models/stack-runtime` (added to `.env` 12-19) | basalt's writable engine dir; unset falls back to repo-local `./basalt` (74G of cache on the replicated home) |
| `BASALT_BUILD_DIR` | `/home/vincent/repos/basalt` | build context for the basalt runtime image; unset falls back to a sibling `../basalt` that does not exist here. Checkout is `v0.10.0` — mistral5 ships natively since v0.9.0 (PR #3023's `m5n` branch closed unmerged); `.env` lines stay bare — compose folds an inline `#` note into the value — so the pin lives in this table; keep the checkout on it |
| `NINFER_API_KEY` | *(empty)* | bearer / `x-api-key` for the OpenAI-compatible API; empty = no auth — LAN only |
| `SERVED_MODEL_NAME` | `qwen4-35b-a3b` | client-facing default model name; with basalt the request's `model` field picks the pack, so this only seeds startup |
| `NINFER_HOST_PORT` | `8020` | host port for the engine API; container side is fixed (8080). Every engine publishes 8020 so clients don't notice a switch |
| `MODEL_REPO` | `gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090` | tokenizer source for the bench suite's token-accurate padding — **read by setup.sh only** (line 36; its default is the identical value), never by the engine or the bench containers; safe to remove from `.env` |
| `MODEL_SUBDIR` | `qwen3.8-27b-nvfp4` | tokenizer dir under `${MODEL_DIR}` (setup.sh downloads it). **Must stay in the root `.env`:** docker-compose.yml (lines 315, 370) interpolates `${MODEL_SUBDIR}` for the bench-container mounts, and compose reads interpolation from the project-directory `.env` — `benchmarks/.env` (env_file) only feeds container environments. The inline compose default is the identical value |
| `MODEL_REVISION` | *(unset)* | pins the tokenizer to a known-good HF revision (setup.sh default); empty = track latest |
| `HF_TOKEN` | *(secret)* | Hugging Face token for `setup.sh` downloads |
| `BENCH_HOST_PORT` | `8040` | bench GUI + control API (all interfaces); GUI served by the bench-ui nginx service |
| `BENCH_TIMEOUT_S` | *(removed from the root `.env` 12-19 — was a dead key)* | the bench reads it from `benchmarks/.env` (default 600); the root `.env` feeds engines/orchestration only |

### Dormant engines (only needed after `./switch.sh`)

Keep commented for basalt-only use; `switch.sh` keeps them launchable for the
C=8 aggregate A/B without these keys:

- **NInfer** (`COMPOSE_PROFILES=ninfer`): `NINFER_MAX_CONTEXT=262144`,
  `NINFER_MAX_CONCURRENCY=8`, `NINFER_KV_DTYPE=fp8`, `NINFER_DRAFT_TOKENS=3`
  (shipped dedicated-card max-performance profile), `NINFER_BUILD_DIR`,
  `NINFER_ARTIFACT=qwen3_8_27b_nvfp4.ninfer`, `NINFER_REVISION` (pinned to a
  known-good `neroued/Qwen3.8-27B-nvfp4-NInfer` revision).
- **Infernix** (`COMPOSE_PROFILES=infernix`): `INFERNIX_BUILD_DIR`,
  `INFERX_MODELS_DIR=/mnt/zdata/ai-models/infernix`,
  `INFERX_NGRAM_DIR=/mnt/zdata/ai-models/ngram` (the n-gram dir must exist
  even when empty — a missing mountpoint dir fails the container),
  `INFERX_ARTIFACT` / `INFERX_NGRAM_VOLUME` / `INFERX_MODEL_ID` /
  `INFERX_MAX_CONTEXT` / `INFERX_KV_CAPACITY` / `INFERX_MAX_CONCURRENCY` /
  `INFERX_KV_DTYPE` / `INFERX_RAM_HEADROOM_MIB` (shipped defaults:
  Flash-Next, full 262144 context, C=8, int8 KV, MTP drafting). Model is a
  one-time manual download, not fetched by setup.sh.
- **PolyStrata** (`./switch.sh polystrata`): `POLYSTRATA_DIR` (unset =
  `$HOME/repos/PolyStrata`), `POLY_ARC_GIB=76` (ARC budget while PolyStrata
  owns the box; the compose engines reset it back).
- **Optional**: `CONTAINER_NAME` (names the engine service; unset = the
  engine's default).

---

### Bench keys (`benchmarks/.env`, separate file)

`cp benchmarks/.env.example benchmarks/.env` (gitignored). Contains
`BENCH_BASE_URL`, `BENCH_API_KEY`, `BENCH_BASIC_AUTH`, `BENCH_MODEL`,
`BENCH_ACCESS_KEY`, `BENCH_LEVELS`, `BENCH_CONTEXTS`, `BENCH_TIMEOUT_S`.
Precedence for terminal runs: process environment > `benchmarks/.env` >
built-in defaults; in compose the service's `environment:` block wins over
this file.

---

## Migration record — 2026-12-19

Models moved off the replicated home onto the dedicated datasets:

- **Done:** `~/repos/ninfer/models` (22G, gitignored) →
  `/mnt/zdata/ai-models/ninfer-models`, symlinked back at the original path.
  Same evening: `~/repos/qwen3.8-27b-rtx5090/models` (40G) →
  `/mnt/zdata/ai-models/qwen3.8-27b-models` + three symlinks back (commit
  08fd85c; the `.gitkeep` deletion is expected — `git add -A` also swept the
  repo's other pending changes in).
- **Prepared (needs stack downtime — commands below):** the four `.basalt`
  packs + `ngram/Qwen4-35B-A3B-NVFP4.basalt` + tokenizer dirs (266G) →
  `/mnt/zdata/ai-models/stack`; `models/.cache/huggingface` (18G,
  re-downloadable) and `basalt/.cache` (74G regenerable runtime: conversation
  cache + flash-next expert SSD tier) deleted; `basalt_config.json` copied to
  `stack-runtime`. **Warning:** `.env` already points `MODEL_DIR` /
  `BASALT_DATA_DIR` at the empty datasets — the next `docker compose up`
  fails (`/data/basalt_config.json` missing, no packs) until the move runs;
  keep the stack down until then.

```sh
cd ~/code/homeops-local-inference-stack
docker compose down                       # basalt + bench-basalt + bench-ui-basalt
mv models/*.basalt /mnt/zdata/ai-models/stack/
mv models/ngram/Qwen4-35B-A3B-NVFP4.basalt /mnt/zdata/ai-models/stack/ngram/
rmdir models/ngram
mv models/inkling-2-mini models/ple models/qwen3.8-27b-nvfp4 /mnt/zdata/ai-models/stack/
rm -rf models/.cache                      # 18G hf cache, re-downloadable
cp basalt/basalt_config.json /mnt/zdata/ai-models/stack-runtime/
rm -rf basalt/.cache                      # 74G regenerable engine cache
# .env: add  BASALT_DATA_DIR=/mnt/zdata/ai-models/stack-runtime
docker compose up -d
curl -s localhost:8020/health && curl -s localhost:8020/v1/models   # smoke test
```

`setup.sh` must **not** be re-run with the new `MODEL_DIR` unless the packs
are already in place — and `mistral5` has no prebuilt pack (local conversion,
commands printed by setup.sh), so a fresh download cannot regenerate it.

---

## dedicated ZFS volume for AI models + every `.env` key

This stack serves multi-hundred-GB model packs. They never live in the repo or
under `$HOME`: `home/vincent` is snapshotted hourly (sanoid) and replicated
hourly to TrueNAS, so repo-local models would bloat both. Instead the models
live on dedicated datasets of the internal NVMe pool `zfsdata`, mounted under
`/mnt/zdata/ai-models/`.

**Deck rule.** Actively served models live on the internal NVMe pool
(`zfsdata` @ `/mnt/zdata`). `data-zfs` — the USB-attached 8 TB SSD shuttle —
is cold storage only (archives, `zfs send` payloads); its ~2.6× latency and
fraction of the bandwidth disqualify it from the serving path. See the vault
doc *98f. Portable 8TB ZFS Shuttle (data-zfs)*.

## ZFS layout

| Dataset | Mountpoint | Properties | Contents |
|---|---|---|---|
| `zfsdata/data/ai-models` | `/mnt/zdata/ai-models` | lz4 (pool default); sanoid `autosnap = 0` (re-downloadable) | parent: `polystrata` (~280G), `infernix` (~72G), `ngram` (~49G Infernix cache), `comfyui-models` (~40G), `ninfer-models` (22G, symlinked from `~/repos/ninfer/models`), `qwen3.8-27b-models` (40G, symlinked from `~/repos/qwen3.8-27b-rtx5090/models`), plus the three below |
| `zfsdata/data/ai-models/stack` | `/mnt/zdata/ai-models/stack` | lz4 inherited | **`MODEL_DIR`**: the `.basalt` packs, tokenizer dirs (`qwen3.8-27b-nvfp4`, `inkling-2-mini`, `ple`), `ngram/` (child mount) |
| `zfsdata/data/ai-models/stack-runtime` | `/mnt/zdata/ai-models/stack-runtime` | lz4 inherited | **`BASALT_DATA_DIR`**: generated `basalt_config.json` + engine HOME (conversation cache, expert SSD tier, logs) |
| `zfsdata/data/ai-models/basalt-ngram` | `/mnt/zdata/ai-models/stack/ngram` | `recordsize=8K`, `compression=off`, `primarycache=metadata` (all local) | n-gram-table packs (`Qwen4-35B-A3B-NVFP4.basalt`, 32 GiB). The engine reads the embedded table in 4 KiB synchronous reads; on the 128K/lz4 parent each read drags a whole block + lz4 decompress (~32× amplification at decode-critical latency) |

Recreate the volumes from scratch (all already exist on this workstation):

```sh
sudo zfs create zfsdata/data/ai-models/stack           # MODEL_DIR
sudo zfs create zfsdata/data/ai-models/stack-runtime   # BASALT_DATA_DIR
sudo zfs create -o recordsize=8K -o compression=off \
     -o primarycache=metadata zfsdata/data/ai-models/basalt-ngram
sudo zfs set mountpoint=/mnt/zdata/ai-models/stack/ngram \
     zfsdata/data/ai-models/basalt-ngram
sudo chown $USER /mnt/zdata/ai-models/stack \
                 /mnt/zdata/ai-models/stack-runtime \
                 /mnt/zdata/ai-models/stack/ngram
```

Notes:

- `setup.sh` reads `MODEL_DIR` / `BASALT_DATA_DIR` from `.env` (defaults
  `./models` and `./basalt` — repo-local, do not use on this host) and
  **warns but continues** if `$MODEL_DIR/ngram` is not a mountpoint.
- `docker-compose.yml` mounts `${MODEL_DIR:-./models}:/models:ro` for the
  basalt service and `${MODEL_DIR}/${MODEL_SUBDIR}` for bench-basalt; the
  engine sees the stable container path `/models`, so pack references inside
  `basalt_config.json` never change when the host location moves.
- Snapshots/replication: the pull task covers `home/vincent` only — these
  datasets are off the replication path by design, and `ai-models` takes no
  sanoid snapshots.
