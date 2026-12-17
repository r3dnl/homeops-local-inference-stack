# My local inference compose stack for Ninfer/Infernix/Basalt on RTX5090

## Background
**Context:** for my local agentic software engineering AI, I test and switch inference engine & models quite a lot. This project standardizes how I do this:
- a `switch.sh` that makes it easy to switch engine / model
- a `setup.sh` script that standardizes how to download and build
- docker compose stack -> makes it easier to switch, and makes build-/runtime dependencies manageable
- standardized way to set environment variables, how to store the models
- benchmark tool with standardized runs for comparing before / after
- if a new backend / model emerges, I simply ask my AI agent to investigate, recommend and (if positive) merge into this stack

## Status Quo
A minimal local inference stack: one GPU, three switchable engines —
[NInfer](https://github.com/Neroued/ninfer),
[Infernix](https://github.com/Wallawalla47/Infernix) and the
[Basalt](https://github.com/jesdga95/basalt) router — one OpenAI-compatible
endpoint on port **8020**, plus a benchmark service with a small GUI on port
**8040**.
Stripped-down, cleaned version of `~/repos/qwen3.8-27b-rtx5090`.

| Engine (compose profile) | Model served | Format |
|---|---|---|
| [`ninfer`](https://github.com/Neroued/ninfer) (default) | Qwen3.8-27B NVFP4 | single `.ninfer` artifact, ~17 GB |
| [`infernix`](https://github.com/Wallawalla47/Infernix) | Qwen3.8-Flash-Next (125B MoE) | `.infernix` shards + n-gram volume, ~130 GB |
| [`basalt`](https://github.com/jesdga95/basalt) | multi-model router: Qwen3.8-27B NVFP4, Qwen4-35B-A3B, Inkling-2-Mini (+ more — see `.env.example`) | `.basalt` packs, 17–123 GB each, one model in VRAM at a time |
| [`polystrata`](https://github.com/VecSzn/PolyStrata) (host mode, not compose) | DeepSeek V4 Flash / GLM 5.3 Flash (GGUF MoE) | streamed through the ZFS ARC |

Both publish host port 8020 with the same OpenAI-compatible API, so clients
(Pi, Open WebUI, Newelle, …) don't notice a switch. Only one engine runs at
a time (one GPU).

## Why this shape

- **Docker Compose**: the whole stack — engine, benchmark service, model
  mounts, GPU reservation, ports — is one declarative file. `docker compose
  up -d` brings it up on any box with Docker + the NVIDIA container toolkit;
  `down` takes it all out. No host Python environments, no install scripts
  mutating the system, and `docker compose config` shows the exact effective
  setup. Rebuild after touching an engine checkout with one `--build`.
- **`./switch.sh <engine>`**: one command swaps the backend *and* the model
  it serves (Qwen3.8-27B ↔ Qwen3.8-Flash-Next, or hands the whole box to
  PolyStrata for DeepSeek/GLM) behind the same endpoint —
  profile flip, clean teardown of the old engine (compose's `down` strands
  inactive-profile containers on the GPU), build-if-missing, and a smoke
  test that waits until `/v1/models` actually answers. Serve-config tweaks
  (context length, concurrency, KV dtype, draft tokens) are plain `.env`
  keys, so switching model *or* tuning a backend is one edit + one switch —
  no compose edits, and clients never change their URL or key.

## PolyStrata handover (DeepSeek V4 Flash / GLM 5.3 Flash)

`./switch.sh polystrata [model]` is the third mode — a host process, not a
compose service. It tears the compose stack down, raises the ZFS ARC
(PolyStrata streams its GGUF experts through the ARC as its page cache;
the Qwen engines must not boot against a fat ARC — switching back resets it
automatically), and runs PolyStrata's `run-<model>.sh`. `[model]` is a
regex against `run-*.sh`, newest first: `glm` → GLM 5.3 Flash, `dsv4` →
DeepSeek V4 Flash. Keep that terminal attached — closing it stops the
model. While handed over, model-to-model switching goes through PolyStrata
itself (`python3 polystrata.py --model <name>`); its server answers on the
same port 8020 and, with no api_key configured, is open to anything that
can reach it — put a gateway in front before exposing it. Coming back:
`./switch.sh ninfer` from another terminal. Upstream:
[VecSzn/PolyStrata](https://github.com/VecSzn/PolyStrata); install it with
PolyStrata's own setup (it writes the `run-<model>.sh` scripts this switch
launches).

## Requirements

- Docker + NVIDIA Container Toolkit (comment block at the top of `setup.sh`
  links the install guide)
- The engine source clones to build the images — house convention puts
  third-party clones under `~/repos` (`~/repos/ninfer`, `~/repos/Infernix`,
  `~/repos/basalt`); point `NINFER_BUILD_DIR` / `INFERNIX_BUILD_DIR` /
  `BASALT_BUILD_DIR` at them with absolute paths in `.env` (unset, compose
  falls back to sibling checkouts `../ninfer` / `../Infernix` / `../basalt`).
  Basalt releases weekly with deliberate breaking flag renames — build from
  a pinned tag: `git -C ~/repos/basalt checkout v0.7.2`
- ~20 GB disk for `./models/` (27B), plus ~130 GB NVMe for the Flash-Next
  model if you use the infernix engine, plus the `.basalt` packs you select
  with `BASALT_MODELS` (~70 GB for the shipped three-model default)

## First run

```sh
cp .env.example .env        # fill in NINFER_API_KEY (or leave empty on a trusted LAN)
./setup.sh                  # downloads tokenizer files + the .ninfer artifact (~17 GB)
                            # + the BASALT_MODELS packs (~70 GB default), and writes
                            #   basalt/basalt_config.json
docker compose up -d --build  # first build compiles the engine (slow, one-time)
# — or, after .env exists, just:
./switch.sh ninfer
```

Smoke test:

```sh
curl -s http://localhost:8020/v1/models | head   # add -H "Authorization: Bearer <key>" if set
```

## Switching engines

```sh
./switch.sh infernix    # stop 27B, start Flash-Next (first boot reads ~130 GB; up to 40 min)
./switch.sh basalt      # the Basalt router (multi-model, see below)
./switch.sh ninfer      # back to the quick one
./switch.sh polystrata glm   # hand the box to PolyStrata (GLM 5.3 Flash; dsv4 for DeepSeek)
```

`switch.sh` flips `COMPOSE_PROFILES` in `.env` (the single source of truth),
runs `docker compose down --remove-orphans`, removes containers the profile
change strands (they would keep holding port 8020 + the GPU), brings the
stack up (building only if the image was never built), and polls
`/v1/models` until the engine answers.

The Flash-Next model is **not** downloaded by `setup.sh` — one-time manual
download into the dir `INFERX_MODELS_DIR` points at (see `.env.example`;
the `<models dir>/ngram` mountpoint dir must exist).

### Basalt is a router, not a single-model engine

One `basalt` server holds a config (`basalt/basalt_config.json`, generated
by `setup.sh` from the `BASALT_MODELS` selection) listing several `.basalt`
packs. Exactly **one model is resident in VRAM**: the request's `model`
field (an alias like `qwen3.8-27b` or `qwen4-35b-a3b`) loads its pack on
first use and a swap evicts the previous model — conversations of at
least 8192 tokens survive that: the generated config gives the engine a
20 GiB disk conversation cache (written to the engine data dir, default
`./basalt/`), so a
returning session reads its state back instead of re-prefilling.
`/v1/models` lists the load states; the router itself answers within
seconds of container start, and `switch.sh` fires a best-effort
background `POST /v1/load` for the first configured pack — an unwarmed
model simply loads on the request that first names it. Clients keep the
same port + key as the other
engines; basalt additionally speaks the Anthropic API and exposes
`/health` + `/metrics`.

The two packs with an embedded n-gram lookup table (`qwen4-35b-a3b`,
`hy4-flash`) are stored by `setup.sh` under `$MODEL_DIR/ngram/`: give that
directory a dataset tuned for 4 KiB reads (`recordsize=8K
compression=off primarycache=metadata`, commands in the env template) or
the table lookups pay ~32x read amplification on the regular 128K/lz4
pool — `setup.sh` warns if it is not a mountpoint.

All model files (`MODEL_DIR`: packs, artifacts, tokenizer dir) and
basalt's writable engine dir (`BASALT_DATA_DIR`: generated config, engine
logs, expert disk tier, conversation cache — it grows) default to the
repo directory; both can point anywhere. On this deck they live on the
NVMe AI-models pool — the actively-used tier (`data-zfs` is a
USB-attached SSD for cold storage only): `MODEL_DIR=/mnt/zdata/ai-models/stack`,
`BASALT_DATA_DIR=/mnt/zdata/ai-models/stack-runtime`, with
`zfsdata/data/ai-models/basalt-ngram` mounted at `$MODEL_DIR/ngram`.

**Watch it live:** `http://localhost:8020/` serves basalt's own stats
page — per-second decode/prefill charts, the expert placement map (which
experts live in VRAM, RAM or NVMe — the Flash-Next/hy4 SSD story is drawn
there), and a model picker; its console tab asks for the stack API key.
The *history* goes to the homeops observer: it already scrapes
`192.168.2.3:8020/metrics` (job `deck`), so `basalt_*` series land in
VictoriaMetrics and Grafana's **Inference deck** dashboard
(`dashboards.home/d/deck-inference`, row 7 — plus `DeckBasalt*` alert
rules in the observer's vmalert config).

## Benchmarks (GUI + REST API on 8040)

The `bench` service (ninfer profile; `bench-basalt` on the basalt profile)
autostarts with the stack, touches the GPU only while a run is in flight, and
speaks a small REST API (endpoints documented in `benchmarks/server.py`).
A separate decoupled frontend — `bench-ui` / `bench-ui-basalt`, a plain
nginx service serving the static files in `benchmarks/ui/` — publishes host
port 8040 on all interfaces (`BENCH_HOST_PORT` in the root `.env`; same
listen rule as the engine on 8020): the GUI at the port root starts
benchmarks and renders the result metrics, and proxies the API paths to the
backend on the same origin.

Bench config lives in `benchmarks/.env` (copy `benchmarks/.env.example`;
gitignored) — engine credential, run defaults, the API access key, the
slider cap and the workload watermark. The root `.env` feeds the engines
only. With `BENCH_ACCESS_KEY` set, the API requires that bearer /
`x-api-key` (enter it in the GUI's API-key form); empty = open (trusted
LAN). It is independent of the engine key — rotating the engine key does
not lock you out of the bench API.

Every run is one concurrency grid: `parallel_bench.py` (the service's
runner) sweeps levels x contexts with warm-up + timed batches per combo and
an optional prefix-cache probe (cold vs. warm TTFT at concurrency 1). The
GUI's Run tab exposes the same knobs — dual-handle concurrency slider,
context checkboxes (2^10–2^20), runs slider, warm-up / cache-probe
toggles, freeform tags — plus a topology section (hostname / OS / GPU /
engine chips, model multi-select) injected as run tags, and a
projected-workload counter that warns above `BENCH_WORKLOAD_WATERMARK`
(Start stays possible). The Results tab lists past runs with tag-parsed
columns; clicking a row expands the per-model metric tables. The Compare
tab shows stored runs as a selection table (rerun groups merged into one
"combined" row, filterable by date range and model, plus warm-up and
cache-probe) and charts any metric over concurrency or context size, grouped by
model × engine, run, or model — plus a "what was measured" summary and
the cold-vs-warm TTFT probe table for the selected runs.

```sh
curl -s 127.0.0.1:8040/status                       # idle/active + last run
curl -s 127.0.0.1:8040/config                       # defaults, topology, watermark, models
curl -s -X POST 127.0.0.1:8040/bench \
     -d '{"levels": [1, 4], "contexts": [8192], "runs": 2, "cache_probe": true, "tags": ["smoke"]}' \
     -H 'content-type: application/json'
curl -s 127.0.0.1:8040/runs                         # run index, newest first
curl -s 127.0.0.1:8040/runs/<id>                    # index entry + full report JSON
curl -s 127.0.0.1:8040/metrics                      # Prometheus gauges, tagged per run
```

Runs also work without the service, straight from the terminal (deps land in
`.venv_download` via `setup.sh`):

```sh
.venv_download/bin/python benchmarks/parallel_bench.py --help   # unified grid runner
.venv_download/bin/python benchmarks/context_bench.py --help    # one-off context sweeps
```

Results (report JSONs + `runs.jsonl` index) land in `benchmarks/results/`,
shared between service runs and local runs.

## Day-2 operations

```sh
docker logs -f ninfer | tail      # engine log (also: infernix, basalt, bench, bench-basalt)
docker restart ninfer             # restart one service
docker compose down               # stop everything
docker compose up -d --build      # rebuild after touching the engine checkouts
```

Performance knobs are `.env`-overridable serve flags (context, concurrency,
KV dtype, draft tokens) — see the comment blocks in `.env.example` and
`docker-compose.yml`. The shipped profile assumes a dedicated GPU.
