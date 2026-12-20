# AGENTS.md — homeops-local-inference-stack

## Placement rule: model files and engine data never live in this repo

`~/code` rides the hourly TrueNAS replication of `home/vincent` (plus sanoid
snapshots). Multi-hundred-GB model packs are re-downloadable data — keeping
them in the repo bloats every pull and every snapshot.

- `MODEL_DIR=/mnt/zdata/ai-models/stack` — ZFS dataset
  `zfsdata/data/ai-models/stack`: the `.basalt` packs, the tokenizer dirs, and
  `ngram/`.
- `ngram/` must be its own dataset mount: `zfsdata/data/ai-models/basalt-ngram`
  (`recordsize=8K`, `compression=off`, `primarycache=metadata`) — the engine
  reads n-gram tables in 4 KiB synchronous reads, and 128K/lz4 underneath
  amplifies every read ~32×. `setup.sh` warns when `$MODEL_DIR/ngram` is not
  a mountpoint.
- `BASALT_DATA_DIR=/mnt/zdata/ai-models/stack-runtime` — the writable engine
  dir: generated `basalt_config.json`, conversation cache (20 GiB budget),
  expert SSD tier, logs.
- Actively served models stay on the internal NVMe pool (`zfsdata`, mounted at
  `/mnt/zdata`). `data-zfs` (USB-attached 8 TB SSD shuttle) is **cold storage
  only** — archives and `zfs send` payloads, never the serving path.
- Engine build pin: `~/repos/basalt` is checked out to the pinned tag noted
  in `setup.sh` / `docker-compose.yml` (basalt ships weekly with deliberate
  breaking flag renames).
  Keep `.env` lines bare — compose folds an inline `#` note into the value.

Full volume setup (creation commands, properties): **docs/CONFIG.md**.
Every `.env` key: the commented templates **`.env.example`** and
**`benchmarks/.env.example`**.
