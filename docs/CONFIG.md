# CONFIG.md — storage layout on this host

Optional reading. A fresh clone runs with the repo-local defaults
(`./models`, `./basalt`); this document describes only how *this*
workstation stores model data, and why.

Every `.env` key is documented where it belongs — in the commented
templates `.env.example` (root: engines, ports, build dir) and
`benchmarks/.env.example` (bench service).

## Why models live outside the repo

`~/code` rides the hourly TrueNAS replication of `home/vincent` (plus
sanoid snapshots). Multi-hundred-GB model packs are re-downloadable data —
keeping them in the repo bloats every pull and every snapshot. Instead the
models live on dedicated datasets of the internal NVMe pool `zfsdata`,
mounted under `/mnt/zdata/ai-models/`.

**Deck rule.** Actively served models stay on the internal NVMe pool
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

- Snapshots/replication: the pull task covers `home/vincent` only — these
  datasets are off the replication path by design, and `ai-models` takes no
  sanoid snapshots.
