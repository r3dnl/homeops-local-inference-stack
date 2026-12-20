#!/usr/bin/env bash
# setup.sh — download the model assets into ./models/. What it fetches
# depends on COMPOSE_PROFILES (read from .env): the tokenizer files are
# always downloaded (the bench suite needs ./models/<subdir>/tokenizer.json
# for token-accurate padding); the ~17 GB NInfer .ninfer artifact is fetched
# ONLY for the ninfer profile; and when BASALT_MODELS is set (see
# .env.example), the selected .basalt packs are downloaded and
# basalt/basalt_config.json is (re)generated for the router service. The
# Flash-Next (infernix) model is a separate one-time manual download, never
# fetched here.
set -euo pipefail

# Requirements: Docker + the NVIDIA Container Toolkit
# https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
#   sudo apt-get install -y nvidia-container-toolkit
#   sudo nvidia-ctk runtime configure --runtime=docker
#   sudo systemctl restart docker

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Pick up model selection from .env (same keys docker compose uses):
#   MODEL_REPO, MODEL_SUBDIR
if [ -f "${ROOT_DIR}/.env" ]; then
  set -a
  . "${ROOT_DIR}/.env"
  set +a
fi

MODEL_DIR="${MODEL_DIR:-${ROOT_DIR}/models}"
BASALT_DATA_DIR="${BASALT_DATA_DIR:-${ROOT_DIR}/basalt}"  # basalt engine dir: generated config + the /data bind
# Tokenizer source (Apache-2.0, RTX 5090 NVFP4 export of Qwen/Qwen3.8-27B):
#   https://huggingface.co/gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090
# The bench suite needs ./models/<subdir>/tokenizer.json for token-accurate
# padding. (The NInfer engine reads its own tokenizer and chat template from
# the .ninfer artifact.)
MODEL_REPO="${MODEL_REPO:-gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090}"
MODEL_SUBDIR="${MODEL_SUBDIR:-qwen3.8-27b-nvfp4}"
# Tokenizer revision (known-good state, 2026-08-22) — pinned so a re-run
# always fetches exactly what was tested. Override via .env; set
# MODEL_REVISION= (empty) to always track the latest tokenizer files.
MODEL_REVISION="${MODEL_REVISION:-0cc27958cefbbe231782ec8511de8c4eb5233348}"
# NInfer engine artifact (v3 .ninfer, single ~17 GB file: weights, config,
# bindings, tokenizer, chat template, MTP companion weights). Pinned to a
# known-good revision so a re-run fetches exactly what was tested
# (2026-09-29). Override via .env; set NINFER_REVISION= (empty) to always
# track the latest artifact instead.
NINFER_ARTIFACT_REPO="${NINFER_ARTIFACT_REPO:-neroued/Qwen3.8-27B-nvfp4-NInfer}"
NINFER_ARTIFACT="${NINFER_ARTIFACT:-qwen3_8_27b_nvfp4.ninfer}"
NINFER_REVISION="${NINFER_REVISION:-a107ba1b5b0609d9ca90d5ed61439f5f5cc7d64d}"
# Basalt (router engine, COMPOSE_PROFILES=basalt): BASALT_MODELS is a
# space-separated id list (menu + sizes in .env.example). Empty/unset =
# basalt untouched (the ninfer-only default; switch.sh then fails fast).
# Packs track the LATEST HF revision — hf download skips files already
# present, so re-runs are cheap. No pin (no per-repo revision key per
# pack); for a pinned re-run record `sha256sum models/*.basalt`.
BASALT_MODELS="${BASALT_MODELS:-}"
# id -> "repo packfile alias kv [ssd]". kv is per entry on purpose: the
# allowed dtypes differ per architecture and a value a model refuses stops
# the whole server at boot. `ssd` adds "stall-seconds": 120 — the default
# 60 s stall watchdog is too tight for packs whose prompt layers read
# experts from the SSD tier (basalt issue #1076). hy4 uses the COMMUNITY
# Q4_K/Q3_K hybrid pack (139.7 GiB disk / 71 GiB RAM): the official
# 147.8 GiB pack wants 128 GB of RAM ("96 GB tight"), so on a 96 GB host
# the hybrid is the safe variant — swap the repo/pack line to use it.
basalt_pack() {
  case "$1" in
    qwen3.8-27b)        echo "jesdga/Qwen3.8-27B-Basalt Qwen3.8-27B-QUASAR-NVFP4.basalt qwen3.8-27b int8" ;;
    # 'ngram' flag = pack embeds an n-gram table that basalt reads in 4 KiB
    # synchronous reads; it lands under models/ngram (see download loop).
    qwen4-35b-a3b)      echo "jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt qwen4-35b-a3b int8 ngram" ;;
    inkling-2-mini)     echo "jesdga/Inkling-2-Mini-Basalt Inkling-2-Mini-NVFP4-MX8.basalt inkling-2-mini int8" ;;
    qwen3.6-35b-a3b)    echo "jesdga/Qwen3.6-35B-A3B-Basalt Qwen3.6-35B-A3B-NVFP4.basalt qwen3.6-35b-a3b int8" ;;
    gemma-4-26b-a4b)    echo "jesdga/Gemma-4-Basalt Gemma-4-26B-A4B-it-NVFP4-F8.basalt gemma-4-26b-a4b fp8" ;;
    qwen3.8-flash-next) echo "jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-NVFP4-DQ6_K.basalt qwen3.8-flash-next int8 ssd" ;;
    hy4-flash)          echo "florian862-art/Hy4-flash-Hybrid-Q4_K-Q3_K-Basalt Hy4-flash-Hybrid-25L-Q4_K-16L-Q3_K.basalt hy4-flash fp8 ssd ngram" ;;
    # 'local' flag = no prebuilt pack on HF; build it once from Mistral's
    # checkpoint with the engine checkout's converter (mistral5 is native
    # since v0.9.0 — the checkout must be v0.9.0 or newer, pinned: v0.10.0;
    # PR #3023's m5n branch is closed unmerged):
    #   hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./Mistral-5-Nano-Preview
    #   python3 tools/convert/convert.py --checkpoint ./Mistral-5-Nano-Preview \
    #     --out "${MODEL_DIR}/Mistral-5-Nano-Preview-MXFP4.basalt" --workers 16
    mistral5)           echo "mistralai/NemoChonk-Nano-95B-A7B-Preview Mistral-5-Nano-Preview-MXFP4.basalt mistral5 fp8 local" ;;
    # dense 30B, prebuilt pack of Meta's NVFP4 release bytes; carries the
    # vision tower + DFlash 2 drafter (engine-level vision dynamic applies,
    # no per-entry vision key). int8 KV = 256K context on the card; the 1M
    # ceiling needs --kv nvfp4 (3.7 KiB/position on the 13 global layers).
    muse-glimmer-1.5)   echo "jesdga/Muse-Glimmer-1.5-Basalt Muse-Glimmer-1.5-30B-NVFP4.basalt muse-glimmer-1.5 int8" ;;
    *) return 1 ;;
  esac
}
VENV_DIR="${ROOT_DIR}/.venv_download"

mkdir -p "${MODEL_DIR}"

echo "Setup root: ${ROOT_DIR}"
echo "Model dir:  ${MODEL_DIR}/${MODEL_SUBDIR}"
echo "Setting up virtual environment..."

# Create the virtual environment if it doesn't exist. uv when it is on PATH,
# stdlib venv otherwise so a host without uv can still run setup.
if [ ! -d "${VENV_DIR}" ]; then
  if command -v uv >/dev/null 2>&1; then
    echo "Creating venv with uv for ${VENV_DIR}"
    uv venv "${VENV_DIR}"
  else
    echo "uv not on PATH; creating venv with python3 -m venv for ${VENV_DIR}"
    python3 -m venv "${VENV_DIR}"
  fi
fi

# Activate the virtual environment
source "${VENV_DIR}/bin/activate"

# Resolve the uv binary. sudo resets PATH to the restricted secure_path, so a
# per-user uv install (~/.local/bin or ~/.cargo/bin) is invisible to this
# script; probe the usual install locations, including the invoking user's
# home (under sudo $HOME is /root). If uv truly is absent, install_pkgs
# below falls back to the venv's pip instead.
UV="$(command -v uv || true)"
if [ -z "${UV}" ]; then
  UV_PROBE_DIRS=("${HOME}/.local/bin" "${HOME}/.cargo/bin" /usr/local/bin)
  if [ -n "${SUDO_USER:-}" ]; then
    UV_PROBE_DIRS+=("/home/${SUDO_USER}/.local/bin" "/home/${SUDO_USER}/.cargo/bin")
  fi
  for d in "${UV_PROBE_DIRS[@]}"; do
    if [ -x "${d}/uv" ]; then
      UV="${d}/uv"
      break
    fi
  done
fi
[ -n "${UV}" ] && echo "Using uv: ${UV}"

# Install packages into the venv with uv when available, else with the
# venv's pip. uv-created venvs ship without pip, so bootstrap it via
# ensurepip (bundled with CPython) on first use.
install_pkgs() {
  if [ -n "${UV}" ]; then
    "${UV}" pip install --python "${VENV_DIR}/bin/python" "$@"
  else
    if ! "${VENV_DIR}/bin/python" -m pip --version >/dev/null 2>&1; then
      echo "uv not found; bootstrapping pip into ${VENV_DIR} (ensurepip)..."
      "${VENV_DIR}/bin/python" -m ensurepip --upgrade
    fi
    "${VENV_DIR}/bin/python" -m pip install "$@"
  fi
}

# Install huggingface_hub (pinned) if the new 'hf' CLI is not present.
if ! command -v hf >/dev/null 2>&1; then
  echo "Installing huggingface_hub (pinned)..."
  install_pkgs "huggingface_hub[cli]==1.27.0"
fi

# Benchmark-suite deps (benchmarks/*.py, for local runs): tokenizers for
# token-accurate padding, httpx for the fast streaming transport.
echo "Installing benchmark dependencies into ${VENV_DIR} (tokenizers, httpx)..."
install_pkgs tokenizers httpx

# Pinned, accelerated download via Xet (replacing hf_transfer). The engine
# artifact carries its own tokenizer, so the ~18.8 GB of HF weights are not
# downloaded — only the small tokenizer files for the bench suite.
REV_ARGS=()
[ -n "${MODEL_REVISION}" ] && REV_ARGS+=(--revision "${MODEL_REVISION}")

echo "About to download hf tokenizer files from ${MODEL_REPO}${MODEL_REVISION:+ @ ${MODEL_REVISION}}:"
echo "hf download ${MODEL_REPO} tokenizer.json tokenizer_config.json ${REV_ARGS[@]+${REV_ARGS[@]}} --local-dir ${MODEL_DIR}/${MODEL_SUBDIR}"

HF_XET_HIGH_PERFORMANCE=1 hf download \
  "${MODEL_REPO}" \
  tokenizer.json \
  tokenizer_config.json \
  ${REV_ARGS[@]+"${REV_ARGS[@]}"} \
  --local-dir "${MODEL_DIR}/${MODEL_SUBDIR}"

NINFER_REV_ARGS=()
[ -n "${NINFER_REVISION}" ] && NINFER_REV_ARGS+=(--revision "${NINFER_REVISION}")
# Only the ninfer engine loads the .ninfer artifact. The basalt router reads
# .basalt packs, infernix reads .infernix + .ngram, polystrata is its own
# thing — skip the ~17 GB download for those. No COMPOSE_PROFILES (fresh
# clone, no .env) falls back to the repo's historic default: fetch it.
case "${COMPOSE_PROFILES:-ninfer}" in
  ninfer)
    echo "About to download the NInfer artifact (~17 GB) ${NINFER_ARTIFACT}${NINFER_REVISION:+ @ ${NINFER_REVISION}}:"
    echo "hf download ${NINFER_ARTIFACT_REPO} ${NINFER_ARTIFACT} ${NINFER_REV_ARGS[@]+${NINFER_REV_ARGS[@]}} --local-dir ${MODEL_DIR}"

    HF_XET_HIGH_PERFORMANCE=1 hf download \
      "${NINFER_ARTIFACT_REPO}" \
      "${NINFER_ARTIFACT}" \
      ${NINFER_REV_ARGS[@]+"${NINFER_REV_ARGS[@]}"} \
      --local-dir "${MODEL_DIR}"
    ;;
  *)
    echo "Skipping the NInfer artifact download (COMPOSE_PROFILES=${COMPOSE_PROFILES}; that engine does not read .ninfer)."
    ;;
esac

# --- Basalt packs + router config (only when BASALT_MODELS is set) ---
if [ -n "${BASALT_MODELS}" ]; then
  ENTRIES=()
  for bid in ${BASALT_MODELS}; do
    spec="$(basalt_pack "${bid}")" || {
      echo "BASALT_MODELS: unknown id '${bid}' — known: qwen3.8-27b qwen4-35b-a3b inkling-2-mini qwen3.6-35b-a3b gemma-4-26b-a4b qwen3.8-flash-next hy4-flash mistral5 muse-glimmer-1.5 (sizes/RAM needs: .env.example)" >&2
      exit 1
    }
    # shellcheck disable=SC2086  # word-split the fixed 4-5 field table row
    set -- ${spec}
    brepo="$1"; bpack="$2"; bal="$3"; bkv="$4"; bflags=" ${*:5} "  # fields 5+ = flag set
    # ngram-table packs go under ${MODEL_DIR}/ngram: that dir wants its own 8K
    # dataset (recordsize=8K compression=off primarycache=metadata — same
    # recipe as the infernix ngram volume; commands in the env template's
    # Storage placement section).
    # On the 128K/lz4 dataset underneath, every 4 KiB table read drags a
    # full 128 KiB block off disk and lz4-decompresses it (~32x read
    # amplification at decode-critical latency). Everything else —
    # sequential pack materialization, expert file-tier reads, the
    # conversation cache — is happy on 128K/lz4 and stays in ${MODEL_DIR}.
    bdir="${MODEL_DIR}"; bsub=""
    case "${bflags}" in *" ngram "*)
      bdir="${MODEL_DIR}/ngram"; bsub="ngram/"
      mountpoint -q "${bdir}" || echo "WARN: ${bdir} is not a mountpoint — ${bid}'s n-gram table will pay ~32x read amplification on the 128K/lz4 dataset. Create it with: sudo zfs create -o recordsize=8K -o compression=off -o primarycache=metadata <pool>/basalt-ngram && sudo zfs set mountpoint=${bdir} <pool>/basalt-ngram && sudo chown $USER ${bdir}" >&2
    ;; esac
    case "${bflags}" in
      *" local "*)
        # locally converted pack: setup.sh only wires the config, never downloads
        [ -f "${bdir}/${bpack}" ] || {
          echo "${bid}: pack ${bpack} not found in ${bdir} — convert it first (commands in the basalt_pack() comment above)" >&2
          exit 1
        }
        echo "Using the locally converted pack ${bdir}/${bpack} (no download)."
        ;;
      *)
        echo "About to download the Basalt pack ${bpack} from ${brepo}:"
        echo "hf download ${brepo} ${bpack} --local-dir ${bdir}"
        HF_XET_HIGH_PERFORMANCE=1 hf download \
          "${brepo}" \
          "${bpack}" \
          --local-dir "${bdir}"
        ;;
    esac
    tail=""
    case "${bflags}" in *" ssd "*) tail=", \"stall-seconds\": 120" ;; esac
    # Per-model tuned extras beyond the table fields (keys models.md allows
    # per entry): the 8-lane pool on the five packs that run it — mistral5
    # carries none — the long-context profiles with their YaRN keys (qwen4
    # 1M, flash-next 512K), and mistral5's native 1M ceiling (no YaRN —
    # 1,048,576 is max_position_embeddings) with vision off. Glimmer keeps
    # the engine-default 262144 context: int8 KV + 14.6 GiB of weights fit
    # the 32 GiB card with room; its 1M ceiling would need --kv nvfp4.
    case "${bid}" in
      qwen4-35b-a3b)      bextra=', "max-running": 8, "max-context": 1048576, "rope-scaling": "yarn", "rope-scale": 4' ;;
      qwen3.8-27b)        bextra=', "max-running": 8' ;;
      qwen3.8-flash-next) bextra=', "max-running": 8, "max-context": 524288, "rope-scaling": "yarn", "rope-scale": 2' ;;
      inkling-2-mini)     bextra=', "max-running": 8' ;;
      muse-glimmer-1.5)   bextra=', "max-running": 8' ;;
      mistral5)           bextra=', "vision": "off", "max-context": 1048576' ;;
      *)                  bextra='' ;;
    esac
    ENTRIES+=("{\"model\": \"/models/${bsub}${bpack}\", \"alias\": \"${bal}\", \"kv\": \"${bkv}\"${tail}${bextra}}")
  done
  mkdir -p "${BASALT_DATA_DIR}"
  # Engine-level block only carries values EVERY model has (a flag a model
  # lacks is left out for it with a start-line note; a VALUE a model
  # refuses would stop the server — the reason kv stays per entry and
  # max-running lives in the per-model extras above). max-context 262144
  # = the baseline profile, entries override it upward; ram-reserve-mib
  # 8192 keeps the desktop-host reserve (the infernix lesson — do not
  # cut); vision dynamic = image/video on the packs that ship a vision
  # encoder, left out for the others by the router itself.
  {
    printf '{\n  "version": 2,\n'
    # conversation-cache-disk-mib: conversations of >= 8192 tokens are written to
    # disk when a model swap or restart evicts them, and a returning prompt reads
    # them back instead of re-prefilling. Without it the router's one-model-in-VRAM
    # design punishes multi-model use. Budget lands under BASALT_DATA_DIR (the
    # /data bind mount) on NVMe; the 4 GiB-free floor and LRU cap are the engine's.
    printf '  "engine": { "max-context": 262144, "ram-reserve-mib": 8192, "vision": "dynamic", "conversation-cache-disk-mib": 20480 },\n'
    # server.model-cache-mib: parks a swapped-out model's state in RAM (up
    # to this many MiB over all parked models, LRU out first) so switching
    # back is a RAM copy, not an SSD load; covers the small packs —
    # mistral5's ~48 GiB expert state never fits and a swap reloads it.
    printf '  "server": { "model-cache-mib": 20480 },\n'
    printf '  "models": [\n'
    bfirst=1
    for entry in "${ENTRIES[@]}"; do
      [ "${bfirst}" -eq 1 ] && bfirst=0 || printf ',\n'
      printf '    %s' "${entry}"
    done
    printf '\n  ]\n}\n'
  } > "${BASALT_DATA_DIR}/basalt_config.json"
  echo "Wrote ${BASALT_DATA_DIR}/basalt_config.json (models: ${BASALT_MODELS})"
  echo "Router note: one model in VRAM at a time — the request's model field loads it on demand; a swap evicts the previous model, but conversations >= 8K tokens survive via the disk conversation cache (20 GiB budget under ${BASALT_DATA_DIR})."
fi

# Deactivate the virtual environment
deactivate

echo ""
echo "Download completed!"
echo "You can now start the model using 'docker compose up -d --build' (engine per COMPOSE_PROFILES in .env; switch with ./switch.sh)."
