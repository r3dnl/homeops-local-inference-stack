# Watchplan — new backends & models for the stack

Researched 2026-12-17 (branch `master`, commit `ed8096c`). Host: RTX 5090 32 GB VRAM,
96 GB RAM (~89 GiB usable), NVMe pool at `/mnt/zdata`. Existing engines: `ninfer`
(default), `infernix`, `basalt`, `polystrata` (host mode). One OpenAI-compatible
endpoint on :8020.

Status per candidate: **MERGE-NOW** candidate, **DEFER**, **ALREADY-IN**, or **WATCH**
(revisit trigger named). No code changes yet — this file is the record.

---

## 1. Magnitude — merge candidate (top pick)

- Links: <https://magnitude.dev/> · <https://github.com/magnitudedev/magnitude> ·
  docs <https://docs.magnitude.dev/installation/docker> · benchmarks
  <https://magnitude.dev/benchmarks> · models <https://magnitude.dev/models>
- What: Apache-2.0 inference engine. Tiers MoE experts across VRAM → RAM → SSD with
  predictive prefetch, per-chip auto-tuned kernels, paired speculative-decoding
  drafters. Desktop app, headless CLI, **and an official Docker image**
  (`magnitudedev/magnitude`, x64 + ARM64, CUDA needs Ampere+ — 5090 ✓).
- Server: OpenAI **+ Anthropic** compatible API on :10100 (`/inference/v1`,
  `/inference/anthropic`), browser app, network-key auth (`MAGNITUDE_NETWORK_KEY`,
  16–512 chars), `/data` volume for models/settings/logs, `docker exec` CLI
  (`magnitude models pull/recommend/show`, `magnitude hardware`, `magnitude status`).
  Compose + Kubernetes examples published upstream.
- 5090 (32 GB + 64 GB RAM, PCIe 5.0) benchmark numbers, v0.3.20 — we have 96 GB RAM,
  so expect ≥ these (more experts resident in RAM):

  | Model | Quant | On disk | Prefill | Decode |
  |---|---|---:|---:|---:|
  | Qwen4-35B-A3B | NVFP4 | 44 GB | 14,696 tok/s | **710 tok/s** |
  | Inkling 2 Mini | NVFP4 | 19 GB | 12,815 tok/s | 452 tok/s |
  | Qwen3.8-Flash-Next | Q2_0 | 66 GB | 3,605 tok/s | 179 tok/s |
  | Qwen3.8-27B | — | from 12.2 GB | — | — |
  | GLM-5.3-Flash | UD-IQ2_XXS | 102 GB | 392 tok/s | 10 tok/s (SSD-bound) |
  | DeepSeek V4.1 Flash | IQ2_XXS | 249 GB | 578 tok/s | 31 tok/s (SSD-bound) |

- Family support: Qwen 3.5–4, Gemma 4, LFM 2.5/3, Nemotron 3/3.5, Muse Glimmer,
  Inkling 2, DeepSeek V4.1, GLM-5.3 Flash. **No Hy4 family** — basalt stays the
  Hy4 engine. Any GGUF in a supported family works (fine-tunes, other quants);
  can mount existing GGUF folders read-only (Ollama / HF cache / llama.cpp / LM
  Studio / custom).
- Angle for us: "Built for concurrent agents", one-click Pi connection; A/B target
  for the benchmark service (port 8040) against basalt/infernix on the models we
  already serve (Qwen4-35B-A3B, Inkling-2-Mini, Flash-Next).
- Integration notes when merging:
  - New compose profile `magnitude`: image-based service (no build), publish
    `8020:10100` (or keep 10100 and adapt clients — decide at merge), volume on
    `/mnt/zdata` (NVMe pool), `MAGNITUDE_NETWORK_KEY` in `.env` (reuse
    `NINFER_API_KEY` pattern).
  - **API path wrinkle**: base is `/inference/v1`, not `/v1` — switch.sh smoke
    test (`/v1/models`) and client base URLs need checking/adjusting.
  - First-run kernel auto-tune per model adds setup time; model pulls are big
    (44–66 GB for the interesting ones) — wire into setup.sh's disk-space checks.
  - Memory-limit aware: with `-m`/limits it fits models to the container memory;
    keep 2 GB+ reserve.

## 2. Project Maya — defer (evaluate after Magnitude, or skip)

- Link: <https://github.com/mw00/project-maya>
- What: engine + own GGUF quant collection (HF `peasantsmith/*-Maya-GGUF`) for the
  big MoEs: GLM-5.3 (744B), GLM-5.3-Flash (321B, 18B active, 1M ctx),
  DeepSeek-V4.1-Flash-1214/-1017 (748B), MiniMax-M3.1-Flash (428B), Hy4-Flash
  (220B), Ling-3.2-air (128B), Inkling 2 Small (594B), Qwen4-35B-A3B, Inkling 2
  Mini. From 8 GB VRAM; NVIDIA/AMD/Intel Arc; up to 16 GPUs; dashboard on :8080;
  OpenAI- **and** Anthropic-compatible API; concurrent requests; vision.
- Install: `git clone` + `./setup.sh` — compiles once (20–40 min), host process,
  **no Docker image**. Would be a second host-mode switch target next to
  polystrata (tear down compose stack, raise/reset ZFS ARC considerations apply).
- Fits on our ~128 GB combined pool: GLM-5.3-Flash **Maya-S 96.5 GB** ("PCs with a
  smaller memory pool"), Maya-XS 73.4 GB (for 64 GB RAM + 24 GB card), Maya-M
  116 GB. Too big: GLM-5.3 Maya-XS 170 GB (wants a 192 GB pool).
- Why defer: heavy overlap — polystrata already hand-serves GLM-5.3-Flash +
  DeepSeek V4 GGUF; basalt covers Hy4/Qwen4/Inkling. Unique value = the **1214
  revision**, MiniMax-M3.1-Flash, Ling-3.2-air — and basalt #2668 (below) is
  pursuing 1214 packs anyway. Magnitude may run GLM-5.3-Flash GGUFs natively
  (family supported), shrinking Maya further.
- Revisit if: we want MiniMax/Ling/1214 and neither basalt #2668 nor Magnitude
  delivers, and a host-mode engine is acceptable.

## 3. Hy4-flash (Tencent) — ALREADY IN the stack

- Links: <https://huggingface.co/tencent/Hy4-flash> ·
  <https://github.com/jesdga95/basalt/blob/main/docs/models/hy4-flash.md>
- Model: 220B total (incl. 64B Engram), **12B active**, text+image input, 1M
  context. 42-layer MoE: hybrid attention (sparse IndexPool : SWA = 1:3),
  LatentMoE (16 of 512 routed experts + 1 shared), Engram n-gram embedding
  table, built-in 5-layer **DFly2 drafter** (0.85B) for spec decoding.
  Tencent Hy License.
- Stack status: `setup.sh:75` already offers basalt id `hy4-flash` — community
  25L-Q4_K/16L-Q3_K hybrid pack, 139.7 GiB on disk, **71 GiB RAM loaded** (+~7.2
  GiB GPU), fp8 KV, SSD expert tier, n-gram volume (added in `90663f7`,
  2026-12-09). The official `Hy4-flash-NVFP4.basalt` pack (147.8 GiB, 77.8 GiB
  RAM loaded) wants **128 GB system RAM** — does not fit this host; community
  hybrid is the right pick. Basalt also publishes 25L-Q6_K/NVFP4 (100 GiB RAM,
  needs 192 GB) and 25L-Q5_K (91 GiB RAM, needs 128–192 GB) variants — both too
  rich for 96 GB.
- Action: none. Magnitude does not support the Hy4 family, so basalt remains the
  only route.

## 4. Basalt #2668 — WATCH (DeepSeek-V4.1-Flash-1214 packs)

- Link: <https://github.com/jesdga95/basalt/issues/2668> — "DeepSeek-V4.1-Flash-1214:
  converter/engine support and packs" (OPEN, enhancement, new-model).
- State of play: 1214 and 1017 checkpoints are geometry-identical (96,085 tensors;
  routers cosine ~0.997, same expert matches) → expert subsets pruned on 1017
  should carry over. `tools/convert/convert.py --gguf … --mmproj … --dspark …`
  works. Community results:
  - Pruned 192/384-expert IQ2_XXS pack (**192.1 GB**, vision on) ran on
    **RTX 5090 32 GB + 96 GB RAM** — our hardware class — at **~81–90 tok/s
    decode** with the requantized DSpark drafter, kv fp8, ctx 150k (≈ the 1017
    Coder pack's speed; ~50 tok/s without drafter).
  - Full UD-Q2_K_XL pack = 344.4 GB — too big for this host; quality gate
    (PPL/KLD vs BF16 reference) still in progress.
  - Known converter gaps: BF16-only drafters get refused; `--dspark … --into`
    cannot replace an existing drafter section (forces a full pack rebuild).
- Action: none yet — no published/validated 1214 pack id.
- **Revisit trigger**: when a 1214 pack is published (or the quality gate lands),
  add a `BASALT_MODELS` id in setup.sh's table + .env.example sizes, and update
  the now-outdated note "Not offered here: DeepSeek V4.1 Flash (~260 GB) …
  exceeds this host" — the pruned 1214 pack fits.

## 5. Basalt #1107 — WATCH (looped adapter for Qwen3.8-Flash-Next)

- Link: <https://github.com/jesdga95/basalt/issues/1107> — "Looped adapter qwen
  3.8" (OPEN, enhancement). Draft implementation: PR #1161
  (`--loop-adapter PATH`, `--loop-passes N` for `qwen4_exp`).
- What: community-trained overlay (`alesha-pro/Looped-Qwen3.8-Flash-Next`, 268 MB
  FP32, 70.2M params, recurrent core L16..31, passes switchable 1/2/3) on the
  frozen Flash-Next base. 64k eval (731 problems): +0.96 pp total, **−34.2%
  tokens**, 64k caps 37→16; LiveCodeBench v6 77.71 → **85.71**; GPQA-D parity at
  −37.3% tokens. Non-thinking Direct drops to 79.88% — hence the runtime T
  switch.
- 5090 @ 600 W measured (IQ3_XXS pack, kv int8): stock 181.1 tok/s weighted;
  2 passes 144.5 tok/s (−20%); 1 pass with adapter loaded = stock speed. Kernels
  match FP64 reference to ~1e-7. Still draft: quality suite, batched prompt path,
  fused GDN path pending.
- Relevance: we serve Qwen3.8-Flash-Next via `infernix` (~130 GB) and basalt
  (`qwen3.8-flash-next`, 122.6 GiB NVFP4-DQ6_K). Same ecosystem as §6: basalt's
  draft PR #1161 covers version-3 checkpoints including sliderforthewin's
  `ckpt_final`.
- **Revisit trigger**: when #1161 merges into a basalt release — then decide
  whether the token savings beat the −20% decode for our agentic workload
  (bench-service A/B before adopting), and weigh the §6 retest caveat.

## 6. Tiltasta "Qwen 4 Is Looped" — WATCH (recurrent-depth adapters; headline retracted in re-test)

- Link: <https://blog.tiltastech.com/projects/looped-qwen4-35b-recurrent-depth/>
  (Jason Titus / tiltastech, updated Dec 7, 2026 after controlled re-tests).
- What: "Open-Channel" recurrent-depth loop wrapped around the middle 16 layers
  (`L12..27`) of **Qwen4-35B-A3B** — the model we already serve via basalt
  (`qwen4-35b-a3b`, 32.0 GiB pack). Adapter totals **22.8 MB**, zero active LoRA
  weights (base untouched). Releases (MIT): HF
  `sliderforthewin/Looped-Qwen4-35B-A3B` (+ sushi/Hibana sidecars), GitHub
  `jasontitus/loopedqwen` (trainer, vLLM plugin, scorecard), `loopedqwen-next`
  (sushi `qwen4_moe` exporter).
- Original claims: LCB v6 +18.3 pp (48.3→66.7), AIME 2024 +6.7 pp (86.7→93.3),
  8-suite macro +5.7 pp (75.4→81.1), 7 wins / 1 tie / 0 regressions over 681
  problems.
- **Dec 7 re-test caveat**: independent replications (@bojieli, @chenjiel,
  @LiRunGuo) showed the LCB jump came from single-run luck plus context-limit
  cutoff — on the full 454-problem LCB set: **71.7% looped vs 70.9% stock
  (+0.8 pp)**. Do not adopt on the headline numbers.
- Runtime fit: zero-fork vLLM plugin (H100 80 GB: 1,121 tok/s at T=3, 1,676 at
  T=2, with FP8 QSA indexer caches, Engram UVA CPU-offload for the 10.2B PLE
  table, FULL_DECODE_ONLY CUDAGraphs), sushi/Hibana sidecars, mlx-serve (Apple
  Silicon). **No basalt/infernix/ninfer path today** — vLLM would be a new
  engine outside this stack's shape, and the H100 numbers don't map to our
  32 GB card (offload would eat the gains).
- Sister posts, same series (claims, pre-re-test): Looped **Qwen3.8-27B** (LCB
  60.0→80.0; vLLM + mlx-serve — our default ninfer model family), Looped
  **Qwen3.8-Flash-Next** (LCB 57.5→80.0, AIME +23.3; vLLM, sushi, MLX, Strata —
  the §5 ecosystem), Looped DeepSeek 552B frontier MoE.
- **Revisit triggers**: (a) basalt #1161 ships `--loop-adapter` → A/B looped
  Flash-Next on the bench service; (b) controlled re-tests show a durable gain
  on suites we care about (agentic/coding) for the Qwen4-35B loop; (c) only if
  we ever add vLLM as an engine — unlikely given the stack shape.

## 7. Basalt #2849 — WATCH, low priority (adaptive expert RAM budget)

- Link: <https://github.com/jesdga95/basalt/issues/2849> — "[Feature Request]
  Adaptive Expert RAM Budget with a User-Defined Maximum — 47% Higher Decode
  Speed Observed at 520K Context" (OPEN, enhancement, performance). Related:
  PR #2544 (reclamation/refill of pinned RAM regions, still open), #2856 (docs
  fix: adapt-decay/adapt-swaps do apply to Qwen4 in 0.8.0).
- Findings: 0.8.0 has `--resident-budget-gib`; Windows Auto caps pinned RAM at
  45% of total. On a 12 GB card with Qwen4-35B-A3B, an explicit 16 GiB budget
  lifted RAM-copied lendable slots 59.8% → 84.8% and median decode 74.6 → 109.7
  tok/s at ~520K context (+47%). **On a full card the budget doesn't matter** —
  the whole model fits, RAM copy target 0.
- Relevance to us: our 5090 32 GB nearly fits the 32.0 GiB qwen4-35b-a3b pack;
  the feature only binds at very long contexts where elastic KV squeezes experts
  into RAM/SSD.
- **Revisit trigger**: none until we actually run Qwen4-35B-A3B at >256K context
  and see SSD-tier misses in `/v1/status` `expert_lookups`.

---

## Suggested order when we act

1. Merge **Magnitude** as a 5th switch target (compose profile + switch.sh +
   setup.sh disk checks + .env.example + README table row), resolve the
   `/inference/v1` path question, then benchmark Qwen4-35B-A3B / Inkling-2-Mini /
   Flash-Next against basalt+infernix on the 8040 bench service.
2. Keep **Hy4-flash** on basalt (already wired).
3. Re-check **#2668** (1214 packs), **#1107** and the §6 Tiltasta looped-adapter
   series at the next basalt release; add ids/flags only when published **and**
   the gains survive controlled re-tests (§6: LCB +18.3 pp → +0.8 pp).
4. **Maya** only if Magnitude's families or basalt's 1214 path leave a gap
   (MiniMax, Ling, or GLM-5.3-Flash headroom).
