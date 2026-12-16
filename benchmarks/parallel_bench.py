#!/usr/bin/env python3
"""Concurrent-requests throughput benchmark for the Qwen3.8-27B (NVFP4) inference stack.

Measures how the stack scales with parallel load through the OpenAI-compatible
/v1/chat/completions endpoint:

    context size (default 8K, 32K, 64K, 128K) x concurrency level (1-16)
        -> aggregate output throughput, request rate, TTFT/E2E latencies,
           per-request decode speed

At each (context, level) combination, several batches are fired. Within a
batch, ALL requests start at the same instant (a threading barrier) and get
unique padding text — the server is started with --enable-prefix-caching (see
docker-compose.yml), so a repeated prefix would turn the timed prefill into a
cache hit. One warm-up batch per combination runs first and absorbs the
first-call effects.

Each combination is pool-capped: a level is skipped for a context when
level x (context + max_tokens) exceeds the ~265K-token KV pool at the
default --gpu-memory-utilization 0.95 (see README), so e.g. c=16 only runs
at 8K, c=8 up to 32K, c=4 up to 64K, c=2 up to 128K — no preemptions.

Usage (Python >= 3.9, same dependency set as context_bench.py — both live
in .venv_download/ in this repo):

    .venv_download/bin/python benchmarks/parallel_bench.py [options]

Environment (every BENCH_* key is read from the process environment first,
then from benchmarks/.env — process env wins; see benchmarks/.env.example):
  BENCH_BASE_URL    endpoint, default http://localhost:8020
  BENCH_API_KEY     bearer key for the engine endpoint
  BENCH_BASIC_AUTH  "user:pass" — use instead of the API key (caddy
                    gateway on 8030: METRICS_USER / METRICS_PASSWORD)
  BENCH_MODEL       served model name(s), comma list. Default (unset): the
                    models are discovered from GET /v1/models at
                    BENCH_BASE_URL and the whole suite runs against every
                    model online. Only when the endpoint cannot be reached
                    does it fall back to qwen3.8-27b.
  BENCH_LEVELS      comma list of concurrency levels, default 1,2,4,8,16
  BENCH_CONTEXTS    comma list of prompt context sizes in tokens, default
                   8192,32768,65536,131072 — one (context, level) sweep per
                   size, pool-capped as described above
  BENCH_MAX_TOKENS  completion budget per request (default 256)
  BENCH_RUNS        timed batches per context x level combo (default 3)
  BENCH_WARMUP      warm-up batches per context x level combo (default 1)
  BENCH_CACHE_PROBE 1 = after each model x context's batches, send one cold
                    (fresh seed) + one hot (same seed) request alone at
                    concurrency 1; the report records the prefix-cache TTFT
                    gain per context (default 0)
  BENCH_TAGS        comma list of freeform run tags, recorded verbatim in the
                    report's "tags" field (default: none)
  BENCH_TOKENIZER   model tokenizer.json (default: auto-detected under ./models/)
  BENCH_TIMEOUT_S   per-request timeout (default 600)

CLI flags:
  --model NAME[,NAME]  explicit model(s); same as BENCH_MODEL
  --quick   levels 1 and 8, 512-token context, 1 warm-up + 1 timed batch
            each (fast sanity check on an idle stack)

Per batch the suite records wall time, request rate, aggregate output and
total token throughput, TTFT/E2E percentiles, mean per-request decode speed,
and effective in-flight concurrency (Little's law: sum of the per-request
durations divided by batch wall time). Results are written to
benchmarks/results/<timestamp>_parallel.json (plus latest_parallel.json, so
context_bench.py's latest.json is left alone) and a paste-ready markdown
table is printed at the end.
"""

import argparse
import importlib.util
import json
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from context_bench import (
    APP_ROOT,
    MAX_MODEL_LEN,
    REPO_ROOT,
    detect_tokenizer,
    discover_models,
    fetch_models,
    gpu_snapshot,
    http_stream_request,
    load_env_file,
    make_padder,
)

DEFAULT_LEVELS = [1, 2, 4, 8, 16]
DEFAULT_CONTEXTS = [8192, 32768, 65536, 131072]
# Long controlled completion (READY x 250 ~ 250 tokens): with the default
# 256-token budget the model runs to the full budget, so the decode phase is
# long enough to measure sustained aggregate decode rather than a short tail
# after the prefill. Both suites share this instruction so the reported
# decode rates are comparable.
DEFAULT_INSTRUCTION = (
    "\n\nYou have now read a long passage of padding text. "
    "Do not summarize it. Reply with the word READY repeated exactly 250 times, "
    "separated by single spaces, and output nothing else."
)
DEFAULT_MAX_TOKENS = 256
# Fallback KV pool for engines that don't report their own: ~265K tokens at
# --gpu-memory-utilization 0.95 (see README). basalt reports its elastic
# ceiling at /v1/status (context.elastic_kv_ceiling) and main() picks it up;
# BENCH_KV_POOL_TOKENS overrides everything.
KV_POOL_TOKENS_APPROX = int(os.environ.get("BENCH_KV_POOL_TOKENS", 0)) or 265000


def engine_kv_ceiling(base_url: str, headers: dict, timeout_s: float) -> int | None:
    """Total-token elastic KV ceiling when the engine reports one
    (basalt: GET /v1/status -> context.elastic_kv_ceiling). None otherwise.
    """
    import urllib.error
    import urllib.request
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/status",
                                 headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=min(timeout_s, 15.0)) as resp:
            data = json.loads(resp.read().decode(errors="replace"))
    except Exception:
        return None
    n = (data.get("context") or {}).get("elastic_kv_ceiling")
    return int(n) if n else None
# Seed offset for the 400 retry pass, so a retry never reuses the exact
# prefix its failed attempt may have parked in the prefix cache.
RETRY_SEED_OFFSET = 5000


def percentile(vals: list, p: float) -> float:
    """Linear-interpolated percentile (p in (0, 1)) of a list (0.0 if empty)."""
    if not vals:
        return 0.0
    vals = sorted(vals)
    if len(vals) == 1:
        return vals[0]
    k = (len(vals) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
    if lo == hi:
        return vals[lo]
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def time_one(base_url, headers, model, padder, context, max_tokens, seed,
             timeout_s, thinking_off) -> dict:
    """Run one streaming chat completion, return per-request metrics.

    Same measurement scheme as context_bench.run_once (TTFT/E2E from SSE
    content-chunk timestamps, token counts from the final usage event).
    Both suites share the same long DEFAULT_INSTRUCTION, so the decode
    phase stays long enough to measure sustained aggregate decode at high
    concurrency.
    """
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": f"[bench seed {seed}] {padder(context, seed)}"
                + DEFAULT_INSTRUCTION,
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if thinking_off:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    content_ts = []
    last_data = None
    usage = {}
    for data, now in http_stream_request(base_url, headers, payload, timeout_s):
        parsed = json.loads(data)
        last_data = parsed
        if "usage" in parsed and parsed["usage"]:
            usage = parsed["usage"]
        choice = (parsed.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        piece = delta.get("content") or delta.get("reasoning_content")
        if piece:
            content_ts.append(now)  # first element == TTFT (relative to t0)

    if last_data is None:
        raise RuntimeError("no SSE data received")
    if usage:
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
    else:
        prompt_tokens = -1  # mark for a note in the report
        completion_tokens = len(content_ts)

    ttft = content_ts[0] if content_ts else 0.0
    e2e = content_ts[-1] if content_ts else ttft
    n_tok = max(completion_tokens, len(content_ts), 1)
    decode_tps = 0.0
    if e2e - ttft > 1e-6 and n_tok > 1:
        decode_tps = (n_tok - 1) / (e2e - ttft)
    prefill_tps = (prompt_tokens / ttft) if ttft > 1e-6 and prompt_tokens > 0 else 0.0
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": ttft,
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "e2e_s": e2e,
        "e2e_tps": ((max(prompt_tokens, 0) + n_tok) / e2e) if e2e > 1e-6 else 0.0,
    }


def fire_batch(base_url, headers, model, padder, context, max_tokens, seed_base,
               timeout_s, thinking_off, concurrency) -> tuple:
    """Fire `concurrency` requests at once. Returns (results, wall_s,
    thinking_off_used).

    All requests release a barrier first so they truly start together; wall
    time runs from dispatch to the last completion. Per-request errors are
    recorded in the result dict (not raised) so one bad request cannot sink
    the batch:

      * HTTP 404 (unknown model) is a guaranteed failure of the whole run —
        the caller must stop the suite (same as context_bench's warm-up).
      * HTTP 400 while the thinking-off flag is on means the server rejected
        chat_template_kwargs — the failed requests are fired once more
        without the flag (context_bench's fallback), with fresh seeds so the
        retry cannot hit the prefix its failed attempt parked in the cache.
    """
    state = {"thinking": thinking_off}

    def do_request(i: int, seed_shift: int) -> dict:
        seed = seed_base + seed_shift + i
        started = time.perf_counter()
        try:
            m = time_one(base_url, headers, model, padder, context, max_tokens,
                         seed, timeout_s, state["thinking"])
            m["seed"] = seed
            m["error"] = ""
        except Exception as exc:  # noqa: BLE001 - per-request, recorded not raised
            m = {"error": str(exc) or exc.__class__.__name__, "seed": seed,
                 "prompt_tokens": -1, "completion_tokens": 0, "ttft_s": 0.0,
                 "prefill_tps": 0.0, "decode_tps": 0.0,
                 "e2e_s": 0.0, "e2e_tps": 0.0}
        m["start_abs"] = started
        m["end_abs"] = time.perf_counter()
        return m

    def run(indices, use_barrier: bool, seed_shift: int) -> list:
        n = len(indices)
        if use_barrier:
            barrier = threading.Barrier(n)

            def worker(i: int) -> dict:
                barrier.wait()
                return do_request(i, seed_shift)
        else:
            def worker(i: int) -> dict:  # noqa: E306
                return do_request(i, seed_shift)
        with ThreadPoolExecutor(max_workers=max(n, 1)) as pool:
            return list(pool.map(worker, indices))

    t0 = time.perf_counter()
    results = run(range(concurrency), use_barrier=True, seed_shift=0)

    had_404 = any("HTTP 404" in r["error"] for r in results if r["error"])
    had_400 = thinking_off and any("HTTP 400" in r["error"]
                                   for r in results if r["error"])
    if had_404:
        detail = next(r["error"] for r in results if "HTTP 404" in r["error"])
        raise RuntimeError(f"HTTP 404: {detail}")
    if had_400:
        state["thinking"] = False
        thinking_off = False
        time.sleep(1)  # let the engine settle before the retry pass
        failed_idx = [i for i, r in enumerate(results) if r["error"]]
        retries = run(failed_idx, use_barrier=False, seed_shift=RETRY_SEED_OFFSET)
        for idx, retry in zip(failed_idx, retries):
            results[idx] = retry

    def batch_wall() -> float:
        # if every request failed the retry pass still ran, so at least the
        # original end times anchor the measurement window
        ok = [r for r in results if not r["error"]]
        ref = ok or results
        return max(r["end_abs"] for r in ref) - t0

    return results, batch_wall(), thinking_off


def summarize(results: list, wall: float) -> dict:
    """Aggregate one batch: throughput + latency cells for the report."""
    ok = [r for r in results if not r["error"]]
    out = {
        "wall_s": wall,
        "requests": len(results),
        "failed": len(results) - len(ok),
    }
    if not ok:
        return out
    comp = sum(r["completion_tokens"] for r in ok)
    prom = sum(max(r["prompt_tokens"], 0) for r in ok)  # -1 = unavailable
    out["output_tps"] = comp / wall
    out["total_tps"] = (prom + comp) / wall
    out["req_s"] = len(ok) / wall
    out["ttft_p50_s"] = percentile([r["ttft_s"] for r in ok], 0.50)
    out["ttft_p95_s"] = percentile([r["ttft_s"] for r in ok], 0.95)
    out["e2e_p50_s"] = percentile([r["e2e_s"] for r in ok], 0.50)
    out["e2e_p95_s"] = percentile([r["e2e_s"] for r in ok], 0.95)
    out["decode_tps_mean"] = statistics.mean(r["decode_tps"] for r in ok)
    out["eff_concurrency"] = sum(r["end_abs"] - r["start_abs"] for r in ok) / wall
    return out


def sweep_model(model_rec: dict, base_url: str, headers: dict, cfg,
                levels: list, default_contexts: list, max_tokens: int,
                warmup: int, runs: int, timeout_s: float, seed_base: int,
                safety: int, cache_probe: bool = False) -> tuple:
    """Run the whole context x level sweep against one model.

    Returns (per-context plan+combos, raw request records, thinking-flag,
    cache-probe records).
    Contexts are clamped to this model's own max_model_len (from
    /v1/models when discovered, else the MAX_MODEL_LEN constant) and the
    padder is re-detected per model, like context_bench.sweep_model.
    """
    model = model_rec["id"]
    max_len = model_rec.get("max_model_len") or MAX_MODEL_LEN
    ceiling = max_len - max_tokens - safety
    contexts = sorted({min(c, ceiling) for c in default_contexts})
    contexts = [c for c in contexts if c >= 64]

    tokenizer_path = cfg("BENCH_TOKENIZER") or detect_tokenizer(model)
    padder = make_padder(tokenizer_path)
    context_note = ("tokenizers not installed; padding sized by char heuristic"
                    if tokenizer_path is None else
                    "token-accurate padding via model tokenizer")

    # pool-capped plan: a level only runs at a context when the whole batch
    # (level x (context + max_tokens) tokens of KV) fits the pool
    plan = {c: [l for l in levels if l * (c + max_tokens) <= KV_POOL_TOKENS_APPROX]
            for c in contexts}

    def fmt_ctx(c: int) -> str:
        return f"{c // 1024}K" if c >= 1024 and c % 1024 == 0 else str(c)

    print(f"\n--- model {model} ---")
    print(f"padding  : {context_note}")
    for ctx in contexts:
        skipped = [l for l in levels if l not in plan[ctx]]
        print(f"ctx {fmt_ctx(ctx):>6} : levels {plan[ctx]}"
              + (f"  (skip {skipped}: beyond the "
                 f"~{KV_POOL_TOKENS_APPROX // 1000}K KV pool)" if skipped else ""))

    def failed_summary(s: dict) -> bool:
        return s["failed"] == s["requests"] and s["requests"] > 0

    thinking_off = True  # once a 400 retry happens, the flag stays off
    combos: dict[int, dict[int, list]] = {
        ctx: {lvl: [] for lvl in plan[ctx]} for ctx in contexts
    }
    all_requests = []
    probes: list = []
    stop_all = False
    try:
        for ci, ctx in enumerate(contexts):
            for li, lvl in enumerate(plan[ctx]):
                if stop_all:
                    break
                tag = f"[{fmt_ctx(ctx)} c={lvl:>2}]"
                for b in range(warmup + runs):
                    batch_seed = seed_base + ci * 10_000_000 + li * 100_000 + b * 1000
                    role = "warmup" if b < warmup else "timed"
                    print(f"{tag} {role} batch {b + 1}/{warmup + runs} ...", flush=True)
                    try:
                        results, wall, thinking_off = fire_batch(
                            base_url, headers, model, padder, ctx, max_tokens,
                            batch_seed, timeout_s, thinking_off, lvl)
                    except RuntimeError as exc:
                        # fire_batch only raises on HTTP 404 (unknown model)
                        print(f"{tag} HTTP 404 from {base_url} — model gone or "
                              f"name wrong, skipping model. Detail: {exc}",
                              flush=True)
                        return plan, contexts, combos, all_requests, thinking_off
                    for r in results:
                        r["model"] = model
                        r["level"] = lvl
                        r["context"] = ctx
                        r["batch"] = b
                        r["role"] = role
                    all_requests.extend(results)
                    n_fail = sum(1 for r in results if r["error"])
                    if role == "timed":
                        s = summarize(results, wall)
                        combos[ctx][lvl].append(s)
                        print(f"{tag} wall={wall:.2f}s out={s.get('output_tps', 0):8.1f} "
                              f"tok/s total={s.get('total_tps', 0):8.1f} tok/s "
                              f"TTFT p50={s.get('ttft_p50_s', 0):.2f}s "
                              f"E2E p95={s.get('e2e_p95_s', 0):.2f}s"
                              + (f"  [{n_fail} failed]" if n_fail else ""), flush=True)
                        # stop early when the endpoint rejects every request in a
                        # timed batch (same as context_bench's all-runs-failed break)
                        if n_fail == len(results):
                            print(f"{tag} all {lvl} requests failed — "
                                  f"{results[0]['error']} "
                                  f"(stopping this model)", flush=True)
                            stop_all = True
                            break
                    elif n_fail:
                        print(f"{tag} warm-up: {n_fail}/{len(results)} request(s) "
                              f"failed (continuing)", flush=True)
                if cache_probe and not stop_all:
                    # prefix-cache probe: one cold request (fresh seed) then
                    # the same prompt again (hot), alone at concurrency 1 —
                    # the TTFT ratio is what --enable-prefix-caching buys at
                    # this context size. The 5M seed offset stays clear of
                    # the batch seeds (ci*10M + li*100K + b*1000).
                    probe_seed = seed_base + ci * 10_000_000 + 5_000_000
                    try:
                        cold = time_one(base_url, headers, model, padder, ctx,
                                        max_tokens, probe_seed, timeout_s,
                                        thinking_off)
                        hit = time_one(base_url, headers, model, padder, ctx,
                                       max_tokens, probe_seed, timeout_s,
                                       thinking_off)
                        speedup = (round(cold["ttft_s"] / hit["ttft_s"], 2)
                                   if hit["ttft_s"] > 1e-6 else None)
                        probes.append({"context": ctx,
                                       "cold_ttft_s": round(cold["ttft_s"], 3),
                                       "hit_ttft_s": round(hit["ttft_s"], 3),
                                       "speedup": speedup})
                        print(f"[{fmt_ctx(ctx)} probe] cold TTFT={cold['ttft_s']:.2f}s "
                              f"hit TTFT={hit['ttft_s']:.2f}s "
                              f"speedup={speedup}", flush=True)
                    except Exception as exc:  # noqa: BLE001 - a failed probe never sinks a run
                        probes.append({"context": ctx, "error": str(exc)})
                        print(f"[{fmt_ctx(ctx)} probe] failed: {exc}", flush=True)
                if stop_all:
                    break
    except KeyboardInterrupt:
        print("\ninterrupted — writing partial results", flush=True)
    return plan, contexts, combos, all_requests, thinking_off, probes


def rerun_report(path: str, cfg) -> int:
    """Re-fire the failed requests of a stored parallel report and merge the
    results back in. Writes a NEW report file tagged 'rerun HH:MM' (the
    original stays untouched) so the GUI index shows the fix as its own run.
    """
    src = (REPO_ROOT / path) if not os.path.isabs(path) else Path(path)
    try:
        report = json.loads(src.read_text())
    except Exception as exc:
        sys.exit(f"cannot read report {src}: {exc}")
    reqs = report.get("requests") or []
    failed = [r for r in reqs if r.get("error")]
    if not failed:
        sys.exit(f"{src.name}: no failed requests to rerun")

    base_url = cfg("BENCH_BASE_URL", "http://localhost:8020")
    basic = cfg("BENCH_BASIC_AUTH")
    api_key = cfg("BENCH_API_KEY", "")
    timeout_s = float(cfg("BENCH_TIMEOUT_S", "600"))
    headers = {}
    if basic:
        import base64
        user, _, pw = basic.partition(":")
        headers["Authorization"] = "Basic " + base64.b64encode(
            f"{user}:{pw}".encode()).decode()
    elif api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    # one padder + thinking-flag attempt per model, like the main sweep
    padders: dict = {}
    thinking: dict = {}
    for r in failed:
        model = r["model"]
        if model not in padders:
            padders[model] = make_padder(cfg("BENCH_TOKENIZER") or detect_tokenizer(model))
            thinking[model] = True
        if r.get("error") and "HTTP 400" in str(r["error"]) and thinking[model]:
            thinking[model] = False  # the engine rejected chat_template_kwargs
        print(f"[rerun] {model} ctx={r['context']} c={r['level']} seed={r['seed']}: "
              f"{r['error']}", flush=True)
        started = time.perf_counter()
        try:
            m = time_one(base_url, headers, model, padders[model], r["context"],
                         report.get("max_tokens") or DEFAULT_MAX_TOKENS, r["seed"],
                         timeout_s, thinking[model])
            m["error"] = ""
        except Exception as exc:  # noqa: BLE001 - recorded, never raised
            m = {"error": str(exc) or exc.__class__.__name__}
        for k in ("prompt_tokens", "completion_tokens", "ttft_s", "prefill_tps",
                  "decode_tps", "e2e_s", "e2e_tps"):
            r[k] = m.get(k, 0)
        r["start_abs"] = started
        r["end_abs"] = time.perf_counter()
        r["error"] = m.get("error", "")  # replaced on success, new reason on failure
        r["rerun"] = True

    # recompute the timed-batch summaries of every combo a rerun touched
    warmup = report.get("warmup_per_combo") or 0
    for md in report.get("models_detail") or []:
        for c in md.get("contexts") or []:
            for l in c.get("levels") or []:
                for bi, s in enumerate(l.get("batches") or []):
                    batch_reqs = [r for r in reqs
                                  if r["model"] == md["model"] and r["context"] == c["context"]
                                  and r["level"] == l["concurrency"]
                                  and r.get("role") == "timed" and r.get("batch") == warmup + bi]
                    if not any(r.get("rerun") for r in batch_reqs):
                        continue
                    # old-schema reports carry no start/end_abs; summarize needs
                    # per-request durations for eff_concurrency — e2e_s is the
                    # closest honest stand-in
                    for r in batch_reqs:
                        r.setdefault("start_abs", 0.0)
                        r.setdefault("end_abs", r.get("e2e_s", 0.0))
                    new = summarize(batch_reqs, s.get("wall_s") or 0.0)
                    new["wall_s"] = s.get("wall_s")
                    # reruns fire sequentially, long after the original batch
                    # ran — wall-derived rates (t/s, req/s, eff. concurrency)
                    # would mix rerun tokens with the failed batch's wall
                    # time. Drop them; the per-request latency percentiles
                    # and decode_tps_mean are real rerun measurements.
                    n_rerun = sum(1 for r in batch_reqs if r.get("rerun"))
                    if n_rerun:
                        for k in ("output_tps", "total_tps", "req_s", "eff_concurrency"):
                            new.pop(k, None)
                        new["rerun"] = n_rerun
                    l["batches"][bi] = new

    n_still = sum(1 for r in reqs if r.get("error"))
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    report["tags"] = (report.get("tags") or []) + [f"rerun {time.strftime('%H:%M')}"]
    report["rerun_of"] = src.name
    out_dir = REPO_ROOT / "benchmarks" / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"{stamp}_parallel.json").write_text(json.dumps(report, indent=2) + "\n")
    n_fixed = sum(1 for r in failed if not r.get("error"))
    print(f"\nreran {len(failed)} request(s): {n_fixed} fixed, {n_still} still failing")
    print(f"results: {out_dir / (stamp + '_parallel.json')}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=None,
                    help="comma list of served model names (default: all "
                         "models reported by GET /v1/models)")
    ap.add_argument("--quick", action="store_true",
                    help="levels 1 and 8, 512-token context, 1 warm-up + "
                         "1 timed batch (sanity check)")
    ap.add_argument("--rerun-of", metavar="REPORT.json", default=None,
                    help="re-fire only the failed requests of a stored report "
                         "and write the merged result as a new report tagged "
                         "'rerun HH:MM'")
    args = ap.parse_args()

    env_file = load_env_file(APP_ROOT / ".env")

    def cfg(key: str, default: str | None = None) -> str | None:
        """Process env wins; then benchmarks/.env; then the default."""
        return os.environ.get(key) or env_file.get(key) or default

    if args.rerun_of:
        return rerun_report(args.rerun_of, cfg)

    base_url = cfg("BENCH_BASE_URL", "http://localhost:8020")
    basic = cfg("BENCH_BASIC_AUTH")
    api_key = cfg("BENCH_API_KEY", "")
    timeout_s = float(cfg("BENCH_TIMEOUT_S", "600"))
    contexts_raw = cfg("BENCH_CONTEXTS", ",".join(str(c) for c in DEFAULT_CONTEXTS))
    try:
        contexts = [int(x) for x in contexts_raw.split(",") if x.strip()]
    except ValueError as exc:
        sys.exit(f"invalid BENCH_CONTEXTS={contexts_raw!r} (want comma-separated "
                 f"integers): {exc}")
    runs = int(cfg("BENCH_RUNS", "3"))
    warmup = int(cfg("BENCH_WARMUP", "1"))
    cache_probe = (cfg("BENCH_CACHE_PROBE") or "").strip().lower() in ("1", "true", "yes")
    tags = [t.strip() for t in (cfg("BENCH_TAGS") or "").split(",") if t.strip()]
    max_tokens = int(cfg("BENCH_MAX_TOKENS", str(DEFAULT_MAX_TOKENS)))
    levels_raw = cfg("BENCH_LEVELS", ",".join(str(l) for l in DEFAULT_LEVELS))
    levels = sorted({int(x) for x in levels_raw.split(",") if x.strip()})
    if args.quick:
        levels = [1, 8]
        contexts = [512]
        runs = 1
        warmup = 1  # --quick is a fixed fast check, independent of BENCH_WARMUP
    if not levels or any(l < 1 for l in levels):
        sys.exit(f"no usable concurrency levels in BENCH_LEVELS={levels_raw!r}")
    if not contexts or any(c < 1 for c in contexts):
        sys.exit(f"no usable context sizes in BENCH_CONTEXTS={contexts_raw!r}")

    headers = {}
    if basic:
        import base64
        user, _, pw = basic.partition(":")
        if not user or not pw:
            sys.exit(f"BENCH_BASIC_AUTH must be 'user:pass', got {basic!r}")
        headers["Authorization"] = "Basic " + base64.b64encode(
            f"{user}:{pw}".encode()).decode()
    elif api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    # Keyless endpoint (BENCH_API_KEY empty): the engine enforces no auth
    # at all, so an empty header set is valid here.
    header_note = ("basic-auth (gateway)" if basic
                   else "bearer api-key" if api_key
                   else "keyless (no auth enforced)")

    # KV pool: explicit override wins; else the engine-reported elastic
    # ceiling (basalt); else the 265K fallback constant
    global KV_POOL_TOKENS_APPROX
    pool_env = cfg("BENCH_KV_POOL_TOKENS")
    if pool_env:
        KV_POOL_TOKENS_APPROX = int(pool_env)
    else:
        ceiling = engine_kv_ceiling(base_url, headers, timeout_s)
        if ceiling:
            KV_POOL_TOKENS_APPROX = ceiling
            print(f"kv pool  : engine-reported elastic KV ceiling "
                  f"~{ceiling // 1000}K tokens", flush=True)

    raw_models = (args.model or cfg("BENCH_MODEL") or "").strip()
    if raw_models:
        wanted = [m.strip() for m in raw_models.split(",") if m.strip()]
        models = [{"id": m, "max_model_len": None} for m in wanted]
        model_note = "explicit"
        # best-effort: the engine's own per-model context length (basalt
        # reports meta.n_ctx) keeps the sweep from clamping to MAX_MODEL_LEN
        try:
            known = {r["id"]: r.get("max_model_len")
                     for r in fetch_models(base_url, headers, timeout_s)}
            for rec in models:
                rec["max_model_len"] = known.get(rec["id"])
        except Exception:
            pass
    else:
        models = discover_models(base_url, headers, timeout_s, "qwen3.8-27b")
        model_note = "discovered via /v1/models"

    # static suite parameters (the per-model sweep clamps contexts to that
    # model's own max_model_len)
    safety = 256
    transport = "httpx" if importlib.util.find_spec("httpx") else "urllib"

    print(f"base_url : {base_url} ({header_note})")
    for m in models:
        print(f"model    : {m['id']} ({model_note})")
    print(f"max_tokens={max_tokens}, {warmup} warm-up + {runs} timed batch(es) "
          f"per context x level combo" + ("; cache probe on" if cache_probe else ""))
    if tags:
        print(f"tags     : {', '.join(tags)}")

    gpu_before = gpu_snapshot()
    if gpu_before:
        print(f"gpu      : {gpu_before['name']} | {gpu_before['util_pct']}% | "
              f"{gpu_before['mem_used']} | {gpu_before['power_w']} W | "
              f"{gpu_before['temp_c']} C")

    seed_base = int(time.time()) % 100000
    per_model = []      # {model, plan, contexts, combos, requests}
    all_requests = []
    any_plan = False
    try:
        for mi, model_rec in enumerate(models):
            plan, ctxs, combos, requests, _thinking, probes = sweep_model(
                model_rec, base_url, headers, cfg, levels, contexts, max_tokens,
                warmup, runs, timeout_s, seed_base + mi * 1_000_000, safety,
                cache_probe)
            any_plan = any_plan or any(plan.values())
            per_model.append({"model": model_rec["id"], "plan": plan,
                              "contexts": ctxs, "combos": combos,
                              "cache_probe": probes})
            all_requests.extend(requests)
    except KeyboardInterrupt:
        print("\ninterrupted — writing partial results", flush=True)
    if not any_plan:
        sys.exit(f"no context x level combination fits the "
                 f"~{KV_POOL_TOKENS_APPROX // 1000}K-token KV pool — lower "
                 f"BENCH_CONTEXTS, BENCH_LEVELS, or BENCH_MAX_TOKENS")

    gpu_after = gpu_snapshot()

    requests_json = [
        {k: r[k] for k in ("model", "context", "level", "batch", "role", "seed",
                           "prompt_tokens", "completion_tokens", "ttft_s",
                           "prefill_tps", "decode_tps", "e2e_s", "e2e_tps",
                           "start_abs", "end_abs", "error")}
        for r in all_requests
    ]
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "endpoint": base_url,
        "auth": "basic" if basic else "bearer",
        "model": ",".join(m["id"] for m in models),
        "models": [m["id"] for m in models],
        "model_source": model_note,
        "tags": tags,
        "transport": transport,
        "concurrency_levels": levels,
        "context_targets": contexts,
        "kv_pool_tokens_approx": KV_POOL_TOKENS_APPROX,
        "max_tokens": max_tokens,
        "runs_per_combo": runs,
        "warmup_per_combo": warmup,
        "notes": "padding token-accurate where a tokenizer.json matched, "
                 "else char heuristic (per model, see requests[].model)",
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
        "models_detail": [
            {
                "model": pm["model"],
                "contexts": [
                    {
                        "context": ctx,
                        "levels": [
                            {"concurrency": lvl, "batches": pm["combos"][ctx][lvl]}
                            for lvl in pm["plan"][ctx]
                        ],
                    }
                    for ctx in pm["contexts"] if pm["plan"][ctx]
                ],
                "cache_probe": pm.get("cache_probe", []),
            }
            for pm in per_model
        ],
        "requests": requests_json,
    }
    out_dir = REPO_ROOT / "benchmarks" / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    for name in (f"{stamp}_parallel.json", "latest_parallel.json"):
        (out_dir / name).write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nresults: {out_dir / (stamp + '_parallel.json')}")

    # markdown: one section per model, one table per context; throughput/wall
    # cells are medians over the timed batches of the combo, latency cells
    # pool every timed request of it
    def failed_summary(s: dict) -> bool:
        return s["failed"] == s["requests"] and s["requests"] > 0

    def fmt_ctx(c: int) -> str:
        return f"{c // 1024}K" if c >= 1024 and c % 1024 == 0 else str(c)

    print("\n## Markdown (paste into README)\n")
    for pm in per_model:
        if len(per_model) > 1:
            print(f"## {pm['model']}\n")
        for ctx in pm["contexts"]:
            if not pm["plan"][ctx]:
                continue
            print(f"### {fmt_ctx(ctx)} context\n")
            print("| concurrency | wall (s) | req/s | output (tok/s) | total (tok/s) "
                  "| TTFT p50 (s) | TTFT p95 (s) | E2E p50 (s) | E2E p95 (s) | decode (tok/s/req) |")
            print("|---|---|---|---|---|---|---|---|---|---|")
            for lvl in pm["plan"][ctx]:
                good = [s for s in pm["combos"][ctx][lvl] if not failed_summary(s)]
                if not good:
                    print(f"| {lvl} | — | — | — | — | — | — | — | — | — |")
                    continue
                reqs = [r for r in all_requests
                        if r["model"] == pm["model"]
                        and r["context"] == ctx and r["level"] == lvl
                        and r["role"] == "timed" and not r["error"]]
                pool_ttft = [r["ttft_s"] for r in reqs]
                pool_e2e = [r["e2e_s"] for r in reqs]
                decode_mean = statistics.mean(r["decode_tps"] for r in reqs) \
                    if reqs else 0.0
                print(f"| {lvl} | {statistics.median([x['wall_s'] for x in good]):.2f} | "
                      f"{statistics.median([x['req_s'] for x in good]):.2f} | "
                      f"{statistics.median([x['output_tps'] for x in good]):,.0f} | "
                      f"{statistics.median([x['total_tps'] for x in good]):,.0f} | "
                      f"{percentile(pool_ttft, 0.50):.2f} | {percentile(pool_ttft, 0.95):.2f} | "
                      f"{percentile(pool_e2e, 0.50):.2f} | {percentile(pool_e2e, 0.95):.2f} | "
                      f"{decode_mean:.1f} |")
            print()
    n_fail = sum(1 for r in all_requests if r["error"])
    print(f"\nmedians over the timed batches ({runs} per context x level combo; "
          f"all requests of a batch fire simultaneously, unique padding per "
          f"request: cold prefill despite --enable-prefix-caching; levels are "
          f"pool-capped per context so no batch exceeds the "
          f"~{KV_POOL_TOKENS_APPROX // 1000}K-token KV pool)"
          + (f"; {n_fail} failed request(s) excluded and recorded in the JSON"
             if n_fail else ""))
    if all_requests and all(r["error"] for r in all_requests):
        sys.exit("all requests failed — no measurements to report")
    return 0


if __name__ == "__main__":
    sys.exit(main())
