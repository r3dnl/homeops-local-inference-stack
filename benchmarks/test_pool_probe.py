#!/usr/bin/env python3
"""Assert-based check for parallel_bench's per-model capacity probe.

Drives the real sweep_model() against a stub OpenAI-compatible server
(stdlib http.server — no engine, no GPU) and checks the plan against the
two capacity regimes basalt reports via /v1/status:

  1. elastic KV (qwen4-like: ceiling reported, 8 slots) -> the plan caps
     against the ceiling (256K fits C=8; the 265K fallback would not)
  2. fixed slots (mistral5-like: no ceiling, serving=1) -> pool = slots x
     window, and levels above the slot count are capped (they would queue)
  3. fixed slots with a too-small window (muse-glimmer-like: 8 slots x
     262144 window) -> a 512K target is dropped per-session
  4. no capacity signal at all -> loud fallback to 265K
  5. BENCH_KV_POOL_TOKENS set -> the probe is skipped entirely
  6. a context at the window edge gets ~1% headroom, so padding drift
     (foreign tokenizer re-encodes ~0.5% longer) never 400s at the engine
  7. char-heuristic padder: one probe request measures the engine's real
     chars-per-token (stub density 5.6 ~ mistral5) and the note says so
  8. the density probe fails (engine reports 0 prompt tokens) -> the
     fallback ratio is kept and the note warns that sizes may mislabel

Regression this guards: the bench used to probe /v1/status once at startup
and read only the elastic ceiling, so fixed-slot models (mistral5,
muse-glimmer-1.5) planned against the 265K fallback — strangling their
real concurrency and mislabeling queueing as parallel throughput.

Run: python3 benchmarks/test_pool_probe.py
"""
import importlib.util
import io
import json
import sys
import threading
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # parallel_bench imports context_bench bare

_spec = importlib.util.spec_from_file_location("parallel_bench",
                                               HERE / "parallel_bench.py")
pb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pb)

CEILING = 2_259_096  # a qwen4-sized pool: 8 x (262144+256) fits, 265K's doesn't
STATE = {"ceiling": CEILING, "serving": 8, "window": 1048576, "posts": 0,
         "density": 4.1}  # stub chars-per-token; 0 makes usage report nothing
BASE_URL = ""


class Stub(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # connection-close SSE, works on both transports

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path != "/v1/status":
            self.send_response(404)
            self.end_headers()
            return
        context = {}
        if STATE["window"]:
            context["native"] = STATE["window"]
            context["max_positions"] = STATE["window"]
        if STATE["ceiling"]:
            context["elastic_kv_ceiling"] = STATE["ceiling"]
        body = {"context": context}
        if STATE["serving"]:
            body["concurrency"] = {"serving": STATE["serving"]}
        raw = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        STATE["posts"] += 1
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        content = body["messages"][0]["content"]
        pt = int(len(content) / STATE["density"]) if STATE["density"] else 0
        usage = json.dumps({"prompt_tokens": pt, "completion_tokens": 2})
        chunks = (b'data: {"choices":[{"delta":{"content":"READY"}}]}\n\n'
                  b'data: {"choices":[{"delta":{"content":" READY"}}],'
                  b'"usage":' + usage.encode() + b'}\n\n'
                  b'data: [DONE]\n\n')
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(chunks)


def make_cfg(env_pool):
    def cfg(k, d=None):
        if k == "BENCH_KV_POOL_TOKENS":
            return env_pool
        return d
    return cfg


def run_case(env_pool, contexts=(262144,), levels=(1, 8)):
    """One sweep_model() call; returns (plan, pool, slots, posts, stdout)."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        plan, _ctxs, _combos, _reqs, _th, _probes, pool, slots = \
            pb.sweep_model({"id": "stub-model", "max_model_len": 1048576},
                           BASE_URL, {}, make_cfg(env_pool), list(levels),
                           list(contexts), 256, 0, 1, 60.0, 4242, 256, False)
    return plan, pool, slots, STATE["posts"], buf.getvalue()


def main():
    global BASE_URL
    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    BASE_URL = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()

    # 1. elastic ceiling drives the plan (qwen4-like: 8 slots, ~2.26M pool)
    STATE.update(ceiling=CEILING, serving=8, window=1048576, posts=0)
    plan, pool, slots, posts, out = run_case(None)
    assert pool == CEILING, f"pool should be the probed ceiling, got {pool}"
    assert slots == 8, f"slots should come from the status probe, got {slots}"
    assert plan[262144] == [1, 8], \
        f"256K should fit C=8 in a {CEILING}-token pool, got {plan[262144]}"
    # load-forcer + density-calibration probe + C=1 batch (1 req) + C=8 (8)
    assert posts == 11, f"expected 11 posts, got {posts}"

    # 2. no ceiling, one serving slot (mistral5-like) -> pool = slots x window
    STATE.update(ceiling=None, serving=1, window=1048576, posts=0)
    plan, pool, slots, posts, out = run_case(None, contexts=(524288,))
    assert pool == 1048576, f"pool should be 1 slot x 1048576, got {pool}"
    assert plan[524288] == [1], \
        f"a 1-slot engine serializes; C=8 would queue, got {plan[524288]}"
    assert "serving slot" in out, f"the slot cap should be explained: {out}"
    assert posts == 3, f"load-forcer + calibration + 1 batch expected, got {posts}"

    # 3. fixed slots whose window is too small (muse-glimmer-like: 8 x 262K)
    STATE.update(ceiling=None, serving=8, window=262144, posts=0)
    plan, pool, slots, posts, out = run_case(None, contexts=(524288,))
    assert plan[524288] == [], \
        f"512K exceeds the 262K per-session window, got {plan[524288]}"
    assert "per-session window" in out, f"the window drop should be explained: {out}"
    assert posts == 2, f"load-forcer + calibration expected, got {posts} posts"

    # 4. no capacity signal at all -> loud 265K fallback
    STATE.update(ceiling=None, serving=None, window=None, posts=0)
    plan, pool, slots, posts, out = run_case(None)
    assert pool == 265000, f"pool should fall back to 265000, got {pool}"
    assert slots is None, f"slots should stay unknown, got {slots}"
    assert plan[262144] == [1], f"the 265K fallback should skip C=8, got {plan[262144]}"
    assert "WARNING" in out, "the no-signal case must warn loudly"
    assert posts == 3, f"load-forcer + calibration + 1 batch expected, got {posts}"

    # 5. BENCH_KV_POOL_TOKENS overrides the probe entirely
    STATE.update(ceiling=CEILING, serving=8, window=1048576, posts=0)
    plan, pool, slots, posts, out = run_case("500000")
    assert pool == 500000, f"pool should be the override, got {pool}"
    assert plan[262144] == [1], f"a 500K pool should skip C=8, got {plan[262144]}"
    assert posts == 2, f"the override skips the load-forcer, not calibration: {posts}"

    # 6. window-edge context keeps ~1% headroom for padding drift
    STATE.update(ceiling=CEILING, serving=8, window=1048576, posts=0)
    plan, pool, slots, posts, out = run_case(None, contexts=(1048576,))
    clamped = 1048576 - 256 - 1048576 // 100  # max_len - max_tokens - headroom
    assert list(plan) == [clamped], \
        f"1M should clamp to {clamped} (1% headroom), got {list(plan)}"
    assert plan[clamped] == [1], \
        f"8 x {clamped} exceeds the {CEILING}-token pool, got {plan[clamped]}"

    # 7. char-heuristic density gets calibrated against the engine (5.6 ~ mistral5)
    STATE.update(ceiling=CEILING, serving=8, window=1048576, posts=0, density=5.6)
    plan, pool, slots, posts, out = run_case(None)
    assert "calibrated to 5.6" in out, f"the probe should measure 5.6: {out}"
    assert plan[262144] == [1, 8], f"calibration must not change the plan: {plan}"

    # 8. a failed density probe keeps the fallback ratio and warns
    STATE.update(ceiling=CEILING, serving=8, window=1048576, posts=0, density=0)
    plan, pool, slots, posts, out = run_case(None)
    assert "probe failed" in out, f"a dead probe must be reported: {out}"
    assert plan[262144] == [1, 8], f"the fallback should still run: {plan}"

    server.shutdown()
    print("ok: capacity probe handles elastic, fixed-slot, window, fallback "
          "and override regimes; char-density calibration probes and degrades")


if __name__ == "__main__":
    main()