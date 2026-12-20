# Benchmark control service (on-demand; idle-safe).
#
# Runs benchmarks/context_bench.py as a subprocess behind a small
# FastAPI control/results API (benchmarks/server.py); Prometheus scrapes
# its /metrics for the per-run benchmark numbers. The container never
# runs GPU compute — compose reserves the device only so nvidia-smi can
# report the GPU in the run topology; the benchmarks themselves go out
# as OpenAI-API requests to the engine (BENCH_BASE_URL). Results + the
# run index land in the shared
# ./benchmarks/results bind mount (same folder local runs write to).

FROM python:3.13-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    fastapi \
    "uvicorn[standard]" \
    httpx \
    "tokenizers<1.0"
    # ponytail: tokenizers 1.0 dropped Tokenizer.encode/decode; unpin once
    # context_bench.make_padder is adapted to the 1.0 API.

# The suite (executed via subprocess) and the headless control API.
# results/ is bind-mounted over by compose (shared with host-side runs);
# ui/ (the static GUI, served by the separate bench-ui nginx service) is
# not part of this image.
COPY benchmarks/context_bench.py benchmarks/parallel_bench.py benchmarks/server.py /app/benchmarks/

EXPOSE 8040

CMD ["python", "-m", "uvicorn", "benchmarks.server:app", "--host", "0.0.0.0", "--port", "8040"]
