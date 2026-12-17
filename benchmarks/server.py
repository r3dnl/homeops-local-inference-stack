"""On-demand benchmark control service for the Qwen3.8-27B inference stack.

Runs benchmarks/parallel_bench.py (the unified concurrency-grid runner;
context_bench.py stays for terminal one-off sweeps) as a subprocess, then
exposes:

  GET  /docs              OpenAPI docs (headless REST API; the GUI is a
                          separate decoupled frontend hitting this API)
  GET  /config            GUI boot payload: defaults, slider cap + workload
                          watermark, host topology, live model list
                          (+ "keyed": whether an API key is required here)
  GET  /status            active-run state + last result summary
  POST /bench             start a run  body: {levels?, contexts?, runs?,
                          warmup?, cache_probe?, models?, tags?} — unset
                          fields fall back to the BENCH_* defaults
  GET  /runs              run index (all stored runs, incl. local ones,
                          newest first)
  GET  /runs/{run_id}     stored run: index entry + full report JSON
  POST /runs/{run_id}/fix complete a stored parallel run: fire the
                          missing datapoints + re-fire open failures
  POST /runs/select       {"run": "<id>"} — pick the run the dashboard
                          table shows (bench_selected_ctx_value)
  GET  /bench             runs started by this process, newest first
  GET  /bench/{run_id}   state + report of one run
  GET  /metrics           Prometheus text (per-run + selected-run series)

Auth: when BENCH_ACCESS_KEY is non-empty every endpoint except /docs and
/openapi.json requires "Authorization: Bearer <key>" or "x-api-key: <key>"
(same rule as the basalt inference endpoint on 8020). Empty = open.

Idle-safe: the container autostarts with the stack and holds an idle GPU
device reservation only so nvidia-smi can report the GPU in the run
topology — it never runs GPU compute. Single-flight: one run at a time.

Runs index: benchmarks/results/runs.jsonl (one line per completed run:
id, tags, times, exit code, medians, models/contexts/levels/warmup) plus
the suite's own report JSONs, so local (host-side) runs show up in the
index too.
"""

from __future__ import annotations

import base64
import json
import os
import platform
import re
import secrets
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, field_validator

APP_ROOT = Path(__file__).resolve().parent          # <repo>/benchmarks (or /app/benchmarks)
REPO_ROOT = APP_ROOT.parent
SUITE = REPO_ROOT / "benchmarks" / "parallel_bench.py"   # the unified runner
ACCESS_KEY = (os.environ.get("BENCH_ACCESS_KEY") or "").strip()
# paths that never require the key (docs + the GUI's key probe)
OPEN_PATHS = ("/docs", "/openapi.json", "/config")
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
LATEST = RESULTS_DIR / "latest.json"
RUNS_INDEX = RESULTS_DIR / "runs.jsonl"

RESULTS_RE = re.compile(r"results:\s*(\S+\.json)")
REPORT_STEM_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})(?:_(.*))?$")
METRIC_KEYS = ("decode_tps", "ttft_s", "prefill_tps", "e2e_s")
MAX_METRIC_RUNS = 15   # how many recent runs get per-run metric series


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key) or default


def _int(key: str, default: int) -> int:
    try:
        return int(_env(key, str(default)))
    except ValueError:
        return default


def _int_list(key: str, default: str) -> list[int]:
    """Comma-separated int knob -> list (a bad value falls back to the default)."""
    try:
        return [int(x) for x in _env(key, default).split(",") if x.strip()]
    except ValueError:
        return [int(x) for x in default.split(",")]


BASE_URL = _env("BENCH_BASE_URL", "http://localhost:8020")
# run-shaping defaults (the GUI pre-selects from these; BENCH_* env or
# benchmarks/.env in the container overrides them)
MAX_LEVELS = max(1, _int("BENCH_MAX_LEVELS", 16))
DEFAULT_LEVELS = _int_list("BENCH_LEVELS", "1,2,3,4")
DEFAULT_CONTEXTS = _int_list("BENCH_CONTEXTS", "8192,32768,65536,131072")
DEFAULT_RUNS = max(1, _int("BENCH_RUNS", 1))
DEFAULT_WARMUP = _env("BENCH_WARMUP", "1").strip() not in ("", "0")
DEFAULT_CACHE_PROBE = _env("BENCH_CACHE_PROBE", "0").strip().lower() in ("1", "true", "yes")
# projected-workload warning threshold (models x contexts x sum over levels
# of level x (runs + warmup)); 0 disables it
_wm = _int("BENCH_WORKLOAD_WATERMARK", 1000)
WATERMARK: int | None = _wm if _wm > 0 else None


def _gpu_name() -> str | None:
    """GPU name for the topology tag; None when nvidia-smi is unavailable."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip().splitlines()[0].strip() or None
    except Exception:
        return None


def _hostname() -> str:
    # /etc/hostname is bind-mounted from the host by compose; in a container
    # without the mount it (like gethostname()) is just the container id
    try:
        return Path("/etc/hostname").read_text().strip() or socket.gethostname()
    except OSError:
        return socket.gethostname()


TOPOLOGY = {
    "hostname": _hostname(),
    "os": platform.release(),
    "gpu": _gpu_name(),
    "engine": urllib.parse.urlparse(BASE_URL).hostname or BASE_URL,
}


def _engine_headers() -> dict:
    """Auth headers for the engine endpoint (same knobs the runner reads)."""
    basic = _env("BENCH_BASIC_AUTH")
    if basic:
        user, _, pw = basic.partition(":")
        if user and pw:
            return {"Authorization": "Basic " + base64.b64encode(
                f"{user}:{pw}".encode()).decode()}
    key = _env("BENCH_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


def _fetch_models() -> list[str]:
    """Live model list for the GUI's selector; [] when the endpoint is down."""
    req = urllib.request.Request(BASE_URL.rstrip("/") + "/v1/models",
                                 headers=_engine_headers())
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
        return [m["id"] for m in data.get("data", []) if m.get("id")]
    except Exception:
        return []


def effective_config() -> dict[str, Any]:
    """GUI boot payload: defaults, caps, topology, live models."""
    return {
        "keyed": bool(ACCESS_KEY),
        "base_url": BASE_URL,
        "max_levels": MAX_LEVELS,
        "watermark": WATERMARK,
        "defaults": {
            "levels": DEFAULT_LEVELS,
            "contexts": DEFAULT_CONTEXTS,
            "runs": DEFAULT_RUNS,
            "warmup": DEFAULT_WARMUP,
            "cache_probe": DEFAULT_CACHE_PROBE,
        },
        "topology": TOPOLOGY,
        "models": _fetch_models(),
        "timeout_s": _env("BENCH_TIMEOUT_S", "600"),
    }


def sanitize_tag(tag: str) -> str:
    """Run tag -> Prometheus-label-safe, legend-friendly (<= 40 chars)."""
    tag = re.sub(r"[^a-zA-Z0-9._-]", "-", tag.strip())
    return tag[:40] or ""


class BenchRequest(BaseModel):
    """Unset fields fall back to the BENCH_* defaults (parsed at module level)."""
    levels: list[int] = Field(default_factory=lambda: list(DEFAULT_LEVELS))
    contexts: list[int] = Field(default_factory=lambda: list(DEFAULT_CONTEXTS))
    runs: int = Field(default_factory=lambda: DEFAULT_RUNS, ge=1)
    warmup: bool = DEFAULT_WARMUP
    cache_probe: bool = DEFAULT_CACHE_PROBE
    models: list[str] | None = None
    tags: list[str] = Field(default_factory=list)

    @field_validator("levels")
    @classmethod
    def _check_levels(cls, v: list[int]) -> list[int]:
        if not v:
            raise ValueError("levels: pick at least one concurrency level")
        if any(l < 1 or l > MAX_LEVELS for l in v):
            raise ValueError(f"levels must be integers in 1..{MAX_LEVELS}")
        return sorted(set(v))

    @field_validator("contexts")
    @classmethod
    def _check_contexts(cls, v: list[int]) -> list[int]:
        if not v:
            raise ValueError("contexts: pick at least one context size")
        if any(c < 1 for c in v):
            raise ValueError("contexts must be positive integers")
        return sorted(set(v))

    @field_validator("models")
    @classmethod
    def _check_models(cls, v: list[str] | None) -> list[str] | None:
        out = [m.strip() for m in (v or []) if m.strip()]
        return out or None  # empty selection = auto-detect everything online

    @field_validator("tags")
    @classmethod
    def _check_tags(cls, v: list[str]) -> list[str]:
        return [t.strip()[:120] for t in v if t.strip()]


def ctx_label(label: str) -> str:
    """'32k' -> '032_32k' (zero-padded so Grafana legends sort numerically)."""
    m = re.match(r"(\d+)k?", label)
    return f"{int(m.group(1)):03d}_{label}" if m else label


def context_medians(report: dict) -> dict[str, dict[str, float]]:
    """Per-context medians over the timed, non-cached, successful runs
    (same selection the suite uses for its markdown table)."""
    rows: dict[str, list[dict]] = {}
    for r in report.get("runs", []):
        if r.get("cached") or r.get("note", "").startswith("error:") or r.get("prompt_tokens", 0) <= 0:
            continue
        rows.setdefault(r["size_label"], []).append(r)
    out: dict[str, dict[str, float]] = {}
    for label, rs in rows.items():
        med = lambda key: statistics.median([x[key] for x in rs if x.get(key) is not None])
        out[ctx_label(label)] = {
            "prompt_tokens": med("prompt_tokens"),
            "ttft_s": med("ttft_s"),
            "prefill_tps": med("prefill_tps"),
            "decode_tps": med("decode_tps"),
            "e2e_s": med("e2e_s"),
        }
    return dict(sorted(out.items()))


def is_invalid_record(r: dict) -> bool:
    # keep in sync with parallel_bench.is_invalid_record — server.py runs as
    # benchmarks.server under uvicorn and cannot import the suite script.
    if r.get("error"):
        return True
    return (r.get("prompt_tokens", -1) == -1
            and not r.get("completion_tokens") and not r.get("ttft_s"))


def count_failed(report: dict) -> int:
    """Failed requests in a stored report (parallel suite: requests[].error or
    invalid zero-token records; context suite: runs[].note starting with
    'error:')."""
    reqs = report.get("requests")
    if isinstance(reqs, list):
        return sum(1 for r in reqs if isinstance(r, dict) and is_invalid_record(r))
    runs = report.get("runs")
    if isinstance(runs, list):
        return sum(1 for r in runs
                   if isinstance(r, dict) and str(r.get("note", "")).startswith("error:"))
    return 0


def batch_measured(b: dict | None) -> bool:
    # keep in sync with parallel_bench.batch_measured (same ast-extraction
    # reason as is_invalid_record above)
    return bool(b) and b.get("requests", 0) > 0 and b.get("failed", 0) < b["requests"] \
        and bool(b.get("output_tps") or b.get("ttft_p50_s") or b.get("e2e_p50_s")
                 or b.get("decode_tps_mean"))


def planned_slots(report: dict) -> list:
    # keep in sync with parallel_bench.planned_slots
    runs = report.get("runs_per_combo") or 0
    out = []
    for md in report.get("models_detail") or []:
        for c in md.get("contexts") or []:
            for l in c.get("levels") or []:
                out += [(md["model"], c["context"], l["concurrency"], bi)
                        for bi in range(runs)]
    return out


def measured_slots(report: dict) -> set:
    # keep in sync with parallel_bench.measured_slots
    out = set()
    for md in report.get("models_detail") or []:
        for c in md.get("contexts") or []:
            for l in c.get("levels") or []:
                for bi, s in enumerate(l.get("batches") or []):
                    if batch_measured(s):
                        out.add((md["model"], c["context"], l["concurrency"], bi))
    return out


def record_key(r: dict) -> tuple:
    """Stable identity of a parallel-bench record across reruns —
    rerun_report updates failed records in place (same model/context/
    level/batch/seed), so the same key reappears in every descendant."""
    return (r.get("model"), r.get("context"), r.get("level"),
            r.get("batch"), r.get("role"), r.get("seed"))


def compute_open(lineage: dict) -> None:
    """Fill in L["open"] and L["missing"] per run.

    open: invalid records that none of the transitive descendant reruns
    repaired (a record counts as repaired once any deeper report in the
    run's subtree measured it valid).
    missing: planned timed slots that no report in the run's lineage group
    (root + all descendants) ever measured — the holes the merged Results
    view shows, and what POST /runs/{id}/fix fires.

    lineage maps run id -> {"parent": id|None, "invalid": set,
    "valid": set, "planned": set, "measured": set}; a parent missing from
    the map (deleted source run) makes the run a root. Cycle-safe."""
    children: dict = {}
    for stem, L in lineage.items():
        p = L.get("parent")
        if p and p in lineage and p != stem:
            children.setdefault(p, []).append(stem)

    def subtree(root: str) -> list:
        out, seen, stack = [], {root}, [root]
        while stack:
            s = stack.pop()
            out.append(s)
            for c in children.get(s, ()):
                if c not in seen:
                    seen.add(c)
                    stack.append(c)
        return out

    def root_of(stem: str) -> str:
        seen = {stem}
        while True:
            p = lineage.get(stem, {}).get("parent")
            if not p or p not in lineage or p in seen:
                return stem
            seen.add(p)
            stem = p

    for stem, L in lineage.items():
        repaired: set = set()
        for s in subtree(stem):
            if s != stem:
                repaired |= lineage[s]["valid"]
        L["open"] = len(L["invalid"] - repaired)
        gmeasured: set = set()
        for s in subtree(root_of(stem)):
            gmeasured |= lineage[s].get("measured") or set()
        L["missing"] = len((L.get("planned") or set()) - gmeasured)


class Run:
    def __init__(self, run_id: str, req: BenchRequest):
        self.id = run_id
        self.req = req
        self.tags = list(req.tags)
        self.state = "starting"                    # starting|running|done|failed
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.started_ts = time.time()
        self.finished_at: str | None = None
        self.exit_code: int | None = None
        self.error: str | None = None
        self.report: dict | None = None
        self.report_file: str | None = None
        self._proc: subprocess.Popen | None = None

    def to_dict(self, include_report: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "tags": self.tags,
            "state": self.state,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "exit_code": self.exit_code,
            "params": self.req.model_dump(),
        }
        if self.error:
            d["error"] = self.error
        if include_report and self.report:
            d["report"] = self.report
        return d


class BenchService:
    def __init__(self) -> None:
        self.runs: dict[str, Run] = {}
        self.index: dict[str, dict[str, Any]] = {}   # run id -> index entry
        self.runs_total = 0
        self.runs_failed = 0
        self.last_run_at: float | None = None
        self.last_run_id: str | None = None
        self.selected_run: str | None = None
        self._load_index()

    # ------------------------------------------------------------------ index
    def _load_index(self) -> None:
        """Discover stored runs: runs.jsonl lines + the suite's report JSONs
        (the latter also picks up host-side local runs)."""
        seen: dict[str, dict[str, Any]] = {}
        lineage: dict[str, dict[str, Any]] = {}   # parallel-run id -> rerun bookkeeping
        selected: str | None = None
        if RUNS_INDEX.exists():
            for line in RUNS_INDEX.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("op") == "select":
                    selected = rec.get("run")
                elif rec.get("id"):
                    seen[rec["id"]] = rec
        for f in sorted(RESULTS_DIR.glob("*.json")):
            if f.name == "latest.json":
                continue
            m = REPORT_STEM_RE.match(f.stem)
            if not m:
                continue
            try:
                report = json.loads(f.read_text())
            except Exception:
                continue
            if not isinstance(report, dict):
                continue
            # parallel-bench reports have no "runs" key; they still belong
            # in the index (medians come out empty for them)
            if "runs" not in report and "models_detail" not in report:
                continue
            entry = seen.get(f.stem, {"id": f.stem, "state": "done (stored)"})
            entry.setdefault("report_file", f.name)
            entry.setdefault("tag", m.group(2) or "")
            if not entry.get("finished_ts"):
                try:
                    entry["finished_ts"] = datetime.strptime(
                        m.group(1).replace("_", " "), "%Y-%m-%d %H:%M:%S").timestamp()
                except Exception:
                    entry["finished_ts"] = f.stat().st_mtime
            entry["medians"] = context_medians(report)
            entry.setdefault("models", report.get("models") or [])
            entry.setdefault("contexts", report.get("context_targets") or [])
            entry.setdefault("levels", report.get("concurrency_levels") or [])
            entry.setdefault("warmup", bool(report.get("warmup_per_combo")))
            if "tags" not in entry and report.get("tags"):
                entry["tags"] = list(report["tags"])
            # retro-fit: old runs.jsonl lines have no failed count, but the
            # report file does — recompute from it on every scan
            entry["failed_requests"] = count_failed(report)
            reqs = report.get("requests")
            if isinstance(reqs, list):
                # parallel report: track the rerun lineage so the Results
                # view can nest reruns and subtract records a descendant
                # rerun already repaired
                parent = report.get("rerun_of")
                lineage[f.stem] = {
                    "parent": Path(parent).stem if parent else None,
                    "invalid": {record_key(r) for r in reqs
                                if isinstance(r, dict) and is_invalid_record(r)},
                    "valid": {record_key(r) for r in reqs
                              if isinstance(r, dict) and not is_invalid_record(r)},
                    "total": len(reqs),
                    "planned": set(planned_slots(report)),
                    "measured": measured_slots(report),
                }
                entry["rerun_of"] = lineage[f.stem]["parent"]
            else:
                runs_n = report.get("runs")
                n_runs = len(runs_n) if isinstance(runs_n, list) else 0
                entry["rerun_of"] = None
                entry["failed_open"] = entry["failed_requests"]
                entry["datapoints"] = n_runs - entry["failed_requests"]
            seen[f.stem] = entry
        for entry in seen.values():
            # new records carry a tags list; legacy ones a single tag (jsonl
            # field, or the report-file stem suffix like "_parallel")
            if "tags" not in entry:
                legacy = entry.get("tag") or ""
                entry["tags"] = [legacy] if legacy else []
        compute_open(lineage)
        for stem, L in lineage.items():
            e = seen.get(stem)
            if e is not None:
                e["failed_open"] = L["open"]
                e["datapoints"] = L["total"] - L["open"]
                e["missing_datapoints"] = L["missing"]
        for e in seen.values():
            # entries whose report file is gone (index-only) carry no lineage
            e.setdefault("rerun_of", None)
            e.setdefault("failed_open", e.get("failed_requests", 0))
            e.setdefault("missing_datapoints", 0)
        # newest first by finished timestamp
        self.index = {k: v for k, v in sorted(
            seen.items(), key=lambda kv: kv[1].get("finished_ts") or 0, reverse=True)}
        self.selected_run = selected if selected in self.index else None

    def _record_run(self, run: Run, report: dict | None) -> None:
        # key the index entry by the report file's stem so a re-scan of
        # results/ merges with it instead of duplicating the run
        entry_id = Path(run.report_file).stem if run.report_file else run.id
        entry = {
            "id": entry_id,
            "tags": run.tags,
            "state": run.state,
            "started_at": run.started_at,
            "finished_at": run.finished_at,
            "exit_code": run.exit_code,
            "report_file": run.report_file,
            "finished_ts": time.time(),
            "medians": context_medians(report) if report else {},
        }
        # the Results selector reads these straight off the index entry —
        # the finished report wins, a failed run falls back to the request
        if report:
            entry["models"] = report.get("models") or []
            entry["contexts"] = report.get("context_targets") or []
            entry["levels"] = report.get("concurrency_levels") or []
            entry["warmup"] = bool(report.get("warmup_per_combo"))
            entry["failed_requests"] = count_failed(report)
        else:
            entry["models"] = run.req.models or []
            entry["contexts"] = run.req.contexts
            entry["levels"] = run.req.levels
            entry["warmup"] = bool(run.req.warmup)
        self.index[run.id] = entry
        self.last_run_at = time.time()
        self.last_run_id = run.id
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(RUNS_INDEX, "a") as f:
            f.write(json.dumps(entry) + "\n")

    # ------------------------------------------------------------------- runs
    def active(self) -> Run | None:
        return next((r for r in self.runs.values()
                     if r.state in ("starting", "running")), None)

    def start(self, req: BenchRequest) -> Run:
        if self.active() is not None:
            raise HTTPException(status_code=409, detail="a benchmark run is already in flight")
        if not SUITE.exists():
            raise HTTPException(status_code=500, detail=f"suite missing: {SUITE}")
        run = Run(time.strftime("%Y%m%d-%H%M%S"), req)
        self.runs[run.id] = run
        env = dict(os.environ)
        # explicit values always win over the runner's benchmarks/.env defaults
        env["BENCH_LEVELS"] = ",".join(str(v) for v in req.levels)
        env["BENCH_CONTEXTS"] = ",".join(str(v) for v in req.contexts)
        env["BENCH_RUNS"] = str(req.runs)
        env["BENCH_WARMUP"] = "1" if req.warmup else "0"
        env["BENCH_CACHE_PROBE"] = "1" if req.cache_probe else "0"
        if req.tags:
            env["BENCH_TAGS"] = ",".join(req.tags)
        if req.models:
            env["BENCH_MODEL"] = ",".join(req.models)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        log_path = RESULTS_DIR / f"{run.id}.log"
        log = open(log_path, "w")
        run._proc = subprocess.Popen(
            [sys.executable, str(SUITE)], env=env, cwd=str(REPO_ROOT),
            stdout=log, stderr=subprocess.STDOUT)
        run.state = "running"
        threading.Thread(target=self._reap, args=(run, log), daemon=True).start()
        return run

    def fix(self, run_id: str) -> Run:
        """Complete a stored parallel run: fire the datapoints its grid is
        still missing and re-fire any open invalid records (same log + reap
        machinery as start(); the suite writes a new tagged report)."""
        if self.active() is not None:
            raise HTTPException(status_code=409, detail="a benchmark run is already in flight")
        if not SUITE.exists():
            raise HTTPException(status_code=500, detail=f"suite missing: {SUITE}")
        entry = self.index.get(run_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"unknown run {run_id}")
        rf = entry.get("report_file")
        if not rf:
            raise HTTPException(status_code=400, detail=f"run {run_id} has no report file")
        path = RESULTS_DIR / rf
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"report file missing: {rf}")
        try:
            report = json.loads(path.read_text())
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"unreadable report {rf}: {exc}")
        if not isinstance(report.get("models_detail"), list):
            raise HTTPException(status_code=400,
                                detail=f"run {run_id} is not a parallel-suite report — nothing to fix")
        n_missing = entry.get("missing_datapoints") or 0
        n_open = entry.get("failed_open") or 0
        if n_missing == 0 and n_open == 0:
            raise HTTPException(status_code=400,
                                detail=f"run {run_id} has nothing to fix "
                                       f"(no missing datapoints, no open failures)")
        run = Run(time.strftime("%Y%m%d-%H%M%S"), BenchRequest())
        # carry the original run's tags (engine/hostname/model ...) plus a
        # fix marker so the Results table shows them like any other run
        run.tags = list(entry.get("tags") or report.get("tags") or []) + [f"fix {time.strftime('%H:%M')}"]
        self.runs[run.id] = run
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        log_path = RESULTS_DIR / f"{run.id}.log"
        log = open(log_path, "w")
        run._proc = subprocess.Popen(
            [sys.executable, str(SUITE), "--fix-of", str(path)],
            env=dict(os.environ), cwd=str(REPO_ROOT),
            stdout=log, stderr=subprocess.STDOUT)
        run.state = "running"
        threading.Thread(target=self._reap, args=(run, log), daemon=True).start()
        return run

    def _reap(self, run: Run, log) -> None:
        proc = run._proc
        assert proc is not None
        proc.wait()
        log.close()
        run.exit_code = proc.returncode
        run.finished_at = datetime.now(timezone.utc).isoformat()
        run.state = "done" if proc.returncode == 0 else "failed"
        self.runs_total += 1
        if proc.returncode != 0:
            self.runs_failed += 1
        try:
            with open(log.name, "r", errors="replace") as f:
                out_lines = f.readlines()
        except Exception:
            out_lines = []
        m = None
        for line in reversed(out_lines):
            m = RESULTS_RE.search(line)
            if m:
                break
        if m:
            run.report_file = Path(m.group(1)).name
            try:
                run.report = json.loads(Path(m.group(1)).read_text())
            except Exception as exc:
                run.error = f"could not read results file: {exc}"
        elif run.state == "failed":
            run.error = "suite exited non-zero:\n" + "".join(out_lines[-20:]).strip()
        self._record_run(run, run.report)

    def select_run(self, run_id: str) -> dict:
        entry = self.index.get(run_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"unknown run {run_id}")
        self.selected_run = run_id
        with open(RUNS_INDEX, "a") as f:
            f.write(json.dumps({"op": "select", "run": run_id}) + "\n")
        return entry

    def selected_entry(self) -> dict | None:
        if self.selected_run in self.index:
            return self.index[self.selected_run]
        if self.last_run_id:
            return self.index.get(self.last_run_id)
        return next(iter(self.index.values()), None)


svc = BenchService()
app = FastAPI(title="qwen3.8-27b benchmark control", docs_url="/docs")


@app.middleware("http")
async def require_api_key(request: Request, call_next):
    """Same rule as the basalt endpoint: keyed when BENCH_ACCESS_KEY is set,
    open when it is not. Constant-time compare on the key."""
    if not ACCESS_KEY or request.url.path in OPEN_PATHS:
        return await call_next(request)
    auth = request.headers.get("authorization", "")
    given = auth[7:].strip() if auth[:7].lower() == "bearer " else request.headers.get("x-api-key", "")
    if not given or not secrets.compare_digest(given, ACCESS_KEY):
        return JSONResponse({"detail": "unauthorized: missing or wrong API key"}, status_code=401)
    return await call_next(request)


@app.get("/config")
def config() -> dict:
    """Sync def on purpose: _fetch_models() blocks on urllib for up to 5 s
    and FastAPI runs sync endpoints in a worker thread."""
    return effective_config()


@app.get("/status")
async def status() -> dict:
    svc._load_index()  # re-scan results/ so post-startup runs show up
    active = svc.active()
    entry = svc.selected_entry()
    return {
        "active": active.to_dict() if active else None,
        "last_run_id": svc.last_run_id,
        "last_run_at": svc.last_run_at,
        "selected_run": entry,
        "runs_total": svc.runs_total,
        "runs_failed": svc.runs_failed,
        "index": [
            {k: v[k] for k in ("id", "tags", "state", "finished_at", "medians")
             if k in v}
            for v in list(svc.index.values())[:20]
        ],
    }


@app.post("/bench", status_code=202)
async def bench_start(req: BenchRequest) -> dict:
    run = svc.start(req)
    return run.to_dict()


@app.get("/runs")
async def runs_list() -> list[dict]:
    svc._load_index()  # re-scan results/ on every request: host-side local
    # runs and API runs both land there, and the index must not go stale
    return list(svc.index.values())


@app.get("/runs/{run_id}")
async def runs_get(run_id: str) -> dict:
    """Full detail of one stored run: index entry + the report JSON itself
    (the GUI renders context and parallel reports from this)."""
    svc._load_index()
    entry = svc.index.get(run_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"unknown run {run_id}")
    report = None
    rf = entry.get("report_file")
    if rf:
        p = RESULTS_DIR / rf
        if p.exists():
            try:
                report = json.loads(p.read_text())
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"unreadable report {rf}: {exc}")
    return {"entry": entry, "report": report}


@app.post("/runs/{run_id}/fix", status_code=202)
async def runs_fix(run_id: str) -> dict:
    svc._load_index()  # a run started host-side may not be in the index yet
    return svc.fix(run_id).to_dict()


@app.post("/runs/select")
async def runs_select(payload: dict) -> dict:
    run_id = payload.get("run", "")
    if not run_id:
        raise HTTPException(status_code=400, detail="body: {\"run\": \"<id>\"}")
    return svc.select_run(run_id)


@app.get("/bench")
async def bench_list() -> list[dict]:
    return [r.to_dict() for r in list(reversed(list(svc.runs.values())))[:20]]


@app.get("/bench/{run_id}")
async def bench_get(run_id: str) -> dict:
    run = svc.runs.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"unknown run {run_id}")
    return run.to_dict(include_report=True)


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics() -> str:
    svc._load_index()
    active = svc.active()
    lines = [
        "# HELP bench_status 0=idle, 1=a benchmark run is in flight",
        "# TYPE bench_status gauge",
        f"bench_status {1 if active else 0}",
        "# HELP bench_runs_total benchmark runs started (this process)",
        "# TYPE bench_runs_total counter",
        f"bench_runs_total {svc.runs_total}",
        "# HELP bench_runs_failed_total benchmark runs that ended non-zero",
        "# TYPE bench_runs_failed_total counter",
        f"bench_runs_failed_total {svc.runs_failed}",
    ]
    sel = svc.selected_entry()
    if sel and sel.get("medians"):
        lines += [
            "# HELP bench_selected_run_timestamp_seconds when the selected run finished",
            "# TYPE bench_selected_run_timestamp_seconds gauge",
            f"bench_selected_run_timestamp_seconds {sel.get('finished_ts') or 0:.0f}",
            "# HELP bench_selected_ctx_value per-context medians of the selected run",
            "# TYPE bench_selected_ctx_value gauge",
        ]
        for ctx, vals in sel["medians"].items():
            for k in METRIC_KEYS:
                lines.append(f'bench_selected_ctx_value{{context="{ctx}",metric="{k}"}} {vals[k]:.3f}')
    recent = [v for v in list(svc.index.values())[:MAX_METRIC_RUNS] if v.get("medians")]
    for entry in recent:
        # run label stays the stable id; tag = the joined raw tags, sanitized
        run_label = entry["id"]
        tag_label = sanitize_tag(",".join(entry.get("tags") or []))
        lines.append(f'bench_run_info{{run="{run_label}",id="{run_label}",tag="{tag_label}"}} 1')
        for ctx, vals in entry["medians"].items():
            for k in METRIC_KEYS:
                lines.append(
                    f'bench_ctx_value{{context="{ctx}",metric="{k}",'
                    f'run="{run_label}",id="{run_label}"}} {vals[k]:.3f}')
    return "\n".join(lines) + "\n"
