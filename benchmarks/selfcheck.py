#!/usr/bin/env python3
"""Assert-based selfcheck for the garbage-record fixes — no test framework.

Covers:
  1. run_once (the single sender both suites use) raises on an empty SSE
     stream (200 with no content, no usage) instead of recording a
     zero-token "success", and still records a usage-less stream that
     produced content chunks.
  2. parallel_bench.is_invalid_record picks errors + legacy zero-token
     garbage, never real records.
  3. server.py's mirrored is_invalid_record agrees (extracted via ast —
     importing server.py needs fastapi, which this env may not have).
  4. server.py's rerun-lineage bookkeeping (record_key + compute_open,
     extracted the same way): a run's open failures subtract what its
     transitive descendant reruns repaired; orphan parents and cycles safe.
  5. parallel_bench's fix-mode slot math (batch_measured / planned_slots /
     measured_slots / fix_slots) and the server.py mirrors agree; fire work
     = never-fired skeleton slots only, garbage/all-failed batches are
     repair work.
  6. compute_open's group-level "missing": planned timed slots no report in
     the lineage group (root + descendants) ever measured.

Run: python3 benchmarks/selfcheck.py
"""
import ast
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import context_bench as cb
import parallel_bench as pb  # stdlib-only deps (context_bench lazy-loads httpx)


def _padder(n, seed):
    return "p" * n


def test_run_once_empty_stream():
    def fake_stream(*args, **kwargs):
        # engine answered 200 but only streamed a role delta, then closed
        yield ('{"choices":[{"delta":{"role":"assistant"}}]}', 0.5)

    orig = cb.http_stream_request
    cb.http_stream_request = fake_stream
    try:
        pb.run_once("http://x", {}, "m", _padder, 1024, 0, 64, 30.0, False)
    except RuntimeError as e:
        assert "empty SSE stream" in str(e), e
    else:
        raise AssertionError("run_once accepted an empty SSE stream")
    finally:
        cb.http_stream_request = orig


def test_run_once_content_without_usage():
    def fake_stream(*args, **kwargs):
        yield ('{"choices":[{"delta":{"content":"he"}}]}', 1.0)
        yield ('{"choices":[{"delta":{"content":"llo"}}]}', 1.2)

    orig = cb.http_stream_request
    cb.http_stream_request = fake_stream
    try:
        m = pb.run_once("http://x", {}, "m", _padder, 1024, 0, 64, 30.0, False)
    finally:
        cb.http_stream_request = orig
    assert m["completion_tokens"] == 2, m
    assert m["prompt_tokens"] == -1, m
    assert m["ttft_s"] > 0, m


CASES = [
    ({"error": "HTTP 500: boom", "prompt_tokens": -1,
      "completion_tokens": 0, "ttft_s": 0.0}, True),
    # legacy garbage: empty SSE stream recorded as zero-token success
    ({"prompt_tokens": -1, "completion_tokens": 0, "ttft_s": 0.0,
      "e2e_s": 0.0, "error": ""}, True),
    # real measurement
    ({"prompt_tokens": 8192, "completion_tokens": 256, "ttft_s": 0.4,
      "error": ""}, False),
    # measured content but no usage event — a real (if imprecise) measurement
    ({"prompt_tokens": -1, "completion_tokens": 5, "ttft_s": 0.2,
      "error": ""}, False),
]


def test_invalid_record_predicate():
    for rec, expected in CASES:
        got = pb.is_invalid_record(rec)
        assert got is expected, (rec, got, expected)


def test_server_predicate_agrees():
    src = (HERE / "server.py").read_text()
    fn = next(n for n in ast.parse(src).body
              if isinstance(n, ast.FunctionDef) and n.name == "is_invalid_record")
    ns = {}
    exec(ast.get_source_segment(src, fn), ns)
    for rec, _ in CASES:
        assert ns["is_invalid_record"](rec) is pb.is_invalid_record(rec), rec


def _server_fns(*names):
    """Extract top-level functions from server.py by name (importing the
    module needs fastapi, which this env may not have)."""
    src = (HERE / "server.py").read_text()
    ns = {}
    for n in ast.parse(src).body:
        if isinstance(n, ast.FunctionDef) and n.name in names:
            exec(ast.get_source_segment(src, n), ns)
    missing = set(names) - set(ns)
    assert not missing, f"server.py no longer defines {missing}"
    return ns


def test_record_key():
    record_key = _server_fns("record_key")["record_key"]
    rec = {"model": "m", "context": 1024, "level": 1, "batch": 0,
           "role": "timed", "seed": 7}
    assert record_key(rec) == ("m", 1024, 1, 0, "timed", 7)
    # rerun_report updates records in place — the same record must keep its
    # key across reports; absent fields still hash to a stable key
    assert record_key(dict(rec, error="HTTP 500")) == record_key(rec)
    assert record_key({}) == (None, None, None, None, None, None)


def test_compute_open():
    compute_open = _server_fns("compute_open")["compute_open"]

    def L(parent, invalid, valid=()):
        return {"parent": parent, "invalid": set(invalid),
                "valid": set(valid), "total": len(invalid) + len(valid)}

    # chain: M fails a,b,c; D1 repairs a,b (leaves c,d); D2 repairs c
    lineage = {"M": L(None, {"a", "b", "c"}),
               "D1": L("M", {"c", "d"}, {"a", "b"}),
               "D2": L("D1", {"d"}, {"c"})}
    compute_open(lineage)
    assert (lineage["M"]["open"], lineage["D1"]["open"],
            lineage["D2"]["open"]) == (0, 1, 1), lineage

    # sibling reruns each repair a different failure of the same source
    lineage = {"M": L(None, {"a", "b"}),
               "S1": L("M", {"b"}, {"a"}),
               "S2": L("M", {"a"}, {"b"})}
    compute_open(lineage)
    assert (lineage["M"]["open"], lineage["S1"]["open"],
            lineage["S2"]["open"]) == (0, 1, 1), lineage

    # orphan: the source run was deleted → treated as a root
    lineage = {"X": L("GONE", {"a"})}
    compute_open(lineage)
    assert lineage["X"]["open"] == 1, lineage

    # cycle: A ↔ B must terminate
    lineage = {"A": L("B", {"x"}), "B": L("A", {"y"})}
    compute_open(lineage)
    assert "open" in lineage["A"] and "open" in lineage["B"], lineage


def _fix_fixture():
    """A 2-model skeleton, runs_per_combo=2. a/2048: c=1 has a measured
    batch + a zero-token garbage batch (bi1), c=2 never fired. a/8192:
    c=4 has an all-failed batch (bi0) + a measured one (bi1). b/32768:
    c=8 measured bi0 only."""
    return {
        "runs_per_combo": 2,
        "models_detail": [
            {"model": "a", "contexts": [
                {"context": 2048, "levels": [
                    {"concurrency": 1, "batches": [
                        {"requests": 1, "failed": 0, "ttft_p50_s": 0.4,
                         "output_tps": 50.0},
                        {"requests": 1, "failed": 0}]},
                    {"concurrency": 2, "batches": []},
                ]},
                {"context": 8192, "levels": [
                    {"concurrency": 4, "batches": [
                        {"requests": 4, "failed": 4, "wall_s": 1.0},
                        {"requests": 4, "failed": 0, "output_tps": 9.0,
                         "ttft_p50_s": 1.0}]},
                ]},
            ]},
            {"model": "b", "contexts": [
                {"context": 32768, "levels": [
                    {"concurrency": 8, "batches": [
                        {"requests": 8, "failed": 0, "output_tps": 50.0,
                         "ttft_p50_s": 2.0}]},
                ]},
            ]},
        ],
    }


def test_fix_slot_math():
    bm = pb.batch_measured
    assert bm(None) is False
    assert bm({}) is False
    # zero-token garbage: fired, failed=0, but no metrics at all
    assert bm({"requests": 4, "failed": 0, "wall_s": 2.0}) is False
    # all-failed batch
    assert bm({"requests": 4, "failed": 4, "wall_s": 2.0}) is False
    # real measurement
    assert bm({"requests": 4, "failed": 0, "output_tps": 100.0,
               "ttft_p50_s": 0.5}) is True
    # sequential repair: latency kept, throughput dropped — still measured
    assert bm({"requests": 4, "failed": 1, "ttft_p50_s": 1.2,
               "decode_tps_mean": 200.0}) is True
    rep = _fix_fixture()
    assert pb.planned_slots(rep) == [
        ("a", 2048, 1, 0), ("a", 2048, 1, 1), ("a", 2048, 2, 0),
        ("a", 2048, 2, 1), ("a", 8192, 4, 0), ("a", 8192, 4, 1),
        ("b", 32768, 8, 0), ("b", 32768, 8, 1)]
    assert pb.measured_slots(rep) == {
        ("a", 2048, 1, 0), ("a", 8192, 4, 1), ("b", 32768, 8, 0)}
    # fire = never-fired slots only (bi beyond the summary list); garbage
    # and all-failed batches are repair work, not fire work
    assert pb.fix_slots(rep) == [("a", 2048, 2, 0), ("a", 2048, 2, 1),
                                 ("b", 32768, 8, 1)]
    # server.py mirrors agree with the suite
    ns = _server_fns("batch_measured", "planned_slots", "measured_slots")
    assert ns["planned_slots"](rep) == pb.planned_slots(rep)
    assert ns["measured_slots"](rep) == pb.measured_slots(rep)
    for md in rep["models_detail"]:
        for c in md["contexts"]:
            for l in c["levels"]:
                for s in l["batches"]:
                    assert ns["batch_measured"](s) is bm(s)


def test_compute_open_missing():
    compute_open = _server_fns("compute_open")["compute_open"]

    def L(parent, invalid, valid=(), planned=(), measured=()):
        return {"parent": parent, "invalid": set(invalid),
                "valid": set(valid), "total": len(invalid) + len(valid),
                "planned": set(planned), "measured": set(measured)}

    P = {("m", 2048, 1, 0), ("m", 2048, 1, 1), ("m", 2048, 2, 0)}
    # R has a garbage slot (1,0) repaired by fix descendant F; (1,1) stays
    # missing across the whole group
    lineage = {"R": L(None, {("m", 2048, 1, 0, "t", 1)},
                      {("m", 2048, 2, 0, "t", 2)}, P, {("m", 2048, 2, 0)}),
               "F": L("R", set(), {("m", 2048, 1, 0, "t", 1)}, P,
                      {("m", 2048, 2, 0), ("m", 2048, 1, 0)})}
    compute_open(lineage)
    assert lineage["R"]["open"] == 0, lineage
    assert lineage["R"]["missing"] == 1, lineage
    assert lineage["F"]["missing"] == 1, lineage
    # orphan (source gone) stands alone as its own root
    lineage = {"O": L("GONE", {("m", 1, 1, 0, "t", 3)},
                      planned={("m", 1, 1, 0)})}
    compute_open(lineage)
    assert (lineage["O"]["open"], lineage["O"]["missing"]) == (1, 1), lineage
    # legacy lineage entries without planned/measured still compute open
    lineage = {"M": L(None, {"a"})}
    compute_open(lineage)
    assert lineage["M"]["open"] == 1 and lineage["M"]["missing"] == 0, lineage


if __name__ == "__main__":
    test_run_once_empty_stream()
    test_run_once_content_without_usage()
    test_invalid_record_predicate()
    test_server_predicate_agrees()
    test_record_key()
    test_compute_open()
    test_fix_slot_math()
    test_compute_open_missing()
    print("selfcheck OK: shared run_once empty-stream raise, usage-less fallback, "
          "is_invalid_record (parallel_bench + server.py mirror), "
          "rerun lineage (record_key/compute_open), "
          "fix slots (batch_measured/fix_slots + server mirrors, "
          "compute_open group missing)")