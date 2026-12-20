#!/usr/bin/env node
// Assert-based selfcheck for the compare-tab run list logic and the 3D-tab
// selection/combination logic (no framework).
// Extracts the pure functions from app.js and exercises grouping + filters.
// Run: node benchmarks/ui/selfcheck.js
"use strict";
const fs = require("fs");
const path = require("path");
const assert = require("assert");

const src = fs.readFileSync(path.join(__dirname, "app.js"), "utf8");

// slice a top-level declaration by name (brace counting; these bodies
// contain no braces inside strings)
function extract(name) {
  let i = src.indexOf("function " + name + "(");
  if (i < 0) i = src.indexOf("const " + name + " ="); // arrow-const form
  assert.ok(i >= 0, "found declaration " + name);
  let depth = 0, j = src.indexOf("{", i);
  for (; j < src.length; j++) {
    if (src[j] === "{") depth++;
    else if (src[j] === "}") { depth--; if (!depth) break; }
  }
  return src.slice(i, j + 1) + ";";
}

const cmpData = { index: [], details: new Map() };
const cmpFilter = { from: "", to: "", models: new Set() };
const g3dFilter = { from: "", to: "" };
// invalidBatch mirrors app.js's one-liner (extract() needs a brace body)
const invalidBatch = (b) => !!b && b.requests > 0 && (b.failed ?? 0) < b.requests
  && !b.output_tps && !b.ttft_p50_s && !b.e2e_p50_s && !b.decode_tps_mean;
// $ stub: the g3d filter helpers read their selects through it
const els = { "#g3d-engine": { value: "" }, "#g3d-model": { value: "" } };
const $ = (s) => els[s];
const harness = new Function("cmpData", "cmpFilter", "g3dFilter", "$", "invalidBatch",
  extract("splitTags") + "\n" +
  extract("dateInRange") + "\n" +
  extract("cmpRunMatches") + "\n" +
  extract("runModels") + "\n" +
  extract("cmpGroups") + "\n" +
  extract("runPassesLoad") + "\n" +
  extract("loadRangeBounds") + "\n" +
  extract("g3dRunMatches") + "\n" +
  extract("g3dCombine") + "\n" +
  "return { splitTags, dateInRange, cmpRunMatches, runModels, cmpGroups, runPassesLoad, loadRangeBounds, g3dRunMatches, g3dCombine };");
const { cmpRunMatches, runModels, cmpGroups, dateInRange, runPassesLoad, loadRangeBounds,
        g3dRunMatches, g3dCombine } =
  harness(cmpData, cmpFilter, g3dFilter, $, invalidBatch);

const run = (id, extra) => {
  const r = Object.assign({
    id, state: "done", tags: ["engine=vllm", "model=m1"],
    contexts: [1024], levels: [1, 2], warmup: false,
    finished_at: "2026-12-01T10:00:00", started_at: "2026-12-01T09:00:00",
  }, extra);
  r.finished_ts = Date.parse(r.finished_at) / 1000; // server-derived field
  return r;
};

// --- grouping -----------------------------------------------------------
cmpData.index = [
  run("r3", { rerun_of: "r2", finished_at: "2026-12-03T10:00:00" }),
  run("r1"),
  run("r2", { rerun_of: "r1", finished_at: "2026-12-02T10:00:00" }),
  run("orphan", { rerun_of: "gone" }),
];
let groups = cmpGroups();
assert.strictEqual(groups.length, 2, "root + orphan = 2 groups");
let g = groups.find((x) => x.root.id === "r1");
assert.deepStrictEqual(g.members.map((m) => m.id), ["r3", "r2", "r1"], "newest member first");

// cycle safety net: every run still gets a row
cmpData.index = [run("a", { rerun_of: "b" }), run("b", { rerun_of: "a" })];
groups = cmpGroups();
assert.strictEqual(groups.reduce((n, x) => n + x.members.length, 0), 2, "cycle runs not lost");

// --- date filter ----------------------------------------------------------
cmpData.index = [
  run("old", { finished_at: "2026-11-01T10:00:00" }),
  run("mid", { finished_at: "2026-12-01T10:00:00" }),
  run("new", { finished_at: "2027-01-15T10:00:00" }),
];
cmpFilter.from = "2026-11-15"; cmpFilter.to = "";
assert.deepStrictEqual(cmpData.index.filter(cmpRunMatches).map((r) => r.id), ["mid", "new"]);
cmpFilter.from = ""; cmpFilter.to = "2026-12-31";
assert.deepStrictEqual(cmpData.index.filter(cmpRunMatches).map((r) => r.id), ["old", "mid"], "to-only keeps everything up to the bound");
cmpFilter.from = "2026-11-15"; cmpFilter.to = "2026-12-31";
assert.deepStrictEqual(cmpData.index.filter(cmpRunMatches).map((r) => r.id), ["mid"]);

// --- model filter ---------------------------------------------------------
cmpFilter.from = ""; cmpFilter.to = "";
cmpData.index = [
  run("m-a", { tags: ["engine=vllm", "model=llama"] }),
  run("m-b", { tags: ["engine=sglang", "model=mistral", "model=phi"] }),
];
assert.ok(cmpData.index.every(cmpRunMatches), "empty model set = all pass");
cmpFilter.models = new Set(["mistral"]);
assert.deepStrictEqual(cmpData.index.filter(cmpRunMatches).map((r) => r.id), ["m-b"]);
cmpFilter.models = new Set(["llama", "phi"]);
assert.deepStrictEqual(cmpData.index.filter(cmpRunMatches).map((r) => r.id), ["m-a", "m-b"]);
assert.deepStrictEqual(runModels(cmpData.index[1]), ["mistral", "phi"], "runModels reads model= tags");

// --- 3D tab: engine/model filter on the run list ----------------------------
cmpData.index = [
  run("e1", { tags: ["engine=vllm", "model=llama"] }),
  run("e2", { tags: ["engine=sglang", "model=llama"] }),
];
els["#g3d-engine"].value = "vllm"; els["#g3d-model"].value = "";
assert.deepStrictEqual(cmpData.index.filter(g3dRunMatches).map((r) => r.id), ["e1"], "engine filter keeps matching runs");
els["#g3d-engine"].value = ""; els["#g3d-model"].value = "llama";
assert.deepStrictEqual(cmpData.index.filter(g3dRunMatches).map((r) => r.id), ["e1", "e2"], "model filter keeps runs carrying the model");
els["#g3d-model"].value = "mistral";
assert.deepStrictEqual(cmpData.index.filter(g3dRunMatches), [], "model absent from every run filters all out");
els["#g3d-model"].value = "";

// --- 3D tab: the date filter shares dateInRange with Compare ---------------
g3dFilter.from = "2026-12-02";
assert.deepStrictEqual(cmpData.index.filter(g3dRunMatches), [], "3D from bound past every run filters all out");
g3dFilter.from = ""; g3dFilter.to = "2026-12-01";
assert.deepStrictEqual(cmpData.index.filter(g3dRunMatches).map((r) => r.id), ["e1", "e2"], "3D to bound keeps runs up to the day");
g3dFilter.to = "";
assert.ok(dateInRange(run("z", { finished_at: "2026-12-20T10:30:00" }), "2026-12-20", "2026-12-20"), "same-day from/to keeps the run");
assert.strictEqual(dateInRange({ id: "z", tags: [] }, "2026-01-01", ""), false, "a run without timestamps fails a bounded filter");

// --- shared: warm-up / cache-probe run filters ------------------------------
cmpData.details.set("w1", { models_detail: [{ model: "m", cache_probe: [{ cold_ttft_s: 1 }] }] });
cmpData.details.set("w2", null);
const wOn = run("w1", { warmup: true }), wOff = run("w2", { warmup: false });
assert.ok(runPassesLoad(wOn, "any", "any"), "any/any keeps every run");
assert.strictEqual(runPassesLoad(wOff, "on", "any"), false, "warm-up on drops non-warm runs");
assert.strictEqual(runPassesLoad(wOn, "off", "any"), false, "warm-up off drops warm runs");
assert.ok(runPassesLoad(wOn, "any", "yes"), "probe yes keeps runs with probe data");
assert.strictEqual(runPassesLoad(wOff, "any", "yes"), false, "probe yes drops runs without probe data");
assert.ok(runPassesLoad(wOff, "any", "no"), "probe no keeps runs without probe data");
assert.strictEqual(runPassesLoad(wOn, "any", "no"), false, "probe no drops runs with probe data");

// --- shared: load-range slider bounds ---------------------------------------
assert.deepStrictEqual(loadRangeBounds(null, []),
  { concLo: 0, concHi: Infinity, ctxLo: -Infinity, ctxHi: Infinity }, "no sliders = unbounded");
assert.deepStrictEqual(loadRangeBounds({ conc: { get: () => [2, 4] }, ctx: { get: () => [0, 1] } }, [1024, 4096]),
  { concLo: 2, concHi: 4, ctxLo: 1024, ctxHi: 4096 }, "slider handles map indices to values");

// --- 3D tab: datapoints of several runs combine into one cell map -----------
// one grid cell per (context, concurrency); trailing numbers are batch values
const grid = (model, cells) => ({
  models_detail: [{
    model,
    contexts: cells.map(([ctx, conc, ...vals]) => ({
      context: ctx,
      levels: [{ concurrency: conc, batches: vals.map((v) => ({ requests: 10, output_tps: v })) }],
    })),
  }],
});
cmpData.details = new Map([
  ["r1", grid("llama", [[1024, 1, 10, 20], [1024, 2, 30], [4096, 1, 50]])],
  ["r2", grid("llama", [[1024, 1, 40], [4096, 2, 60]])],
  ["r3", grid("mistral", [[1024, 1, 999]])],
]);
let out = g3dCombine([{ id: "r1" }, { id: "r2" }], "output_tps", "llama");
assert.deepStrictEqual(out.cell.get("1024|1"), { y: 70 / 3, n: 3 }, "batches of both runs pool into one cell mean");
assert.strictEqual(out.cell.get("1024|2").y, 30);
assert.strictEqual(out.cell.get("4096|1").y, 50);
assert.strictEqual(out.cell.get("4096|2").y, 60);
assert.deepStrictEqual([...out.contrib].sort(), ["r1", "r2"]);
assert.deepStrictEqual(out.ctxs, [1024, 4096]);
assert.deepStrictEqual(out.concs, [1, 2]);
assert.strictEqual(out.firstModel, "llama");
// usedModel narrows to one model's detail entries only
out = g3dCombine([{ id: "r1" }, { id: "r3" }], "output_tps", "llama");
assert.deepStrictEqual(out.cell.get("1024|1"), { y: 15, n: 2 }, "other models' batches stay out");
assert.deepStrictEqual([...out.contrib], ["r1"]);
assert.deepStrictEqual([...out.modelsSeen], ["llama"], "usedModel sees only its model");
// empty usedModel = combine every model in the selection
out = g3dCombine([{ id: "r1" }, { id: "r3" }], "output_tps", "");
assert.deepStrictEqual(out.cell.get("1024|1"), { y: (10 + 20 + 999) / 3, n: 3 });
assert.deepStrictEqual([...out.modelsSeen].sort(), ["llama", "mistral"], "all models reported for the legend");
// invalid (measured-nothing) batches are not datapoints
cmpData.details.set("r4", { models_detail: [{ model: "llama", contexts: [{ context: 1024, levels: [{ concurrency: 1, batches: [{ requests: 10 }, { requests: 10, output_tps: 5 }] }] }] }] });
out = g3dCombine([{ id: "r4" }], "output_tps", "llama");
assert.deepStrictEqual(out.cell.get("1024|1"), { y: 5, n: 1 }, "invalid empty batch skipped, real one kept");
// legacy runs carry no grid and contribute nothing
cmpData.details.set("r5", null);
out = g3dCombine([{ id: "r5" }], "output_tps", "");
assert.strictEqual(out.gridSeen, false, "run without a grid report does not count as grid data");
assert.strictEqual(out.cell.size, 0);
// load-range bounds drop out-of-range cells before pooling
out = g3dCombine([{ id: "r1" }, { id: "r2" }], "output_tps", "llama",
  { concLo: 2, concHi: Infinity, ctxLo: -Infinity, ctxHi: Infinity });
assert.deepStrictEqual([...out.cell.keys()].sort(), ["1024|2", "4096|2"], "conc bound drops conc-1 cells");
assert.deepStrictEqual(out.concs, [2], "axes only carry in-range values");
out = g3dCombine([{ id: "r1" }, { id: "r2" }], "output_tps", "llama",
  { concLo: -Infinity, concHi: Infinity, ctxLo: -Infinity, ctxHi: 1024 });
assert.deepStrictEqual([...out.cell.keys()].sort(), ["1024|1", "1024|2"], "ctx bound drops 4096 cells");
assert.deepStrictEqual(out.ctxs, [1024]);

console.log("selfcheck: all asserts passed");