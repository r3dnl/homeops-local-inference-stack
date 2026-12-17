#!/usr/bin/env node
// Assert-based selfcheck for the compare-tab run list logic (no framework).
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

const cmpData = { index: [] };
const cmpFilter = { from: "", to: "", models: new Set() };
const harness = new Function("cmpData", "cmpFilter",
  extract("splitTags") + "\n" +
  extract("cmpRunMatches") + "\n" +
  extract("runModels") + "\n" +
  extract("cmpGroups") + "\n" +
  "return { splitTags, cmpRunMatches, runModels, cmpGroups };");
const { cmpRunMatches, runModels, cmpGroups } = harness(cmpData, cmpFilter);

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

console.log("selfcheck: all asserts passed");