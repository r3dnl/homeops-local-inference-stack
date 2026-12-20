// Bench GUI — talks to the headless bench API through the same origin
// (nginx proxies /bench /runs /status /config /metrics to the backend).
// Vanilla JS; the only vendored dependency is noUiSlider (MIT, vendor/).

const $ = (s) => document.querySelector(s);
const KEY_STORE = "bench_api_key";
const MODEL_STORE = "bench_models_sel";
// context enum: 2^10 .. 2^20 tokens
const CONTEXTS = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];
let cfg = null;

const esc = (s) => String(s == null || s === "" ? "—" : s)
  .replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = (v, d = 1) => (v == null || Number.isNaN(+v) ? "-" : (+v).toFixed(d));
const fmtCtx = (n) => (n >= 1048576 ? n / 1048576 + "M" : n >= 1024 ? n / 1024 + "K" : String(n));
// A batch that measured nothing: the engine returned empty SSE streams and
// the old suite recorded them as zero-value "successes" (failed stays 0,
// every metric cell 0/absent). Flag as invalid instead of rendering 0.0 as
// a measurement. All-failed batches are NOT invalid — the Fail column
// already reports them honestly.
const invalidBatch = (b) => !!b && b.requests > 0 && (b.failed ?? 0) < b.requests
  && !b.output_tps && !b.ttft_p50_s && !b.e2e_p50_s && !b.decode_tps_mean;

function api(path, opts = {}) {
  const key = localStorage.getItem(KEY_STORE) || "";
  const headers = Object.assign({ "content-type": "application/json" }, opts.headers || {});
  if (key) headers["authorization"] = "Bearer " + key;
  return fetch(path, Object.assign({}, opts, { headers })).then((r) => {
    if (r.status === 401) { showAuth(); throw new Error("unauthorized"); }
    if (!r.ok) return r.json().then((b) => { throw new Error(b.detail || ("HTTP " + r.status)); });
    return r.status === 204 ? null : r.json();
  });
}

function showAuth() { $("#auth").hidden = false; $("#keyed").hidden = false; }

$("#auth").addEventListener("submit", (e) => {
  e.preventDefault();
  localStorage.setItem(KEY_STORE, $("#key").value.trim());
  $("#auth").hidden = true;
  boot();
});

// ---------- header state ----------
$("#host").textContent = location.host;

let pollTimer = null;
async function pollStatus() {
  try {
    const s = await api("status");
    const el = $("#state");
    if (s.active) {
      el.dataset.s = "running";
      el.textContent = "Running " + s.active.id;
    } else {
      el.dataset.s = "idle";
      el.textContent = s.selected_run ? "Idle · " + s.runs_total + " run(s) this session" : "Idle";
    }
  } catch {
    const el = $("#state");
    el.dataset.s = "offline";
    el.textContent = "Offline";
  }
}

// ---------- tabs ----------
$("#tabs").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-t]");
  if (!b) return;
  for (const t of document.querySelectorAll("#tabs button")) t.setAttribute("aria-selected", String(t === b));
  $("#p-run").hidden = b.dataset.t !== "run";
  $("#p-results").hidden = b.dataset.t !== "results";
  $("#p-compare").hidden = b.dataset.t !== "compare";
  $("#p-surface").hidden = b.dataset.t !== "surface";
  $("#p-timeline").hidden = b.dataset.t !== "timeline";
  if (b.dataset.t === "results") loadResults();
  if (b.dataset.t === "compare") loadCompare();
  if (b.dataset.t === "surface") loadSurface();
  if (b.dataset.t === "timeline") loadTimeline();
});

// ---------- run form ----------
let concSlider = null, runsSlider = null, syncConc = null, syncRuns = null;

const selectedModels = () =>
  [...document.querySelectorAll("#model-checks input:checked")].map((i) => i.value);

// projected requests = models x contexts x sum(levels) x (runs + warmup)
function projectedWorkload() {
  if (!concSlider || !runsSlider) return 0;
  const [lo, hi] = concSlider.get().map(Number);
  const runs = Number(runsSlider.get());
  const warm = $('[name="warmup"]').checked ? 1 : 0;
  const nCtx = document.querySelectorAll("#ctx-checks input:checked").length;
  const nMod = selectedModels().length || (cfg?.models?.length || 1);
  let sum = 0;
  for (let l = lo; l <= hi; l++) sum += l;
  return nMod * nCtx * sum * (runs + warm);
}

// tags exactly as the submit handler assembles them (freeform + topology + model=)
function runTags(models) {
  const tags = ($('[name="tags"]').value || "").split(",").map((s) => s.trim()).filter(Boolean);
  const t = cfg?.topology || {};
  if (t.engine) tags.push("engine=" + t.engine);
  if (t.hostname) tags.push("hostname=" + t.hostname);
  if (t.os) tags.push("os=" + t.os);
  if (t.gpu) tags.push("gpu=" + t.gpu);
  for (const m of models) tags.push("model=" + m);
  return tags;
}

// mirrors BenchService.start() in server.py: env-prefixed suite invocation
function refreshCmdPreview() {
  const el = $("#cmd-preview");
  if (!el || !concSlider || !runsSlider) return;
  const [lo, hi] = concSlider.get().map(Number);
  const levels = [];
  for (let l = lo; l <= hi; l++) levels.push(l);
  const contexts = [...document.querySelectorAll("#ctx-checks input:checked")].map((i) => +i.value);
  const models = selectedModels();
  const parts = [
    "BENCH_LEVELS=" + levels.join(","),
    "BENCH_CONTEXTS=" + contexts.join(","),
    "BENCH_RUNS=" + Number(runsSlider.get()),
    "BENCH_WARMUP=" + ($('[name="warmup"]').checked ? 1 : 0),
    "BENCH_CACHE_PROBE=" + ($('[name="cache_probe"]').checked ? 1 : 0),
  ];
  if (models.length) parts.push("BENCH_MODEL=" + models.join(","));
  const tags = runTags(models);
  if (tags.length) parts.push("BENCH_TAGS=" + tags.join(","));
  el.textContent = parts.join(" \\\n") + " \\\n" + "python benchmarks/parallel_bench.py";
}

function refreshProjection() {
  refreshCmdPreview();
  const n = projectedWorkload();
  $("#projected").textContent = n ? "projected ≈ " + n.toLocaleString() + " requests" : "";
  const wm = cfg?.watermark;
  const warn = $("#watermark-warn");
  warn.hidden = !(wm && n > wm);
  if (!warn.hidden) {
    warn.textContent = "over the " + wm.toLocaleString() +
      "-request watermark (BENCH_WORKLOAD_WATERMARK) — expect a long run";
  }
}

function buildRunForm() {
  const d = cfg?.defaults || {};
  const maxLevels = cfg?.max_levels || 16;

  // concurrency: dual-handle min..max grid, step 1
  if (!concSlider) {
    const def = (d.levels || []).map(Number).filter((n) => n >= 1 && n <= maxLevels);
    concSlider = noUiSlider.create($("#conc-slider"), {
      start: def.length ? [Math.min(...def), Math.max(...def)] : [1, Math.min(16, maxLevels)],
      connect: true, step: 1, range: { min: 1, max: maxLevels },
    });
    syncConc = () => {
      const [a, b] = concSlider.get().map(Number);
      $("#conc-val").textContent = a === b ? String(a) : a + "–" + b;
      refreshProjection();
    };
    for (const ev of ["slide", "set", "change"]) concSlider.on(ev, syncConc);
  }
  // runs: single-handle 1..8, step 1
  if (!runsSlider) {
    runsSlider = noUiSlider.create($("#runs-slider"), {
      start: Math.min(8, Math.max(1, Number(d.runs) || 3)),
      connect: true, step: 1, range: { min: 1, max: 8 },
    });
    syncRuns = () => {
      $("#runs-val").textContent = String(Number(runsSlider.get()));
      refreshProjection();
    };
    for (const ev of ["slide", "set", "change"]) runsSlider.on(ev, syncRuns);
  }
  syncConc(); syncRuns();

  // context checkboxes, pre-checked from the server defaults
  const ctxWrap = $("#ctx-checks");
  ctxWrap.innerHTML = "";
  const defCtx = new Set((d.contexts || []).map(Number));
  for (const c of CONTEXTS) {
    const l = document.createElement("label");
    l.className = "check";
    const i = document.createElement("input");
    i.type = "checkbox"; i.value = c;
    i.checked = defCtx.has(c);
    i.addEventListener("change", refreshProjection);
    l.append(i, document.createTextNode(fmtCtx(c)));
    ctxWrap.appendChild(l);
  }

  // model multi-select: all on by default, last selection remembered
  const modWrap = $("#model-checks");
  modWrap.innerHTML = "";
  const models = cfg?.models || [];
  if (!models.length) {
    modWrap.innerHTML = '<span class="dim">engine offline — no model list; a run will auto-detect models</span>';
  } else {
    let saved = null;
    try { saved = JSON.parse(localStorage.getItem(MODEL_STORE)); } catch { /* ignore */ }
    const on = new Set(Array.isArray(saved) ? saved : models);
    for (const m of models) {
      const l = document.createElement("label");
      l.className = "check";
      const i = document.createElement("input");
      i.type = "checkbox"; i.value = m;
      i.checked = on.has(m);
      i.addEventListener("change", () => {
        localStorage.setItem(MODEL_STORE, JSON.stringify(selectedModels()));
        refreshProjection();
      });
      l.append(i, document.createTextNode(m));
      modWrap.appendChild(l);
    }
  }

  // fixed topology chips (read-only; injected as tags on submit)
  const t = cfg?.topology || {};
  const chipWrap = $("#topo-chips");
  chipWrap.innerHTML = "";
  for (const [k, v] of [["hostname", t.hostname], ["os", t.os], ["gpu", t.gpu], ["engine", t.engine]]) {
    if (!v) continue;
    const s = document.createElement("span");
    s.className = "chip";
    s.textContent = k + "=" + v;
    chipWrap.appendChild(s);
  }

  refreshProjection();
}

$('[name="warmup"]').addEventListener("change", refreshProjection);
$('[name="cache_probe"]').addEventListener("change", refreshCmdPreview);
$('[name="tags"]').addEventListener("input", refreshCmdPreview);

$("#start").addEventListener("submit", (e) => {
  e.preventDefault();
  const msg = $("#msg");
  msg.className = "msg";
  if (!concSlider) { msg.textContent = "config not loaded yet — try again"; msg.classList.add("err"); return; }
  const [lo, hi] = concSlider.get().map(Number);
  const levels = [];
  for (let l = lo; l <= hi; l++) levels.push(l);
  const contexts = [...e.target.querySelectorAll("#ctx-checks input:checked")].map((i) => +i.value);
  const models = selectedModels();
  const tags = runTags(models);
  const body = {
    levels, contexts,
    runs: Number(runsSlider.get()),
    warmup: e.target.elements.warmup.checked,
    cache_probe: e.target.elements.cache_probe.checked,
    models: models.length ? models : null,
    tags,
  };
  api("bench", { method: "POST", body: JSON.stringify(body) })
    .then((r) => {
      msg.textContent = "Started " + r.id + " — watch the Results tab.";
      msg.classList.add("ok");
      pollStatus();
    })
    .catch((err) => { msg.textContent = err.message; msg.classList.add("err"); });
});

// ---------- results list ----------
function splitTags(tags) {
  const known = { engine: "", hostname: "", os: "", gpu: "" };
  const models = [];
  const other = [];
  for (const t of tags || []) {
    const i = t.indexOf("=");
    const k = i > 0 ? t.slice(0, i) : "";
    const v = i > 0 ? t.slice(i + 1) : t;
    if (k === "model") models.push(v);
    else if (k in known) known[k] = v;
    else other.push(t);
  }
  return { known, models, other };
}

function stateOf(r) {
  const s = String(r.state || "").toLowerCase();
  if (s.startsWith("done")) return { label: "done", cls: "state-done" };
  if (s.startsWith("fail")) return { label: "error", cls: "state-failed" };
  if (s.startsWith("run") || s.startsWith("start")) return { label: "in progress", cls: "state-running" };
  return { label: r.state || "—", cls: "" };
}

const dateOf = (r) => {
  const d = r.finished_at || r.started_at || "";
  return d ? d.replace("T", " ").replace("_", " ").slice(0, 16) : r.id;
};

// last /runs payload — showDetail merges a rerun combination from it
// without re-fetching the list
let resultsRuns = [];

async function loadResults() {
  const msg = $("#results-msg");
  try {
    // newest first (the server sorts the index newest-first)
    const runs = await api("runs");
    resultsRuns = runs;
    const tb = $("#results-table tbody");
    tb.innerHTML = "";
    if (!runs.length) { msg.textContent = "No stored runs yet."; return; }
    msg.textContent = "";
    // nest reruns under their source run: a rerun combination is the root
    // plus all its transitive descendants (orphans whose source is gone
    // render as roots); children stay newest-first
    const byId = new Map(runs.map((r) => [r.id, r]));
    const parentOf = (r) =>
      (r.rerun_of && byId.has(r.rerun_of) && r.rerun_of !== r.id ? r.rerun_of : null);
    const kids = new Map();
    for (const r of runs) {
      const p = parentOf(r);
      if (p) { if (!kids.has(p)) kids.set(p, []); kids.get(p).push(r); }
    }
    const flat = [];
    (function walk(list, depth) {
      for (const r of list) {
        flat.push([r, depth]);
        walk(kids.get(r.id) || [], depth + 1);
      }
    })(runs.filter((r) => !parentOf(r)), 0);
    for (const [r, depth] of flat) {
      const { known, models, other } = splitTags(r.tags);
      const st = stateOf(r);
      // Failed column: records still missing in this run's dataset — own
      // failures minus what a descendant rerun/fix already repaired — plus
      // the planned timed slots no report in the grid ever measured
      const own = r.failed_requests || 0;
      const open = r.failed_open == null ? own : r.failed_open;
      const missing = r.missing_datapoints || 0;
      const bits = [];
      if (open > 0) bits.push(open + " failed");
      if (missing > 0) bits.push(missing + " missing");
      const tip = bits.length
        ? ' title="' + esc(bits.join(", ")) + '"'
        : own > 0
          ? ' title="all ' + own + " failed request" + (own === 1 ? "" : "s") + ' repaired by reruns"'
          : "";
      const tr = document.createElement("tr");
      tr.innerHTML =
        '<td style="padding-left:' + (8 + depth * 20) + 'px">' + (depth ? "└ " : "") + esc(dateOf(r)) + "</td>" +
        '<td class="' + st.cls + '">' + esc(st.label) + "</td>" +
        '<td class="' + (open > 0 ? "state-failed" : "") + '"' + tip + ">" +
          (open > 0 || missing > 0
            ? esc(bits.join(" · ")) +
              ' <button type="button" class="btn ghost sm" data-fix="' + esc(r.id) + '">fix</button>'
            : own > 0 ? "—" : "") + "</td>" +
        "<td>" + esc(r.datapoints) + "</td>" +
        "<td>" + esc(known.engine) + "</td>" +
        "<td>" + esc((r.models && r.models.length ? r.models : models).join(", ")) + "</td>" +
        "<td>" + esc((r.contexts || []).map(fmtCtx).join(", ")) + "</td>" +
        "<td>" + esc((r.levels || []).join(", ")) + "</td>" +
        "<td>" + esc(r.warmup == null ? "" : r.warmup ? "on" : "off") + "</td>" +
        "<td>" + esc(known.hostname) + "</td>" +
        "<td>" + esc(known.os) + "</td>" +
        "<td>" + esc(known.gpu) + "</td>" +
        "<td>" + esc(other.join(", ")) + "</td>";
      tr.addEventListener("click", () => showDetail(r.id, tr));
      const fb = tr.querySelector("[data-fix]");
      if (fb) fb.addEventListener("click", (e) => { e.stopPropagation(); fixRun(r.id, fb); });
      tb.appendChild(tr);
    }
  } catch (err) {
    if (err.message !== "unauthorized") { msg.textContent = err.message; msg.classList.add("err"); }
  }
}

$("#refresh").addEventListener("click", loadResults);

// complete a stored run: fire its missing datapoints + re-fire its open
// failures; the merged report lands as a new indexed run tagged "fix HH:MM"
async function fixRun(id, btn) {
  const msg = $("#results-msg");
  msg.classList.remove("err", "ok");
  btn.disabled = true;
  try {
    await api("runs/" + encodeURIComponent(id) + "/fix", { method: "POST" });
    msg.textContent = "Fix of " + id + " started — it shows up as a new run when it finishes.";
    msg.classList.add("ok");
    pollStatus();
  } catch (err) {
    msg.textContent = err.message;
    msg.classList.add("err");
    btn.disabled = false;
  }
}

// ---------- run detail (report metrics) ----------
function table(cols, rows) {
  const t = document.createElement("table");
  t.innerHTML = "<thead><tr>" + cols.map((c) => "<th>" + esc(c) + "</th>").join("") + "</tr></thead><tbody>" +
    rows.map((r) => "<tr>" + r.map((c) => "<td>" + esc(c) + "</td>").join("") + "</tr>").join("") + "</tbody>";
  return t;
}

// a batch summary counts as measured when it carries real metrics and at
// least one successful request — carried-over garbage and all-failed
// batches do not
const batchMeasured = (b) =>
  !!b && !invalidBatch(b) && (b.failed ?? 0) < (b.requests ?? 0);

// the rerun combination containing id: root source run + every transitive
// descendant rerun, oldest first (a run whose source is gone groups alone)
function groupOf(id) {
  const byId = new Map(resultsRuns.map((r) => [r.id, r]));
  let root = byId.get(id);
  const up = new Set([id]);
  while (root && root.rerun_of && byId.has(root.rerun_of) && !up.has(root.rerun_of)) {
    up.add(root.rerun_of);
    root = byId.get(root.rerun_of);
  }
  const out = [];
  const seen = new Set();
  const stack = [root ? root.id : id];
  while (stack.length) {
    const s = stack.pop();
    if (seen.has(s)) continue;
    seen.add(s);
    if (byId.has(s)) out.push(byId.get(s));
    for (const k of resultsRuns) if (k.rerun_of === s && !seen.has(k.id)) stack.push(k.id);
  }
  return out.sort((a, b) => (a.finished_ts || 0) - (b.finished_ts || 0));
}

async function showDetail(id, tr) {
  for (const x of document.querySelectorAll("#results-table tbody tr")) x.classList.remove("sel");
  if (tr) tr.classList.add("sel");
  const d = $("#detail");
  d.hidden = false;
  d.innerHTML = "<p class='meta'>Loading…</p>";
  const members = groupOf(id);
  let datas;
  try {
    datas = await Promise.all(
      (members.length ? members : [{ id }]).map((m) => api("runs/" + encodeURIComponent(m.id))));
  } catch (err) {
    d.innerHTML = "<p class='meta'>" + esc(err.message) + "</p>";
    return;
  }
  const data = datas.find((x) => (x.entry || {}).id === id) || datas[0];
  const e = data.entry || {};
  const rep = data.report;
  d.innerHTML = "";
  const h = document.createElement("h3");
  h.textContent = e.id + (e.tags && e.tags.length ? " · " + e.tags.join(", ") : "");
  d.appendChild(h);
  const meta = document.createElement("p");
  meta.className = "meta";
  meta.textContent = `state: ${e.state || "-"}   started: ${e.started_at || "-"}   finished: ${e.finished_at || "-"}   exit: ${e.exit_code ?? "-"}   report: ${e.report_file || "-"}`;
  d.appendChild(meta);
  if (!rep) {
    d.appendChild(Object.assign(document.createElement("p"), { className: "meta", textContent: "No report JSON stored for this run." }));
    return;
  }
  if (rep.rerun_of) {
    // a rerun/fix copies a source report — say what changed, the full grid
    // otherwise looks like a fresh run
    const fs = rep.fix_stats;
    if (fs) {
      d.appendChild(Object.assign(document.createElement("p"), { className: "meta",
        textContent: `Fix of ${rep.rerun_of}: re-fired ${fs.repaired_records} invalid record(s) in place (${fs.repaired_ok} ok now), fired ${fs.fired_slots} missing batch slot(s) fresh (✚, ${fs.fired_requests} request(s)); every other number is carried over from the base run.` }));
    } else {
      const n = (rep.requests || []).filter((r) => r.rerun).length;
      d.appendChild(Object.assign(document.createElement("p"), { className: "meta",
        textContent: `Rerun of ${rep.rerun_of}: only the ${n} failed request${n === 1 ? "" : "s"} were re-fired; every other number is carried over from the source run.` }));
    }
  }

  // combination view: merge every member report slot by slot — a measured
  // batch beats a carried-over garbage/all-failed one from any member;
  // among measured batches the newest rerun wins
  let shown = rep;
  if (datas.length > 1 && Array.isArray(rep.models_detail)) {
    const reports = datas.map((x) => x.report);
    const base = reports.find((r) => r && Array.isArray(r.models_detail));
    if (base) {
      const merged = JSON.parse(JSON.stringify(base.models_detail));
      const slotKey = (m, c, l, bi) => m.model + "|" + c.context + "|" + l.concurrency + "|" + bi;
      const findBatch = (r, key) => {
        const [model, ctx, conc, bi] = key.split("|");
        for (const m of r.models_detail || []) if (String(m.model) === model)
          for (const c of m.contexts || []) if (String(c.context) === ctx)
            for (const l of c.levels || []) if (String(l.concurrency) === conc)
              return (l.batches || [])[+bi];
        return null;
      };
      const findBatches = (r, model, ctx, conc) => {
        for (const m of r.models_detail || []) if (String(m.model) === String(model))
          for (const c of m.contexts || []) if (String(c.context) === String(ctx))
            for (const l of c.levels || []) if (String(l.concurrency) === String(conc))
              return l.batches || [];
        return [];
      };
      for (const m of merged) for (const c of m.contexts || []) for (const l of c.levels || []) {
        // union of batch indices across members — a fix descendant fires
        // slots its base never reached, extending the summary list
        let nB = (l.batches || []).length;
        for (const r of reports)
          nB = Math.max(nB, findBatches(r, m.model, c.context, l.concurrency).length);
        for (let bi = 0; bi < nB; bi++) {
          const key = slotKey(m, c, l, bi);
          let pick = findBatch(base, key);
          for (const r of reports) {   // oldest → newest: a measured batch
            if (r && r !== base) {     // beats a carried-over garbage one
              const cand = findBatch(r, key);
              if (cand != null && batchMeasured(cand)) pick = cand;
            }
          }
          if (pick == null) for (const r of reports) {   // unmeasured fallback
            const cand = findBatch(r, key);
            if (cand != null) { pick = cand; break; }
          }
          if (pick != null) l.batches[bi] = pick;
        }
      }
      shown = Object.assign({}, rep, { models_detail: merged });
      d.appendChild(Object.assign(document.createElement("p"), { className: "meta",
        textContent: "Combination of " + datas.length + " runs merged: ↻ marks batches a rerun repaired, ✚ batches a fix fired, ⚠ invalid = still missing." }));
    }
  }

  if (Array.isArray(shown.models_detail)) {
    // unified grid report: one collapsible section per model, first expanded
    shown.models_detail.forEach((m, i) => {
      const head = document.createElement("h3");
      head.className = "model-toggle" + (i ? " collapsed" : "");
      head.textContent = "Model: " + m.model;
      const body = document.createElement("div");
      body.className = "model-body";
      if (i) body.hidden = true;
      head.addEventListener("click", () => {
        body.hidden = !body.hidden;
        head.classList.toggle("collapsed", body.hidden);
      });
      const rows = [];
      for (const c of m.contexts || []) {
        for (const l of c.levels || []) {
          (l.batches || []).forEach((b, bi) => {
            const inv = invalidBatch(b);
            const v = (x, dp = 1) => (inv ? "" : fmt(x, dp));
            rows.push([
              fmtCtx(c.context), l.concurrency,
              (bi === 0 ? "warm" : "run " + bi) + (inv ? " ⚠ invalid" : "") +
                (b.rerun ? " ↻" + b.rerun : "") + (b.fix ? " ✚" : ""),
              fmt(b.wall_s), b.requests, b.failed ?? 0,
              v(b.output_tps), v(b.total_tps), v(b.req_s, 2),
              v(b.ttft_p50_s, 2), v(b.e2e_p50_s, 2),
              v(b.decode_tps_mean), v(b.eff_concurrency, 2)]);
          });
        }
      }
      body.appendChild(table(
        ["Ctx", "Conc", "Batch", "Wall s", "Req", "Fail", "Out t/s", "Tot t/s", "Req/s", "TTFT p50", "E2E p50", "Dec t/s", "Eff conc"],
        rows));
      if (Array.isArray(m.cache_probe) && m.cache_probe.length) {
        const cap = document.createElement("p");
        cap.className = "meta";
        cap.textContent = "cache probe (cold vs. warm prefix at concurrency 1):";
        body.appendChild(cap);
        body.appendChild(table(
          ["Ctx", "Cold TTFT s", "Hit TTFT s", "Speedup"],
          m.cache_probe.map((p) => [fmtCtx(p.context), fmt(p.cold_ttft_s, 3), fmt(p.hit_ttft_s, 3),
            p.error || (p.speedup != null ? fmt(p.speedup, 2) + "×" : "")])));
      }
      d.appendChild(head);
      d.appendChild(body);
    });
  } else if (Array.isArray(shown.runs)) {
    // legacy context-suite report: one row per timed run
    d.appendChild(table(
      ["Size", "Prompt", "Compl.", "TTFT s", "Prefill t/s", "Decode t/s", "E2E s", "Cached", "Note"],
      shown.runs.map((r) => [r.size_label, r.prompt_tokens ?? "-", r.completion_tokens ?? "-",
        fmt(r.ttft_s, 2), fmt(r.prefill_tps), fmt(r.decode_tps), fmt(r.e2e_s),
        r.cached ? "yes" : "", r.note || ""])));
  } else {
    d.appendChild(Object.assign(document.createElement("p"), { className: "meta", textContent: JSON.stringify(shown, null, 2).slice(0, 4000) }));
  }
  if (shown.notes) d.appendChild(Object.assign(document.createElement("p"), { className: "meta", textContent: shown.notes }));
}

// ---------- compare ----------
// [value, label, definition] — the definition shows next to the metric select
const CMP_METRICS = [
  ["output_tps", "Output t/s", "completion tokens ÷ batch wall time — whole-batch throughput (all concurrent streams combined)"],
  ["total_tps", "Total t/s", "(prompt + completion) tokens ÷ batch wall time — whole-batch throughput"],
  ["req_s", "Req/s", "completed requests ÷ batch wall time — whole-batch rate"],
  ["ttft_p50_s", "TTFT p50 (s)", "median time-to-first-token across the batch's requests"],
  ["e2e_p50_s", "E2E p50 (s)", "median end-to-end latency across the batch's requests"],
  ["decode_tps_mean", "Decode t/s", "mean of each request's own decode speed (per agent)"],
  ["prefill_tps_mean", "Prefill t/s", "mean of each request's prompt-processing speed (prompt tokens ÷ time-to-first-token, per agent)"],
  ["eff_concurrency", "Eff. concurrency", "mean number of requests in flight during the batch"],
  ["wall_s", "Wall (s)", "wall time of one batch of concurrent requests"],
  ["failed", "Failed requests", "requests that failed in the batch"],
];

function syncMetricDefs() {
  const def = (v) => (CMP_METRICS.find(([m]) => m === v) || [])[2] || "";
  $("#cmp-metric-def").textContent = def($("#cmp-metric").value);
  $("#g3d-metric-def").textContent = def($("#g3d-metric").value);
}
// Tableau-10 style: hues far apart so model base colors stay distinct even
// when run-shading lightens them (old red/orange and yellow/green pairs collided)
const CMP_COLORS = ["#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#B07AA1", "#76B7B2", "#EDC949", "#FF9DA9", "#8CD17D", "#BAB0AC"];
let cmpData = null;           // {index: run[], details: Map<id, report|null>}
let cmpSliders = null;        // {conc, ctx|null}
let cmpCtxValues = [];        // sorted observed contexts
let cmpSelected = new Set();  // selected run ids
const cmpFilter = { from: "", to: "", models: new Set() }; // date range + model multi-select

$("#cmp-metric").innerHTML = CMP_METRICS.map(([v, l]) => `<option value="${v}">${esc(l)}</option>`).join("");

// combo-level prefill mean, derived from persisted per-request values so the
// metric renders on runs recorded before the field existed
function injectPrefill(rep) {
  if (!rep || !Array.isArray(rep.models_detail) || !Array.isArray(rep.requests)) return;
  const sums = new Map();
  for (const r of rep.requests) {
    if (r.role !== "timed" || r.error || !(r.prefill_tps > 0)) continue;
    const k = `${r.model}|${+r.context}|${+r.level}`;
    const s = sums.get(k) || [0, 0];
    s[0] += r.prefill_tps; s[1]++;
    sums.set(k, s);
  }
  for (const m of rep.models_detail) for (const c of m.contexts || []) for (const l of c.levels || []) {
    const s = sums.get(`${m.model}|${+c.context}|${+l.concurrency}`);
    if (!s || !s[1]) continue;
    const avg = s[0] / s[1];
    for (const b of l.batches || []) if (b.prefill_tps_mean == null) b.prefill_tps_mean = avg;
  }
}

// fetch run index + every missing report detail (shared by Compare and 3D)
async function ensureCmpData() {
  const index = await api("runs");
  if (!cmpData) {
    cmpData = { index, details: new Map() };
    // default: only the latest run selected (server sorts index newest-first)
    cmpSelected = new Set(index.length ? [index[0].id] : []);
  } else {
    // re-fetch the index on every open so runs that finished since the
    // last visit show up; details are stable per run id, fetch only new
    const known = new Set(cmpData.index.map((r) => r.id));
    cmpData.index = index;
    for (const r of index) if (!known.has(r.id)) cmpSelected.add(r.id);
  }
  const missing = cmpData.index.filter((r) => !cmpData.details.has(r.id));
  await Promise.all(missing.map(async (r) => {
    try {
      const rep = (await api("runs/" + encodeURIComponent(r.id))).report || null;
      injectPrefill(rep);
      cmpData.details.set(r.id, rep);
    } catch { cmpData.details.set(r.id, null); }
  }));
}

async function loadCompare() {
  const msg = $("#cmp-msg");
  msg.textContent = ""; msg.className = "msg";
  try {
    if (!cmpData) msg.textContent = "Loading…";
    await ensureCmpData();
    msg.textContent = "";
    cmpBuildSliders();
    cmpRender();
  } catch (err) {
    if (err.message !== "unauthorized") { msg.textContent = err.message; msg.classList.add("err"); }
  }
}

// warm-up / cache-probe run filters, shared by the Compare and 3D tabs
function runPassesLoad(r, wu, pb) {
  if (wu === "on" && !r.warmup) return false;
  if (wu === "off" && r.warmup) return false;
  if (pb !== "any") {
    const rep = cmpData.details.get(r.id);
    const has = !!(rep && Array.isArray(rep.models_detail)
      && rep.models_detail.some((m) => Array.isArray(m.cache_probe) && m.cache_probe.length));
    if ((pb === "yes") !== has) return false;
  }
  return true;
}
function cmpRunPasses(r) { return runPassesLoad(r, $("#cmp-warmup").value, $("#cmp-probe-f").value); }

// date-range part of the run filters, shared by the Compare and 3D tabs
function dateInRange(r, from, to) {
  const d = (r.finished_at || r.started_at || "").slice(0, 10);
  if (from && (!d || d < from)) return false;
  if (to && (!d || d > to)) return false;
  return true;
}

// date + model filters narrow the run selection list (empty model set = all)
function cmpRunMatches(r) {
  if (!dateInRange(r, cmpFilter.from, cmpFilter.to)) return false;
  if (cmpFilter.models.size) {
    const { models } = splitTags(r.tags);
    const ms = r.models && r.models.length ? r.models : models;
    if (!ms.some((m) => cmpFilter.models.has(m))) return false;
  }
  return true;
}

// rerun groups: root run + all transitive descendants, newest member first
// (same nesting the results tab shows, flattened to one selectable row)
function cmpGroups() {
  const byId = new Map(cmpData.index.map((r) => [r.id, r]));
  const parentOf = (r) =>
    (r.rerun_of && byId.has(r.rerun_of) && r.rerun_of !== r.id ? r.rerun_of : null);
  const kids = new Map();
  for (const r of cmpData.index) {
    const p = parentOf(r);
    if (p) { if (!kids.has(p)) kids.set(p, []); kids.get(p).push(r); }
  }
  const groups = [], done = new Set();
  for (const root of cmpData.index) {
    if (parentOf(root) || done.has(root.id)) continue;
    const members = [], stack = [root];
    while (stack.length) {
      const r = stack.pop();
      if (done.has(r.id)) continue;
      done.add(r.id);
      members.push(r);
      for (const k of kids.get(r.id) || []) stack.push(k);
    }
    members.sort((a, b) => (b.finished_ts || 0) - (a.finished_ts || 0));
    groups.push({ root, members });
  }
  // safety net: runs left over (e.g. a rerun_of cycle) still get a row
  for (const r of cmpData.index) if (!done.has(r.id)) groups.push({ root: r, members: [r] });
  return groups;
}

const runModels = (r) => {
  const { models } = splitTags(r.tags);
  return r.models && r.models.length ? r.models : models;
};

let cmpModelKey = "";
function cmpRenderModelFilter() {
  const host = $("#cmp-model-f");
  const models = [...new Set(cmpData.index.flatMap(runModels))].sort();
  const key = models.join(",");
  if (key === cmpModelKey) return; // don't rebuild chips on every toggle
  cmpModelKey = key;
  host.hidden = models.length < 2;
  host.innerHTML = "";
  for (const m of models) {
    const l = document.createElement("label");
    l.className = "check";
    const i = document.createElement("input");
    i.type = "checkbox"; i.value = m; i.checked = cmpFilter.models.has(m);
    i.addEventListener("change", () => {
      if (i.checked) cmpFilter.models.add(m); else cmpFilter.models.delete(m);
      cmpRender();
    });
    l.append(i, document.createTextNode(m));
    host.appendChild(l);
  }
}

// one row per rerun group; ticking a group includes every member run —
// the run-table renderer shared by the Compare and 3D tabs
function renderRunTable(tb, groups, selected, rowOk, onToggle) {
  tb.innerHTML = "";
  if (!groups.length) {
    tb.innerHTML = '<tr><td colspan="8" class="dim">' +
      (cmpData.index.length ? "No runs match the filters." : "No stored runs yet.") + "</td></tr>";
    return;
  }
  for (const g of groups) {
    const newest = g.members[0];
    const { known } = splitTags(newest.tags);
    const st = stateOf(newest);
    const rowPass = g.members.some(rowOk);
    const selCount = g.members.filter((r) => selected.has(r.id)).length;
    const tr = document.createElement("tr");
    if (!rowPass) tr.classList.add("dim-row");
    tr.title = st.label + (rowPass ? "" : " (filtered out)");
    tr.innerHTML =
      '<td class="cmp-pick"><input type="checkbox" aria-label="select ' + esc(dateOf(newest)) + '"></td>' +
      "<td>" + esc(dateOf(newest)) +
        (g.members.length > 1 ? ' <span class="u">combined ×' + g.members.length + "</span>" : "") + "</td>" +
      '<td class="' + st.cls + '">' + esc(st.label) + "</td>" +
      "<td>" + esc(known.engine || "—") + "</td>" +
      "<td>" + esc([...new Set(g.members.flatMap(runModels))].join(", ") || "—") + "</td>" +
      "<td>" + esc([...new Set(g.members.flatMap((r) => r.contexts || []))].map(fmtCtx).join(", ") || "—") + "</td>" +
      "<td>" + esc([...new Set(g.members.flatMap((r) => r.levels || []))].join(", ") || "—") + "</td>" +
      "<td>" + esc(newest.warmup == null ? "—" : newest.warmup ? "on" : "off") + "</td>";
    const cb = tr.querySelector("input");
    cb.checked = selCount === g.members.length;
    cb.indeterminate = selCount > 0 && selCount < g.members.length;
    cb.addEventListener("change", () => onToggle(g, cb.checked));
    tr.addEventListener("click", (e) => { if (e.target !== cb) cb.click(); });
    tb.appendChild(tr);
  }
}

function cmpRenderRunList() {
  renderRunTable($("#cmp-runs-table tbody"),
    cmpGroups().filter((g) => g.members.some(cmpRunMatches)),
    cmpSelected,
    (r) => cmpRunPasses(r) && cmpRunMatches(r),
    (g, on) => {
      for (const m of g.members) { if (on) cmpSelected.add(m.id); else cmpSelected.delete(m.id); }
      cmpRender();
    });
}

// conc + ctx range sliders over the run index — the Load-ranges fields shared
// by both tabs. prev = handles from an earlier build (destroyed); onSlide
// re-renders the chart. Initializes the value labels but does not render —
// the caller renders right after assigning its slider handles.
function buildLoadSliders(ids, prev, onSlide) {
  const levels = [], ctxs = new Set();
  for (const r of cmpData.index) {
    for (const l of r.levels || []) levels.push(+l);
    for (const c of r.contexts || []) ctxs.add(+c);
  }
  const ctxValues = [...ctxs].sort((a, b) => a - b);
  if (prev) { prev.conc.destroy(); if (prev.ctx) prev.ctx.destroy(); }
  $(ids.conc).innerHTML = ""; $(ids.ctx).innerHTML = "";
  let lo = levels.length ? Math.min(...levels) : 1;
  let hi = levels.length ? Math.max(...levels) : 16;
  if (hi <= lo) hi = lo + 1;
  const conc = noUiSlider.create($(ids.conc), { start: [lo, hi], connect: true, step: 1, range: { min: lo, max: hi } });
  const syncConc = (fire) => {
    const [a, b] = conc.get().map(Number);
    $(ids.concVal).textContent = a === b ? String(a) : a + "–" + b;
    if (fire) onSlide();
  };
  for (const ev of ["slide", "change"]) conc.on(ev, () => syncConc(true));
  const ctxField = $(ids.ctx).closest(".field");
  let ctx = null;
  if (ctxValues.length > 1) {
    ctxField.hidden = false;
    ctx = noUiSlider.create($(ids.ctx), {
      start: [0, ctxValues.length - 1], connect: true, step: 1, range: { min: 0, max: ctxValues.length - 1 },
    });
    const syncCtx = (fire) => {
      const [a, b] = ctx.get().map(Number);
      $(ids.ctxVal).textContent = a === b ? fmtCtx(ctxValues[a]) : fmtCtx(ctxValues[a]) + "–" + fmtCtx(ctxValues[b]);
      if (fire) onSlide();
    };
    for (const ev of ["slide", "change"]) ctx.on(ev, () => syncCtx(true));
    syncCtx(false); // show the observed range before the first drag
  } else {
    ctxField.hidden = true;
    $(ids.ctxVal).textContent = ctxValues.length ? fmtCtx(ctxValues[0]) : "";
  }
  syncConc(false);
  return { conc, ctx, ctxValues };
}

// conc/ctx bounds from a tab's slider handles (no handles = no filtering)
function loadRangeBounds(sliders, ctxValues) {
  const concRange = sliders && sliders.conc ? sliders.conc.get().map(Number) : [0, Infinity];
  const ctxRange = sliders && sliders.ctx ? sliders.ctx.get().map(Number) : [0, ctxValues.length - 1];
  const ctxLo = ctxValues.length ? ctxValues[Math.min(ctxRange[0], ctxValues.length - 1)] : -Infinity;
  const ctxHi = ctxValues.length ? ctxValues[Math.min(ctxRange[1], ctxValues.length - 1)] : Infinity;
  return { concLo: concRange[0], concHi: concRange[1], ctxLo, ctxHi };
}

function cmpBuildSliders() {
  cmpSliders = buildLoadSliders(
    { conc: "#cmp-conc", ctx: "#cmp-ctx", concVal: "#cmp-conc-val", ctxVal: "#cmp-ctx-val" },
    cmpSliders, cmpRenderCharts);
  cmpCtxValues = cmpSliders.ctxValues;
}

function cmpPoints(runs) {
  const metric = $("#cmp-metric").value;
  const xMode = $("#cmp-x").value;
  const group = $("#cmp-group").value;
  const { concLo, concHi, ctxLo, ctxHi } = loadRangeBounds(cmpSliders, cmpCtxValues);
  const series = new Map();
  for (const r of runs) {
    const rep = cmpData.details.get(r.id);
    if (!rep || !Array.isArray(rep.models_detail)) continue; // legacy runs have no grid
    const { known } = splitTags(r.tags);
    const engine = known.engine || "—";
    const when = dateOf(r);
    for (const m of rep.models_detail) {
      // "run" splits each run's datapoints per model (legend groups by run)
      const key = group === "run" ? `${when}|${m.model}` : group === "model" ? m.model : `${m.model}|${engine}`;
      let s = series.get(key);
      if (!s) {
        s = { label: group === "run" ? m.model : group === "model" ? m.model : `${m.model} @ ${engine}`,
              model: m.model, run: group === "run" ? when : "", engine, pts: new Map() };
        series.set(key, s);
      }
      for (const c of m.contexts || []) {
        if (+c.context < ctxLo || +c.context > ctxHi) continue;
        for (const l of c.levels || []) {
          if (+l.concurrency < concLo || +l.concurrency > concHi) continue;
          for (const b of l.batches || []) {
            if (invalidBatch(b)) continue; // measured nothing — not a datapoint
            const yv = b[metric];
            if (yv == null || Number.isNaN(+yv)) continue;
            const xv = xMode === "ctx" ? +c.context : +l.concurrency;
            if (!s.pts.has(xv)) s.pts.set(xv, []);
            s.pts.get(xv).push(+yv);
          }
        }
      }
    }
  }
  return [...series.values()];
}

// 6 datapoint marker shapes, assigned per distinct engine (backend) value
const CMP_SHAPES = ["circle", "square", "triangle", "diamond", "cross", "plus"];

function mixWhite(hex, t) {
  const n = parseInt(hex.slice(1), 16);
  const c = [(n >> 16) & 255, (n >> 8) & 255, n & 255]
    .map((v) => Math.round(v + (255 - v) * t));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

function cmpMarker(shape, cx, cy, color, tip) {
  const hit = `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="8" fill="transparent" data-tip="${esc(tip)}"/>`;
  let m;
  switch (shape) {
    case "square":
      m = `<rect x="${(cx - 4).toFixed(1)}" y="${(cy - 4).toFixed(1)}" width="8" height="8" rx="1" fill="${color}"/>`;
      break;
    case "triangle":
      m = `<polygon points="${cx.toFixed(1)},${(cy - 5).toFixed(1)} ${(cx - 4.5).toFixed(1)},${(cy + 3.5).toFixed(1)} ${(cx + 4.5).toFixed(1)},${(cy + 3.5).toFixed(1)}" fill="${color}"/>`;
      break;
    case "diamond":
      m = `<polygon points="${cx.toFixed(1)},${(cy - 5).toFixed(1)} ${(cx + 5).toFixed(1)},${cy.toFixed(1)} ${cx.toFixed(1)},${(cy + 5).toFixed(1)} ${(cx - 5).toFixed(1)},${cy.toFixed(1)}" fill="${color}"/>`;
      break;
    case "cross":
      m = `<path d="M${(cx - 4).toFixed(1)},${(cy - 4).toFixed(1)}L${(cx + 4).toFixed(1)},${(cy + 4).toFixed(1)}M${(cx + 4).toFixed(1)},${(cy - 4).toFixed(1)}L${(cx - 4).toFixed(1)},${(cy + 4).toFixed(1)}" stroke="${color}" stroke-width="2.5"/>`;
      break;
    case "plus":
      m = `<path d="M${(cx - 4.5).toFixed(1)},${cy.toFixed(1)}H${(cx + 4.5).toFixed(1)}M${cx.toFixed(1)},${(cy - 4.5).toFixed(1)}V${(cy + 4.5).toFixed(1)}" stroke="${color}" stroke-width="2.5"/>`;
      break;
    default:
      m = `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4" fill="${color}"/>`;
  }
  return m + hit;
}

function cmpChip(color, label) {
  const chip = document.createElement("span");
  chip.className = "chip";
  chip.innerHTML = `<span class="sw" style="background:${color}"></span>${esc(label)}`;
  return chip;
}

function cmpDrawChart(series, xMode) {
  const host = $("#cmp-chart"), legend = $("#cmp-legend");
  host.innerHTML = ""; legend.innerHTML = "";
  if (!series.length) {
    host.innerHTML = '<p class="dim">No concurrency-grid data for the current selection. '
      + "Legacy context-suite runs carry no grid and cannot be charted here.</p>";
    return;
  }
  const rangeOn = $("#cmp-range").checked;
  // color: each model keeps one base color; each run a fixed shade of it
  // (older runs lighter, newest at full strength)
  const modelList = [...new Set(series.map((s) => s.model))];
  const base = new Map(modelList.map((m, i) => [m, CMP_COLORS[i % CMP_COLORS.length]]));
  const runList = [...new Set(series.map((s) => s.run).filter(Boolean))].sort();
  // marker shape per distinct engine (backend) value
  const engineList = [...new Set(series.map((s) => s.engine))].sort();
  const data = series.map((s) => {
    let t = 0;
    if (s.run && runList.length > 1) t = 0.55 * (1 - runList.indexOf(s.run) / (runList.length - 1));
    return { s, label: s.label, color: mixWhite(base.get(s.model), t),
      shape: CMP_SHAPES[engineList.indexOf(s.engine) % CMP_SHAPES.length],
      pts: [...s.pts.entries()].map(([x, vs]) => {
        const sorted = [...vs].sort((a, b) => a - b);
        const med = sorted.length % 2 ? sorted[(sorted.length - 1) / 2]
          : (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2;
        return { x, mean: vs.reduce((a, b) => a + b, 0) / vs.length, lo: sorted[0], hi: sorted[sorted.length - 1], med, n: vs.length };
      }).sort((a, b) => a.x - b.x) };
  });
  const xs = [...new Set(data.flatMap((d) => d.pts.map((p) => p.x)))].sort((a, b) => a - b);
  const xAt = new Map(xs.map((v, i) => [v, i]));
  const W = 720, H = 330, L = 62, R = 14, T = 14, B = 42;
  const iw = W - L - R, ih = H - T - B;
  const ymax = Math.max(...data.flatMap((d) => d.pts.map((p) => (rangeOn && p.n > 1 ? p.hi : p.mean))), 0);
  const y = (v) => T + ih - (v / (ymax || 1)) * ih;
  const x = (i) => L + (xs.length === 1 ? iw / 2 : (i / (xs.length - 1)) * iw);
  const lab = (v) => (xMode === "ctx" ? fmtCtx(v) : String(v));
  const svg = [`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="benchmark metric chart">`];
  for (let g = 0; g <= 4; g++) {
    const v = (ymax / 4) * g, yy = y(v);
    svg.push(`<line x1="${L}" y1="${yy.toFixed(1)}" x2="${W - R}" y2="${yy.toFixed(1)}" stroke="var(--line-soft)"/>`);
    svg.push(`<text x="${L - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" class="tick">${fmt(v, ymax >= 100 ? 0 : 1)}</text>`);
  }
  const step = Math.ceil(xs.length / 12);
  xs.forEach((v, i) => {
    if (i % step) return;
    svg.push(`<text x="${x(i).toFixed(1)}" y="${H - B + 18}" text-anchor="middle" class="tick">${esc(lab(v))}</text>`);
  });
  svg.push(`<text x="${(L + iw / 2).toFixed(1)}" y="${H - 6}" text-anchor="middle" class="tick">${xMode === "ctx" ? "context (tokens)" : "concurrency"}</text>`);
  for (const d of data) {
    svg.push(`<polyline points="${d.pts.map((p) => `${x(xAt.get(p.x)).toFixed(1)},${y(p.mean).toFixed(1)}`).join(" ")}" fill="none" stroke="${d.color}" stroke-width="2"/>`);
    for (const p of d.pts) {
      const cx = x(xAt.get(p.x));
      const ranged = rangeOn && p.n > 1;
      const tip = `${d.label} — ${lab(p.x)}: ${fmt(p.mean, 2)}` +
        (p.n > 1 ? ` (median ${fmt(p.med, 2)}, range ${fmt(p.lo, 2)}–${fmt(p.hi, 2)} over ${p.n} batches)` : " (single batch)");
      if (ranged) {
        svg.push(`<line x1="${cx.toFixed(1)}" y1="${y(p.lo).toFixed(1)}" x2="${cx.toFixed(1)}" y2="${y(p.hi).toFixed(1)}" stroke="${d.color}" stroke-width="2.5" stroke-opacity=".55"/>`);
      }
      svg.push(cmpMarker(d.shape, cx, y(ranged ? p.med : p.mean), d.color, tip));
    }
  }
  svg.push("</svg>");
  host.innerHTML = svg.join("");
  // legend: when series come from several runs, group chips per run section
  if (runList.length) {
    for (const run of runList) {
      const sec = document.createElement("span");
      sec.className = "legend-sec";
      sec.textContent = run;
      legend.appendChild(sec);
      for (const d of data.filter((dd) => dd.s.run === run)) legend.appendChild(cmpChip(d.color, d.label));
    }
  } else {
    for (const d of data) legend.appendChild(cmpChip(d.color, d.label));
  }
  // instant hover tooltip on datapoints (the native <title> tooltip was slow)
  const tipEl = document.createElement("div");
  tipEl.className = "chart-tip";
  tipEl.hidden = true;
  host.appendChild(tipEl);
  for (const el of host.querySelectorAll("[data-tip]")) {
    el.addEventListener("mouseenter", () => { tipEl.textContent = el.dataset.tip; tipEl.hidden = false; });
    el.addEventListener("mousemove", (e) => {
      const r = host.getBoundingClientRect();
      tipEl.style.left = Math.max(4, Math.min(e.clientX - r.left + 14, r.width - 250)) + "px";
      tipEl.style.top = (e.clientY - r.top + 14) + "px";
    });
    el.addEventListener("mouseleave", () => { tipEl.hidden = true; });
  }
}

function cmpRenderSummary(runs) {
  const wrap = $("#cmp-summary-wrap"), host = $("#cmp-summary");
  if (!runs.length) { wrap.hidden = true; return; }
  wrap.hidden = false;
  host.innerHTML = "";
  host.appendChild(table(
    ["Run", "State", "Engine", "Model(s)", "Contexts", "Conc-lvls", "Warm-up", "Probe", "Grid"],
    runs.map((r) => {
      const rep = cmpData.details.get(r.id);
      const { known, models } = splitTags(r.tags);
      const st = stateOf(r);
      const probe = rep && Array.isArray(rep.models_detail)
        ? rep.models_detail.reduce((n, m) => n + (m.cache_probe || []).filter((p) => !p.error).length, 0) : 0;
      return [dateOf(r), st.label, known.engine || "—",
        (r.models && r.models.length ? r.models : models).join(", ") || "—",
        (r.contexts || []).map(fmtCtx).join(", ") || "—", (r.levels || []).join(", ") || "—",
        r.warmup == null ? "—" : r.warmup ? "on" : "off", probe || "—",
        rep && Array.isArray(rep.models_detail) ? "yes" : "no"];
    })));
}

function cmpRenderProbe(runs) {
  const wrap = $("#cmp-probe-wrap"), host = $("#cmp-probe-table");
  const rows = [];
  for (const r of runs) {
    const rep = cmpData.details.get(r.id);
    if (!rep || !Array.isArray(rep.models_detail)) continue;
    const { known } = splitTags(r.tags);
    for (const m of rep.models_detail) for (const p of m.cache_probe || []) {
      rows.push([dateOf(r), known.engine || "—", m.model, fmtCtx(p.context),
        p.error ? "error: " + p.error : fmt(p.cold_ttft_s, 3),
        p.error ? "" : fmt(p.hit_ttft_s, 3),
        p.error ? "" : p.speedup != null ? fmt(p.speedup, 2) + "×" : ""]);
    }
  }
  if (!rows.length) { wrap.hidden = true; return; }
  wrap.hidden = false;
  host.innerHTML = "";
  host.appendChild(table(["Run", "Engine", "Model", "Ctx", "Cold TTFT s", "Hit TTFT s", "Speedup"], rows));
}

function cmpRenderCharts() {
  if (!cmpData) return;
  const runs = cmpData.index.filter((r) => cmpSelected.has(r.id) && cmpRunPasses(r) && cmpRunMatches(r));
  cmpDrawChart(cmpPoints(runs), $("#cmp-x").value);
  cmpRenderSummary(runs);
  cmpRenderProbe(runs);
}

function cmpRender() {
  if (!cmpData) return;
  cmpRenderModelFilter();
  cmpRenderRunList();
  cmpRenderCharts();
}

for (const id of ["#cmp-warmup", "#cmp-probe-f", "#cmp-metric", "#cmp-x", "#cmp-group", "#cmp-range"])
  $(id).addEventListener("change", () => { syncMetricDefs(); cmpRender(); });
for (const id of ["#cmp-date-from", "#cmp-date-to"])
  $(id).addEventListener("change", () => {
    cmpFilter.from = $("#cmp-date-from").value;
    cmpFilter.to = $("#cmp-date-to").value;
    cmpRender();
  });
$("#cmp-date-clear").addEventListener("click", () => {
  $("#cmp-date-from").value = ""; $("#cmp-date-to").value = "";
  cmpFilter.from = ""; cmpFilter.to = "";
  cmpRender();
});
$("#cmp-refresh").addEventListener("click", () => loadCompare());
$("#cmp-all").addEventListener("click", () => {
  for (const g of cmpGroups())
    if (g.members.some(cmpRunMatches)) for (const m of g.members) cmpSelected.add(m.id);
  cmpRender();
});
$("#cmp-none").addEventListener("click", () => { cmpSelected.clear(); cmpRender(); });

// ---------- 3D surface: concurrency (x) × context (z) vs metric (y) ----------
$("#g3d-metric").innerHTML = CMP_METRICS.map(([v, l]) => `<option value="${v}">${esc(l)}</option>`).join("");
syncMetricDefs();

// the 3D tab keeps its own run selection — Compare's cmpSelected stays untouched
let g3dSelected = new Set();
let g3dKnown = new Set();  // ids present at the last visit; newer runs get ticked
let g3dInited = false;
const g3dFilter = { from: "", to: "" }; // date bounds from the tab's From/To inputs
let g3dSliders = null;     // {conc, ctx|null, ctxValues} load-range sliders

async function loadSurface() {
  const msg = $("#g3d-msg");
  msg.textContent = ""; msg.className = "msg";
  try {
    if (!cmpData) msg.textContent = "Loading…";
    await ensureCmpData();
    msg.textContent = "";
    g3dBuildSliders();
    g3dPopulateControls();
    g3dRender();
  } catch (err) {
    if (err.message !== "unauthorized") { msg.textContent = err.message; msg.classList.add("err"); }
  }
}

// a run contributes when it falls inside the date bounds, its engine tag
// matches the engine filter (empty = any) and it carries the selected model
// (empty = any)
function g3dRunMatches(r) {
  if (!dateInRange(r, g3dFilter.from, g3dFilter.to)) return false;
  const engine = $("#g3d-engine").value;
  if (engine && (splitTags(r.tags).known.engine || "") !== engine) return false;
  const model = $("#g3d-model").value;
  if (model && !runModels(r).includes(model)) return false;
  return true;
}

function g3dPopulateControls() {
  const index = cmpData.index;
  // selection defaults mirror Compare: latest run on the first visit, and
  // runs that finished since the last visit get ticked on every visit after
  if (!g3dInited) {
    g3dInited = true;
    g3dSelected = new Set(index.length ? [index[0].id] : []);
  } else {
    for (const r of index) if (!g3dKnown.has(r.id)) g3dSelected.add(r.id);
  }
  g3dKnown = new Set(index.map((r) => r.id));
  for (const id of g3dSelected) if (!g3dKnown.has(id)) g3dSelected.delete(id);

  const mWrap = $("#g3d-model-wrap"), mSel = $("#g3d-model"), prevM = mSel.value;
  const models = [...new Set(index.flatMap(runModels))].sort();
  mSel.innerHTML = '<option value="">all models</option>'
    + models.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("");
  mWrap.hidden = models.length < 2;
  mSel.value = models.includes(prevM) ? prevM : "";

  const eWrap = $("#g3d-engine-wrap"), eSel = $("#g3d-engine"), prevE = eSel.value;
  const engines = [...new Set(index.map((r) => splitTags(r.tags).known.engine).filter(Boolean))].sort();
  eSel.innerHTML = '<option value="">all engines</option>'
    + engines.map((e) => `<option value="${esc(e)}">${esc(e)}</option>`).join("");
  eWrap.hidden = engines.length < 2;
  eSel.value = engines.includes(prevE) ? prevE : "";

  g3dRenderRuns();
}

function g3dRunPasses(r) { return runPassesLoad(r, $("#g3d-warmup").value, $("#g3d-probe-f").value); }

function g3dBuildSliders() {
  g3dSliders = buildLoadSliders(
    { conc: "#g3d-conc", ctx: "#g3d-ctx", concVal: "#g3d-conc-val", ctxVal: "#g3d-ctx-val" },
    g3dSliders, g3dRender);
}

// the Compare tab's run table, wired to the 3D tab's own selection and filters
function g3dRenderRuns() {
  renderRunTable($("#g3d-runs-table tbody"),
    cmpGroups().filter((g) => g.members.some(g3dRunMatches)),
    g3dSelected,
    (r) => g3dRunPasses(r) && g3dRunMatches(r),
    (g, on) => {
      for (const m of g.members) { if (on) g3dSelected.add(m.id); else g3dSelected.delete(m.id); }
      g3dRenderRuns(); g3dRender();
    });
}

let g3dYaw = 0; // view spin around the vertical metric axis; dragging the chart updates it

// merge the datapoints of every contributing run into one cell map: batches
// landing on the same concurrency × context cell sum into one mean — the
// Compare tab's combination rule, applied across the whole selection.
// Optional bounds (the Load-ranges sliders) drop out-of-range cells.
function g3dCombine(runs, metric, usedModel, bounds) {
  const b = bounds || { concLo: -Infinity, concHi: Infinity, ctxLo: -Infinity, ctxHi: Infinity };
  const cell = new Map(); // "ctx|conc" -> {sum, n}
  const ctxSet = new Set(), concSet = new Set(), contrib = new Set(), modelsSeen = new Set();
  let firstModel = "", gridSeen = false;
  for (const r of runs) {
    const rep = cmpData.details.get(r.id);
    if (!rep || !Array.isArray(rep.models_detail)) continue; // legacy runs have no grid
    gridSeen = true;
    for (const m of rep.models_detail) {
      if (usedModel && m.model !== usedModel) continue;
      if (!firstModel) firstModel = m.model;
      modelsSeen.add(m.model);
      for (const c of m.contexts || []) {
        if (+c.context < b.ctxLo || +c.context > b.ctxHi) continue;
        ctxSet.add(+c.context);
        for (const l of c.levels || []) {
          if (+l.concurrency < b.concLo || +l.concurrency > b.concHi) continue;
          concSet.add(+l.concurrency);
          for (const b of l.batches || []) {
            if (invalidBatch(b)) continue; // measured nothing — not a datapoint
            const yv = +b[metric];
            if (Number.isNaN(yv)) continue;
            const k = +c.context + "|" + +l.concurrency;
            const e = cell.get(k) || { sum: 0, n: 0 };
            e.sum += yv; e.n++;
            cell.set(k, e);
            contrib.add(r.id);
          }
        }
      }
    }
  }
  for (const [k, e] of cell) cell.set(k, { y: e.sum / e.n, n: e.n });
  return {
    cell,
    ctxs: [...ctxSet].sort((a, b) => a - b),
    concs: [...concSet].sort((a, b) => a - b),
    contrib, firstModel, modelsSeen, gridSeen,
  };
}

function g3dRender() {
  const host = $("#g3d-chart"), legend = $("#g3d-legend");
  host.innerHTML = ""; legend.innerHTML = "";
  if (!cmpData) return;
  const metric = $("#g3d-metric").value;
  const mLabel = (CMP_METRICS.find(([v]) => v === metric) || [, metric])[1];

  // combine every ticked run that passes the model/engine filters; batches
  // landing on the same concurrency × context cell average together — the
  // same combination rule the Compare tab applies to its selection
  const runs = cmpData.index.filter((r) => g3dSelected.has(r.id) && g3dRunPasses(r) && g3dRunMatches(r));
  if (!runs.length) {
    host.innerHTML = '<p class="dim">' + (cmpData.index.length
      ? "Tick at least one run to chart." : "No stored runs yet.") + "</p>";
    return;
  }
  const usedModel = $("#g3d-model").value;
  const { cell, ctxs, concs, contrib, firstModel, modelsSeen, gridSeen } =
    g3dCombine(runs, metric, usedModel, loadRangeBounds(g3dSliders, g3dSliders ? g3dSliders.ctxValues : []));
  if (!gridSeen) {
    host.innerHTML = '<p class="dim">No grid data for the selected runs — legacy context-suite runs cannot be charted in 3D.</p>';
    return;
  }
  if (!cell.size) {
    host.innerHTML = '<p class="dim">No values for metric ' + esc(mLabel) + " in the selection.</p>";
    return;
  }
  const ys = [...cell.values()].map((p) => p.y);
  const ymax = Math.max(...ys) || 1;
  const ymin = Math.min(...ys);

  // isometric projection: u = concurrency, v = context, w = metric 0..1.
  // g3dYaw spins the floor around its center, i.e. around the vertical metric axis.
  const W = 760, H = 440, ox = W / 2, oy = 150, A = 290, B = 110, C = 140;
  const cyaw = Math.cos(g3dYaw), syaw = Math.sin(g3dYaw);
  const rot = (u, v) => {
    const du = u - 0.5, dv = v - 0.5;
    return [0.5 + du * cyaw - dv * syaw, 0.5 + du * syaw + dv * cyaw];
  };
  const P = (u, v, w) => {
    const [ru, rv] = rot(u, v);
    return [ox + (ru - rv) * A, oy + (ru + rv) * B - w * C];
  };
  const pt = (u, v, w) => P(u, v, w).map((n) => n.toFixed(1)).join(",");
  const ui = (x) => (concs.length === 1 ? 0.5 : concs.indexOf(x) / (concs.length - 1));
  const vi = (z) => (ctxs.length === 1 ? 0.5 : ctxs.indexOf(z) / (ctxs.length - 1));
  const line = (a, b, stroke, extra = "") =>
    `<polyline points="${pt(...a)} ${pt(...b)}" fill="none" stroke="${stroke}"${extra}/>`;

  // value coloring: green = good; for latency/failure metrics lower is better
  const colorOn = $("#g3d-color").checked;
  const lowerBetter = ["ttft_p50_s", "e2e_p50_s", "wall_s", "failed"].includes(metric);
  const span = (ymax - ymin) || 1;
  const colorFor = (yv) => {
    if (!colorOn) return null;
    let t = (yv - ymin) / span;
    if (lowerBetter) t = 1 - t;
    const c = [229, 72, 77].map((r, i) => Math.round(r + ([70, 167, 88][i] - r) * t));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  };

  const svg = [`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="3D metric surface">`];

  // floor grid + metric axis (near-white)
  for (const x of concs) { const u = ui(x); svg.push(line([u, 0, 0], [u, 1, 0], "rgba(230,235,240,.25)")); }
  for (const z of ctxs) { const v = vi(z); svg.push(line([0, v, 0], [1, v, 0], "rgba(230,235,240,.25)")); }
  svg.push(line([0, 0, 0], [0, 0, 1], "rgba(230,235,240,.55)"));
  for (let g = 0; g <= 4; g++) {
    const [tx, ty] = P(0, 0, g / 4);
    svg.push(`<text x="${(tx - 8).toFixed(1)}" y="${(ty + 4).toFixed(1)}" text-anchor="end" class="tick">${fmt(ymax * g / 4, ymax >= 100 ? 0 : 1)}</text>`);
  }
  const [mtx, mty] = P(0, 0, 1);
  svg.push(`<text x="${(mtx + 10).toFixed(1)}" y="${(mty + 4).toFixed(1)}" class="tick">${esc(mLabel)}</text>`);

  // drop lines: trace each point down to the floor grid
  for (const [k, p] of cell) {
    const [z, x] = k.split("|").map(Number);
    svg.push(line([ui(x), vi(z), p.y / ymax], [ui(x), vi(z), 0],
      colorFor(p.y) || "var(--accent-line)", ' stroke-width="1" stroke-opacity=".4"'));
  }

  // wireframe surface, split where combos are missing (skipped levels)
  const segs = (list) => {
    const out = []; let cur = [];
    for (const p of list) {
      if (p) cur.push(p);
      else { if (cur.length > 1) out.push(cur); cur = []; }
    }
    if (cur.length > 1) out.push(cur);
    return out;
  };
  const wirePoly = (s) => {
    const stroke = colorFor(s.reduce((a, p) => a + p[3], 0) / s.length);
    return `<polyline points="${s.map((p) => pt(p[0], p[1], p[2])).join(" ")}" fill="none"` +
      (stroke ? ` stroke="${stroke}" stroke-opacity=".7"` : ' stroke="var(--accent-line)"') +
      ` stroke-width="1.5"/>`;
  };
  for (const z of ctxs) {
    const v = vi(z);
    for (const s of segs(concs.map((x) => { const p = cell.get(z + "|" + x); return p ? [ui(x), v, p.y / ymax, p.y] : null; })))
      svg.push(wirePoly(s));
  }
  for (const x of concs) {
    const u = ui(x);
    for (const s of segs(ctxs.map((z) => { const p = cell.get(z + "|" + x); return p ? [u, vi(z), p.y / ymax, p.y] : null; })))
      svg.push(wirePoly(s));
  }

  // tick labels: concurrency along the front-left edge, context along the front-right edge
  const cStep = Math.ceil(concs.length / 10), zStep = Math.ceil(ctxs.length / 8);
  concs.forEach((x, i) => {
    if (i % cStep) return;
    const [tx, ty] = P(ui(x), 1.14, 0);
    svg.push(`<text x="${tx.toFixed(1)}" y="${(ty + 4).toFixed(1)}" text-anchor="middle" class="tick">${x}</text>`);
  });
  ctxs.forEach((z, i) => {
    if (i % zStep) return;
    const [tx, ty] = P(1.14, vi(z), 0);
    svg.push(`<text x="${tx.toFixed(1)}" y="${(ty + 4).toFixed(1)}" text-anchor="middle" class="tick">${fmtCtx(z)}</text>`);
  });
  const [cx1, cy1] = P(0.5, 1.3, 0), [cx2, cy2] = P(1.3, 0.5, 0);
  svg.push(`<text x="${cx1.toFixed(1)}" y="${(cy1 + 4).toFixed(1)}" text-anchor="middle" class="tick">concurrency</text>`);
  svg.push(`<text x="${cx2.toFixed(1)}" y="${(cy2 + 4).toFixed(1)}" text-anchor="middle" class="tick">context (tokens)</text>`);

  // points, far to near (depth = screen-y order of the rotated floor)
  const depth = (u, v) => { const [ru, rv] = rot(u, v); return ru + rv; };
  const pts = [...cell.entries()].map(([k, p]) => {
    const [z, x] = k.split("|").map(Number);
    return { x, z, ...p, u: ui(x), v: vi(z) };
  }).sort((a, b) => depth(a.u, a.v) - depth(b.u, b.v));
  for (const p of pts) {
    const [px, py] = P(p.u, p.v, p.y / ymax);
    const tip = `${fmtCtx(p.z)} ctx × conc ${p.x}: ${fmt(p.y, 2)} (mean of ${p.n} batch${p.n === 1 ? "" : "es"})`;
    // transparent stroke widens the hover hit area around the small dot
    svg.push(`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="3.5" fill="${colorFor(p.y) || "var(--accent)"}"${colorOn ? ' fill-opacity=".85"' : ""} stroke="transparent" stroke-width="10" data-tip="${esc(tip)}"/>`);
  }
  svg.push("</svg>");
  host.innerHTML = svg.join("");
  const nC = contrib.size;
  const parts = [];
  if (nC === 1) {
    const only = cmpData.index.find((r) => r.id === [...contrib][0]);
    if (only) parts.push(dateOf(only));
  } else if (nC > 1) parts.push(nC + " runs");
  if ($("#g3d-engine").value) parts.push("@" + $("#g3d-engine").value);
  parts.push(usedModel || [...modelsSeen].join(" + ") || firstModel || "—", mLabel);
  const chip = document.createElement("span");
  chip.className = "chip";
  chip.innerHTML = `<span class="sw" style="background:var(--accent)"></span>${esc(parts.join(" · "))}`;
  legend.appendChild(chip);
  if (colorOn) {
    const grad = document.createElement("span");
    grad.className = "chip";
    grad.innerHTML = `<span class="sw" style="background:linear-gradient(90deg, rgb(229,72,77), rgb(70,167,88))"></span>${esc(lowerBetter ? "green = low, red = high" : "green = high, red = low")}`;
    legend.appendChild(grad);
  }

  // instant hover tooltip on points (the native <title> tooltip was slow to appear)
  const tipEl = document.createElement("div");
  tipEl.className = "chart-tip";
  tipEl.hidden = true;
  host.appendChild(tipEl);
  for (const c of host.querySelectorAll("circle[data-tip]")) {
    c.addEventListener("mouseenter", () => { tipEl.textContent = c.dataset.tip; tipEl.hidden = false; });
    c.addEventListener("mousemove", (e) => {
      const r = host.getBoundingClientRect();
      tipEl.style.left = Math.max(4, Math.min(e.clientX - r.left + 14, r.width - 250)) + "px";
      tipEl.style.top = (e.clientY - r.top + 14) + "px";
    });
    c.addEventListener("mouseleave", () => { tipEl.hidden = true; });
  }
}

for (const id of ["#g3d-model", "#g3d-engine", "#g3d-metric", "#g3d-color"])
  $(id).addEventListener("change", () => {
    syncMetricDefs();
    g3dRenderRuns(); // model/engine filters narrow the run list too
    g3dRender();
  });
for (const id of ["#g3d-warmup", "#g3d-probe-f"])
  $(id).addEventListener("change", () => { g3dRenderRuns(); g3dRender(); });
for (const id of ["#g3d-date-from", "#g3d-date-to"])
  $(id).addEventListener("change", () => {
    g3dFilter.from = $("#g3d-date-from").value;
    g3dFilter.to = $("#g3d-date-to").value;
    g3dRenderRuns(); g3dRender();
  });
$("#g3d-date-clear").addEventListener("click", () => {
  $("#g3d-date-from").value = ""; $("#g3d-date-to").value = "";
  g3dFilter.from = ""; g3dFilter.to = "";
  g3dRenderRuns(); g3dRender();
});
$("#g3d-all").addEventListener("click", () => {
  for (const g of cmpGroups())
    if (g.members.some(g3dRunMatches)) for (const m of g.members) g3dSelected.add(m.id);
  g3dRenderRuns(); g3dRender();
});
$("#g3d-none").addEventListener("click", () => { g3dSelected.clear(); g3dRenderRuns(); g3dRender(); });
$("#g3d-refresh").addEventListener("click", loadSurface);

// drag on the chart rotates the view around the vertical metric axis
const g3dHost = $("#g3d-chart");
let g3dDrag = null;
g3dHost.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  g3dDrag = { x: e.clientX, yaw: g3dYaw };
  g3dHost.setPointerCapture(e.pointerId);
  g3dHost.classList.add("dragging");
});
g3dHost.addEventListener("pointermove", (e) => {
  if (!g3dDrag) return;
  g3dYaw = g3dDrag.yaw + (e.clientX - g3dDrag.x) * 0.008;
  g3dRender();
});
for (const ev of ["pointerup", "pointercancel"])
  g3dHost.addEventListener(ev, () => { g3dDrag = null; g3dHost.classList.remove("dragging"); });

// ---------- timeline: where wall time went (stacked per combo / gantt per request) ----------
const TL_MEAN = (a) => a.reduce((x, y) => x + y, 0) / (a.length || 1);

function tlPopulateRuns() {
  const sel = $("#tl-run"), prev = sel.value;
  sel.innerHTML = cmpData.index.map((r) => {
    const { known, models } = splitTags(r.tags);
    const name = (r.models && r.models.length ? r.models : models).join(", ") || "—";
    return `<option value="${esc(r.id)}">${esc(dateOf(r) + " · " + (known.engine || "—") + " · " + name)}</option>`;
  }).join("");
  if (prev && [...sel.options].some((o) => o.value === prev)) sel.value = prev;
}

function tlTimed(rep) {
  return (rep && Array.isArray(rep.requests))
    ? rep.requests.filter((r) => r.role === "timed" && !r.error)
    : [];
}

async function loadTimeline() {
  const msg = $("#tl-msg");
  msg.textContent = ""; msg.className = "msg";
  try {
    if (!cmpData) msg.textContent = "Loading…";
    await ensureCmpData();
    msg.textContent = "";
    tlPopulateRuns();
    tlRender();
  } catch (err) {
    if (err.message !== "unauthorized") { msg.textContent = err.message; msg.classList.add("err"); }
  }
}

function tlRender() {
  const host = $("#tl-chart"), legend = $("#tl-legend"), def = $("#tl-def");
  host.innerHTML = ""; legend.innerHTML = "";
  if (!cmpData) return;
  const rep = $("#tl-run").value ? cmpData.details.get($("#tl-run").value) : null;
  const all = tlTimed(rep);
  if (!all.length) {
    host.innerHTML = '<p class="dim">No timed requests for this run — nothing to chart.</p>';
    def.textContent = "";
    return;
  }
  const models = [...new Set(all.map((r) => r.model))];
  const mWrap = $("#tl-model-wrap"), mSel = $("#tl-model"), prevM = mSel.value;
  mWrap.hidden = models.length < 2;
  mSel.innerHTML = models.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("");
  if (prevM && models.includes(prevM)) mSel.value = prevM;
  const reqs = models.length < 2 ? all : all.filter((r) => r.model === mSel.value);

  const view = $("#tl-view").value;
  def.textContent = view === "gantt"
    ? "Gantt — one bar per timed request split into prefill (to first token) and decode; x-axis is seconds from this run's first timed request."
    : "Stacked — mean seconds per combo (context × concurrency): prefill (time-to-first-token) + decode (generation), showing how the prefill/decode balance shifts across the grid.";
  if (view === "gantt") tlGantt(host, legend, reqs);
  else tlStacked(host, legend, reqs);
}

function tlLegend(legend, pairs) {
  for (const [color, label] of pairs) {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.innerHTML = `<span class="sw" style="background:${color}"></span>${esc(label)}`;
    legend.appendChild(chip);
  }
}

function tlAttachTips(host) {
  const tipEl = document.createElement("div");
  tipEl.className = "chart-tip";
  tipEl.hidden = true;
  host.appendChild(tipEl);
  for (const el of host.querySelectorAll("[data-tip]")) {
    el.addEventListener("mouseenter", () => { tipEl.textContent = el.dataset.tip; tipEl.hidden = false; });
    el.addEventListener("mousemove", (e) => {
      const r = host.getBoundingClientRect();
      tipEl.style.left = Math.max(4, Math.min(e.clientX - r.left + 14, r.width - 250)) + "px";
      tipEl.style.top = (e.clientY - r.top + host.scrollTop + 14) + "px";
    });
    el.addEventListener("mouseleave", () => { tipEl.hidden = true; });
  }
}

function tlStacked(host, legend, reqs) {
  const combos = new Map();
  for (const r of reqs) {
    const k = `${+r.context}|${+r.level}`;
    const c = combos.get(k) || { ctx: +r.context, level: +r.level, pf: [], dc: [] };
    c.pf.push(r.ttft_s || 0);
    c.dc.push(Math.max(0, (r.e2e_s || 0) - (r.ttft_s || 0)));
    combos.set(k, c);
  }
  const rows = [...combos.values()]
    .sort((a, b) => a.ctx - b.ctx || a.level - b.level)
    .map((c) => ({ ctx: c.ctx, level: c.level, n: c.pf.length, pf: TL_MEAN(c.pf), dc: TL_MEAN(c.dc) }));
  const maxT = Math.max(...rows.map((c) => c.pf + c.dc), 0.001);
  const rowH = 24, gap = 8, L = 96, R = 60, T = 34, B = 34;
  const W = 760, iw = W - L - R;
  const H = T + rows.length * (rowH + gap) + B;
  const x = (s) => L + (s / maxT) * iw;
  const svg = [`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="stacked prefill vs decode time per combo">`];
  for (let g = 0; g <= 4; g++) {
    const v = (maxT / 4) * g;
    svg.push(`<line x1="${x(v).toFixed(1)}" y1="${T - 8}" x2="${x(v).toFixed(1)}" y2="${H - B}" stroke="var(--line-soft)"/>`);
    svg.push(`<text x="${x(v).toFixed(1)}" y="${H - B + 18}" text-anchor="middle" class="tick">${fmt(v, v < 10 ? 1 : 0)}s</text>`);
  }
  rows.forEach((c, i) => {
    const y = T + i * (rowH + gap);
    const tip = `${fmtCtx(c.ctx)} ctx × conc ${c.level}: prefill ${fmt(c.pf, 2)}s + decode ${fmt(c.dc, 2)}s = ${fmt(c.pf + c.dc, 2)}s (mean of ${c.n} req)`;
    svg.push(`<text x="${L - 8}" y="${(y + rowH / 2 + 4).toFixed(1)}" text-anchor="end" class="tick">${esc(fmtCtx(c.ctx) + " × " + c.level)}</text>`);
    svg.push(`<rect x="${L.toFixed(1)}" y="${y}" width="${Math.max(0, x(c.pf) - L).toFixed(1)}" height="${rowH}" rx="2" fill="var(--accent)" data-tip="${esc(tip)}"/>`);
    svg.push(`<rect x="${x(c.pf).toFixed(1)}" y="${y}" width="${Math.max(0, x(c.pf + c.dc) - x(c.pf)).toFixed(1)}" height="${rowH}" rx="2" fill="#4FC3F7" data-tip="${esc(tip)}"/>`);
    svg.push(`<text x="${(x(c.pf + c.dc) + 6).toFixed(1)}" y="${(y + rowH / 2 + 4).toFixed(1)}" class="tick">${fmt(c.pf + c.dc, 2)}s</text>`);
  });
  svg.push("</svg>");
  host.innerHTML = svg.join("");
  tlLegend(legend, [["var(--accent)", "prefill (TTFT)"], ["#4FC3F7", "decode"]]);
  tlAttachTips(host);
}

function tlGantt(host, legend, reqs) {
  const withT = reqs.filter((r) => r.start_abs != null && r.end_abs != null);
  if (!withT.length) {
    host.innerHTML = '<p class="dim">Gantt needs per-request start/end timestamps, which this run predates. Re-run the benchmark to record them.</p>';
    return;
  }
  const t0 = Math.min(...withT.map((r) => r.start_abs));
  const rows = withT.slice().sort((a, b) => (a.start_abs - b.start_abs) || (+a.context - +b.context) || (+a.level - +b.level));
  const rowH = 15, gap = 3, L = 104, R = 24, T = 34, B = 34;
  const W = 760, iw = W - L - R;
  const H = T + rows.length * (rowH + gap) + B;
  const tMax = Math.max(...rows.map((r) => r.end_abs - t0), 0.001);
  const x = (s) => L + (s / tMax) * iw;
  const svg = [`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="gantt of request time from run start">`];
  for (let g = 0; g <= 4; g++) {
    const v = (tMax / 4) * g;
    svg.push(`<line x1="${x(v).toFixed(1)}" y1="${T - 8}" x2="${x(v).toFixed(1)}" y2="${H - B}" stroke="var(--line-soft)"/>`);
    svg.push(`<text x="${x(v).toFixed(1)}" y="${H - B + 18}" text-anchor="middle" class="tick">${fmt(v, v < 10 ? 1 : 0)}s</text>`);
  }
  rows.forEach((r, i) => {
    const y = T + i * (rowH + gap);
    const off = r.start_abs - t0;
    const dur = Math.max(0.0001, r.end_abs - r.start_abs);
    const pf = Math.min(r.ttft_s || 0, dur);
    const xOff = x(off), xMid = x(off + pf), xEnd = x(off + dur);
    const tip = `${fmtCtx(r.context)} ctx × conc ${r.level} · batch ${r.batch}: prefill ${fmt(pf, 2)}s + decode ${fmt(dur - pf, 2)}s, started +${fmt(off, 2)}s (e2e ${fmt(r.e2e_s, 2)}s)`;
    svg.push(`<text x="${L - 8}" y="${(y + rowH / 2 + 4).toFixed(1)}" text-anchor="end" class="tick">${esc(fmtCtx(r.context) + " × " + r.level)}</text>`);
    svg.push(`<rect x="${xOff.toFixed(1)}" y="${y}" width="${Math.max(1, xMid - xOff).toFixed(1)}" height="${rowH}" rx="2" fill="var(--accent)" data-tip="${esc(tip)}"/>`);
    svg.push(`<rect x="${xMid.toFixed(1)}" y="${y}" width="${Math.max(1, xEnd - xMid).toFixed(1)}" height="${rowH}" rx="2" fill="#4FC3F7" data-tip="${esc(tip)}"/>`);
  });
  svg.push("</svg>");
  host.innerHTML = svg.join("");
  tlLegend(legend, [["var(--accent)", "prefill (TTFT)"], ["#4FC3F7", "decode"]]);
  tlAttachTips(host);
}

for (const id of ["#tl-run", "#tl-model", "#tl-view"])
  $(id).addEventListener("change", tlRender);
$("#tl-refresh").addEventListener("click", loadTimeline);

// ---------- boot ----------
async function boot() {
  try {
    cfg = await api("config");
    $("#keyed").hidden = !cfg.keyed;
    if (cfg.keyed && !localStorage.getItem(KEY_STORE)) showAuth();
    $("#model").textContent = "bench · " + (cfg.base_url || "");
  } catch {
    cfg = null;
    $("#model").textContent = "bench";
  }
  buildRunForm();
  pollStatus();
  if (!pollTimer) pollTimer = setInterval(pollStatus, 5000);
}
boot();
