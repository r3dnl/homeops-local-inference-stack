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
  if (b.dataset.t === "results") loadResults();
  if (b.dataset.t === "compare") loadCompare(false);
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

function refreshProjection() {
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
  // client-side mash-up: freeform tags + topology context as key=value tags
  const tags = (e.target.elements.tags.value || "").split(",").map((s) => s.trim()).filter(Boolean);
  const t = cfg?.topology || {};
  if (t.engine) tags.push("engine=" + t.engine);
  if (t.hostname) tags.push("hostname=" + t.hostname);
  if (t.os) tags.push("os=" + t.os);
  if (t.gpu) tags.push("gpu=" + t.gpu);
  for (const m of models) tags.push("model=" + m);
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

async function loadResults() {
  const msg = $("#results-msg");
  try {
    const runs = await api("runs");
    const tb = $("#results-table tbody");
    tb.innerHTML = "";
    if (!runs.length) { msg.textContent = "No stored runs yet."; return; }
    msg.textContent = "";
    for (const r of runs) {
      const { known, models, other } = splitTags(r.tags);
      const st = stateOf(r);
      const tr = document.createElement("tr");
      tr.innerHTML =
        "<td>" + esc(dateOf(r)) + "</td>" +
        '<td class="' + st.cls + '">' + esc(st.label) + "</td>" +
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
      tb.appendChild(tr);
    }
  } catch (err) {
    if (err.message !== "unauthorized") { msg.textContent = err.message; msg.classList.add("err"); }
  }
}

$("#refresh").addEventListener("click", loadResults);

// ---------- run detail (report metrics) ----------
function table(cols, rows) {
  const t = document.createElement("table");
  t.innerHTML = "<thead><tr>" + cols.map((c) => "<th>" + esc(c) + "</th>").join("") + "</tr></thead><tbody>" +
    rows.map((r) => "<tr>" + r.map((c) => "<td>" + esc(c) + "</td>").join("") + "</tr>").join("") + "</tbody>";
  return t;
}

async function showDetail(id, tr) {
  for (const x of document.querySelectorAll("#results-table tbody tr")) x.classList.remove("sel");
  if (tr) tr.classList.add("sel");
  const d = $("#detail");
  d.hidden = false;
  d.innerHTML = "<p class='meta'>Loading…</p>";
  let data;
  try {
    data = await api("runs/" + encodeURIComponent(id));
  } catch (err) {
    d.innerHTML = "<p class='meta'>" + esc(err.message) + "</p>";
    return;
  }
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

  if (Array.isArray(rep.models_detail)) {
    // unified grid report: one collapsible section per model, first expanded
    rep.models_detail.forEach((m, i) => {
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
          (l.batches || []).forEach((b, bi) => rows.push([
            fmtCtx(c.context), l.concurrency, bi === 0 ? "warm" : "run " + bi,
            fmt(b.wall_s), b.requests, b.failed ?? 0, fmt(b.output_tps), fmt(b.total_tps),
            fmt(b.req_s, 2), fmt(b.ttft_p50_s, 2), fmt(b.e2e_p50_s, 2),
            fmt(b.decode_tps_mean), fmt(b.eff_concurrency, 2)]));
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
  } else if (Array.isArray(rep.runs)) {
    // legacy context-suite report: one row per timed run
    d.appendChild(table(
      ["Size", "Prompt", "Compl.", "TTFT s", "Prefill t/s", "Decode t/s", "E2E s", "Cached", "Note"],
      rep.runs.map((r) => [r.size_label, r.prompt_tokens ?? "-", r.completion_tokens ?? "-",
        fmt(r.ttft_s, 2), fmt(r.prefill_tps), fmt(r.decode_tps), fmt(r.e2e_s),
        r.cached ? "yes" : "", r.note || ""])));
  } else {
    d.appendChild(Object.assign(document.createElement("p"), { className: "meta", textContent: JSON.stringify(rep, null, 2).slice(0, 4000) }));
  }
  if (rep.notes) d.appendChild(Object.assign(document.createElement("p"), { className: "meta", textContent: rep.notes }));
}

// ---------- compare ----------
const CMP_METRICS = [
  ["output_tps", "Output t/s"],
  ["total_tps", "Total t/s"],
  ["req_s", "Req/s"],
  ["ttft_p50_s", "TTFT p50 (s)"],
  ["e2e_p50_s", "E2E p50 (s)"],
  ["decode_tps_mean", "Decode t/s"],
  ["eff_concurrency", "Eff. concurrency"],
  ["wall_s", "Wall (s)"],
  ["failed", "Failed requests"],
];
const CMP_COLORS = ["#F2662B", "#A3B84B", "#E9C341", "#D93A5B", "#6E9CC9", "#FFB547", "#9C6ADE", "#4FC3F7", "#7BD88F", "#F48FB1"];
let cmpData = null;           // {index: run[], details: Map<id, report|null>}
let cmpSliders = null;        // {conc, ctx|null}
let cmpCtxValues = [];        // sorted observed contexts
let cmpSelected = new Set();  // selected run ids

$("#cmp-metric").innerHTML = CMP_METRICS.map(([v, l]) => `<option value="${v}">${esc(l)}</option>`).join("");

async function loadCompare(force) {
  const msg = $("#cmp-msg");
  msg.textContent = ""; msg.className = "msg";
  try {
    if (force || !cmpData) {
      msg.textContent = "Loading…";
      const index = await api("runs");
      const details = new Map();
      await Promise.all(index.map(async (r) => {
        try { details.set(r.id, (await api("runs/" + encodeURIComponent(r.id))).report || null); }
        catch { details.set(r.id, null); }
      }));
      cmpData = { index, details };
      cmpSelected = new Set(index.map((r) => r.id));
      msg.textContent = "";
    }
    cmpBuildSliders();
    cmpRender();
  } catch (err) {
    if (err.message !== "unauthorized") { msg.textContent = err.message; msg.classList.add("err"); }
  }
}

function cmpRunPasses(r) {
  const wu = $("#cmp-warmup").value, pb = $("#cmp-probe-f").value;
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

function cmpRenderRunList() {
  const host = $("#cmp-runs");
  host.innerHTML = "";
  for (const r of cmpData.index) {
    const pass = cmpRunPasses(r);
    const l = document.createElement("label");
    l.className = "check" + (pass ? "" : " dim");
    const i = document.createElement("input");
    i.type = "checkbox"; i.value = r.id; i.checked = cmpSelected.has(r.id);
    i.addEventListener("change", () => {
      if (i.checked) cmpSelected.add(r.id); else cmpSelected.delete(r.id);
      cmpRender();
    });
    const { known, models } = splitTags(r.tags);
    const st = stateOf(r);
    l.append(i, document.createTextNode(
      `${dateOf(r)} · ${known.engine || "—"} · ${(r.models && r.models.length ? r.models : models).join(", ") || "—"}`));
    l.title = st.label + (pass ? "" : " (filtered out)");
    host.appendChild(l);
  }
  if (!cmpData.index.length) host.innerHTML = '<span class="dim">No stored runs yet.</span>';
}

function cmpBuildSliders() {
  const levels = [], ctxs = new Set();
  for (const r of cmpData.index) {
    for (const l of r.levels || []) levels.push(+l);
    for (const c of r.contexts || []) ctxs.add(+c);
  }
  cmpCtxValues = [...ctxs].sort((a, b) => a - b);
  if (cmpSliders) {
    cmpSliders.conc.destroy();
    if (cmpSliders.ctx) cmpSliders.ctx.destroy();
    cmpSliders = null;
  }
  $("#cmp-conc").innerHTML = ""; $("#cmp-ctx").innerHTML = "";
  let lo = levels.length ? Math.min(...levels) : 1;
  let hi = levels.length ? Math.max(...levels) : 16;
  if (hi <= lo) hi = lo + 1;
  const conc = noUiSlider.create($("#cmp-conc"), { start: [lo, hi], connect: true, step: 1, range: { min: lo, max: hi } });
  cmpSliders = { conc, ctx: null };
  const syncConc = () => {
    const [a, b] = conc.get().map(Number);
    $("#cmp-conc-val").textContent = a === b ? String(a) : a + "–" + b;
    cmpRenderCharts();
  };
  for (const ev of ["slide", "change"]) conc.on(ev, syncConc);
  const ctxField = $("#cmp-ctx").closest(".field");
  if (cmpCtxValues.length > 1) {
    ctxField.hidden = false;
    const ctx = noUiSlider.create($("#cmp-ctx"), {
      start: [0, cmpCtxValues.length - 1], connect: true, step: 1, range: { min: 0, max: cmpCtxValues.length - 1 },
    });
    cmpSliders.ctx = ctx;
    const syncCtx = () => {
      const [a, b] = ctx.get().map(Number);
      $("#cmp-ctx-val").textContent = a === b ? fmtCtx(cmpCtxValues[a]) : fmtCtx(cmpCtxValues[a]) + "–" + fmtCtx(cmpCtxValues[b]);
      cmpRenderCharts();
    };
    for (const ev of ["slide", "change"]) ctx.on(ev, syncCtx);
  } else {
    ctxField.hidden = true;
    $("#cmp-ctx-val").textContent = cmpCtxValues.length ? fmtCtx(cmpCtxValues[0]) : "";
  }
  syncConc();
}

function cmpPoints(runs) {
  const metric = $("#cmp-metric").value;
  const xMode = $("#cmp-x").value;
  const group = $("#cmp-group").value;
  const concRange = cmpSliders && cmpSliders.conc ? cmpSliders.conc.get().map(Number) : [0, Infinity];
  const ctxRange = cmpSliders && cmpSliders.ctx ? cmpSliders.ctx.get().map(Number) : [0, cmpCtxValues.length - 1];
  const ctxLo = cmpCtxValues.length ? cmpCtxValues[Math.min(ctxRange[0], cmpCtxValues.length - 1)] : -Infinity;
  const ctxHi = cmpCtxValues.length ? cmpCtxValues[Math.min(ctxRange[1], cmpCtxValues.length - 1)] : Infinity;
  const series = new Map();
  for (const r of runs) {
    const rep = cmpData.details.get(r.id);
    if (!rep || !Array.isArray(rep.models_detail)) continue; // legacy runs have no grid
    const { known } = splitTags(r.tags);
    const engine = known.engine || "—";
    const when = dateOf(r);
    for (const m of rep.models_detail) {
      const key = group === "run" ? `${when} · ${engine}` : group === "model" ? m.model : `${m.model} @ ${engine}`;
      for (const c of m.contexts || []) {
        if (+c.context < ctxLo || +c.context > ctxHi) continue;
        for (const l of c.levels || []) {
          if (+l.concurrency < concRange[0] || +l.concurrency > concRange[1]) continue;
          for (const b of l.batches || []) {
            const yv = b[metric];
            if (yv == null || Number.isNaN(+yv)) continue;
            const xv = xMode === "ctx" ? +c.context : +l.concurrency;
            if (!series.has(key)) series.set(key, new Map());
            const sm = series.get(key);
            if (!sm.has(xv)) sm.set(xv, []);
            sm.get(xv).push(+yv);
          }
        }
      }
    }
  }
  return series;
}

function cmpDrawChart(series, xMode) {
  const host = $("#cmp-chart"), legend = $("#cmp-legend");
  host.innerHTML = ""; legend.innerHTML = "";
  if (!series.size) {
    host.innerHTML = '<p class="dim">No concurrency-grid data for the current selection. '
      + "Legacy context-suite runs carry no grid and cannot be charted here.</p>";
    return;
  }
  const data = [...series.entries()].map(([key, sm], i) => ({
    key, color: CMP_COLORS[i % CMP_COLORS.length],
    pts: [...sm.entries()]
      .map(([x, vs]) => ({ x, y: vs.reduce((a, b) => a + b, 0) / vs.length, n: vs.length }))
      .sort((a, b) => a.x - b.x),
  }));
  const xs = [...new Set(data.flatMap((d) => d.pts.map((p) => p.x)))].sort((a, b) => a - b);
  const xAt = new Map(xs.map((v, i) => [v, i]));
  const W = 720, H = 330, L = 62, R = 14, T = 14, B = 42;
  const iw = W - L - R, ih = H - T - B;
  const ymax = Math.max(...data.flatMap((d) => d.pts.map((p) => p.y)), 0);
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
    svg.push(`<polyline points="${d.pts.map((p) => `${x(xAt.get(p.x)).toFixed(1)},${y(p.y).toFixed(1)}`).join(" ")}" fill="none" stroke="${d.color}" stroke-width="2"/>`);
    for (const p of d.pts) {
      svg.push(`<circle cx="${x(xAt.get(p.x)).toFixed(1)}" cy="${y(p.y).toFixed(1)}" r="3" fill="${d.color}">` +
        `<title>${esc(d.key)} — ${esc(lab(p.x))}: ${fmt(p.y, 2)} (mean of ${p.n} batch${p.n === 1 ? "" : "es"})</title></circle>`);
    }
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.innerHTML = `<span class="sw" style="background:${d.color}"></span>${esc(d.key)}`;
    legend.appendChild(chip);
  }
  svg.push("</svg>");
  host.innerHTML = svg.join("");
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
  const runs = cmpData.index.filter((r) => cmpSelected.has(r.id) && cmpRunPasses(r));
  cmpDrawChart(cmpPoints(runs), $("#cmp-x").value);
  cmpRenderSummary(runs);
  cmpRenderProbe(runs);
}

function cmpRender() {
  if (!cmpData) return;
  cmpRenderRunList();
  cmpRenderCharts();
}

for (const id of ["#cmp-warmup", "#cmp-probe-f", "#cmp-metric", "#cmp-x", "#cmp-group"])
  $(id).addEventListener("change", cmpRender);
$("#cmp-refresh").addEventListener("click", () => loadCompare(true));
$("#cmp-all").addEventListener("click", () => {
  for (const r of cmpData.index) cmpSelected.add(r.id);
  cmpRender();
});
$("#cmp-none").addEventListener("click", () => { cmpSelected.clear(); cmpRender(); });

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
