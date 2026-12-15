// Bench GUI — talks to the headless bench API through the same origin
// (nginx proxies /bench /runs /status /config /metrics to the backend).
// Vanilla JS, no build step, no dependencies.

const $ = (s) => document.querySelector(s);
const KEY_STORE = "bench_api_key";
let keyed = false;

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
  $("#p-runs").hidden = b.dataset.t !== "runs";
  if (b.dataset.t === "runs") loadRuns();
});

// ---------- suite toggle ----------
let suite = "context";
document.querySelector(".suite").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-suite]");
  if (!b) return;
  suite = b.dataset.suite;
  for (const x of document.querySelectorAll(".suite button")) x.setAttribute("aria-pressed", String(x === b));
  $("#f-context").hidden = suite !== "context";
  $("#f-parallel").hidden = suite !== "parallel";
});

// ---------- start a run ----------
const fmt = (v, d = 1) => (v == null || Number.isNaN(+v) ? "-" : (+v).toFixed(d));

$("#start").addEventListener("submit", (e) => {
  e.preventDefault();
  const f = Object.fromEntries(new FormData(e.target).entries());
  const body = { suite };
  const list = (k) => (f[k] || "").split(",").map((x) => x.trim()).filter(Boolean).map(Number);
  if (suite === "context") {
    if (f.sizes) body.sizes = list("sizes");
    body.cached = !!f.cached;
  } else {
    if (f.levels) body.levels = list("levels");
    if (f.contexts) body.contexts = list("contexts");
    if (f.warmup !== "") body.warmup = +f.warmup;
  }
  if (f.runs) body.runs = +f.runs;
  if (f.max_tokens) body.max_tokens = +f.max_tokens;
  if (f.tag) body.tag = f.tag.trim();
  body.quick = !!f.quick;
  const msg = $("#msg");
  msg.className = "msg";
  api("bench", { method: "POST", body: JSON.stringify(body) })
    .then((r) => {
      msg.textContent = "Started " + r.id + " — watch the Runs tab.";
      msg.classList.add("ok");
      pollStatus();
    })
    .catch((err) => { msg.textContent = err.message; msg.classList.add("err"); });
});

// ---------- runs list ----------
async function loadRuns() {
  const msg = $("#runs-msg");
  try {
    const runs = await api("runs");
    const tb = $("#runs-table tbody");
    tb.innerHTML = "";
    if (!runs.length) { msg.textContent = "No stored runs yet."; return; }
    msg.textContent = "";
    for (const r of runs) {
      const tr = document.createElement("tr");
      const med = Object.entries(r.medians || {}).map(([c, v]) => `${c}: ${fmt(v.decode_tps)} t/s`).join(" · ");
      tr.innerHTML = `<td>${r.id}</td><td>${r.tag || "-"}</td>` +
        `<td class="state-${(r.state || "").split(" ")[0]}">${r.state}</td>` +
        `<td>${r.finished_at || "-"}</td><td class="dim">${med || "-"}</td>`;
      tr.addEventListener("click", () => showDetail(r.id, tr));
      tb.appendChild(tr);
    }
  } catch (err) {
    if (err.message !== "unauthorized") { msg.textContent = err.message; msg.classList.add("err"); }
  }
}

$("#refresh").addEventListener("click", loadRuns);

// ---------- run detail (report metrics) ----------
function table(cols, rows) {
  const t = document.createElement("table");
  t.innerHTML = "<thead><tr>" + cols.map((c) => `<th>${c}</th>`).join("") + "</tr></thead><tbody>" +
    rows.map((r) => "<tr>" + r.map((c) => `<td>${c}</td>`).join("") + "</tr>").join("") + "</tbody>";
  return t;
}

async function showDetail(id, tr) {
  for (const x of document.querySelectorAll("#runs-table tbody tr")) x.classList.remove("sel");
  if (tr) tr.classList.add("sel");
  const d = $("#detail");
  d.hidden = false;
  d.innerHTML = "<p class='meta'>Loading…</p>";
  let data;
  try {
    data = await api("runs/" + encodeURIComponent(id));
  } catch (err) {
    d.innerHTML = `<p class="meta">${err.message}</p>`;
    return;
  }
  const e = data.entry || {};
  const rep = data.report;
  d.innerHTML = "";
  const h = document.createElement("h3");
  h.textContent = e.id + (e.tag ? " · " + e.tag : "");
  d.appendChild(h);
  const meta = document.createElement("p");
  meta.className = "meta";
  meta.textContent = `state: ${e.state || "-"}   started: ${e.started_at || "-"}   finished: ${e.finished_at || "-"}   exit: ${e.exit_code ?? "-"}   report: ${e.report_file || "-"}`;
  d.appendChild(meta);
  if (!rep) { d.appendChild(Object.assign(document.createElement("p"), { className: "meta", textContent: "No report JSON stored for this run." })); return; }

  if (Array.isArray(rep.runs)) {
    // context suite: one row per timed run
    d.appendChild(table(
      ["Size", "Prompt", "Compl.", "TTFT s", "Prefill t/s", "Decode t/s", "E2E s", "Cached", "Note"],
      rep.runs.map((r) => [r.size_label, r.prompt_tokens ?? "-", r.completion_tokens ?? "-",
        fmt(r.ttft_s, 2), fmt(r.prefill_tps), fmt(r.decode_tps), fmt(r.e2e_s),
        r.cached ? "yes" : "", r.note || ""])));
    if (rep.notes) d.appendChild(Object.assign(document.createElement("p"), { className: "meta", textContent: rep.notes }));
  } else if (Array.isArray(rep.models_detail)) {
    // parallel suite: per model, per context, per concurrency level
    for (const m of rep.models_detail) {
      const h2 = document.createElement("h3");
      h2.textContent = "Model: " + m.model;
      d.appendChild(h2);
      const rows = [];
      for (const c of m.contexts || []) {
        for (const l of c.levels || []) {
          (l.batches || []).forEach((b, i) => rows.push([
            c.context, l.concurrency, i === 0 ? "warm" : "run " + i,
            fmt(b.wall_s), b.requests, b.failed ?? 0, fmt(b.output_tps), fmt(b.total_tps),
            fmt(b.req_s, 2), fmt(b.ttft_p50_s, 2), fmt(b.e2e_p50_s, 2),
            fmt(b.decode_tps_mean), fmt(b.eff_concurrency, 2)]));
        }
      }
      d.appendChild(table(
        ["Ctx", "Conc", "Batch", "Wall s", "Req", "Fail", "Out t/s", "Tot t/s", "Req/s", "TTFT p50", "E2E p50", "Dec t/s", "Eff conc"],
        rows));
    }
    if (rep.notes) d.appendChild(Object.assign(document.createElement("p"), { className: "meta", textContent: rep.notes }));
  } else {
    d.appendChild(Object.assign(document.createElement("p"), { className: "meta", textContent: JSON.stringify(rep, null, 2).slice(0, 4000) }));
  }
}

// ---------- boot ----------
async function boot() {
  try {
    const c = await api("config");
    keyed = !!c.keyed;
    $("#keyed").hidden = !keyed;
    if (keyed && !localStorage.getItem(KEY_STORE)) showAuth();
  } catch { keyed = true; showAuth(); }
  // prefill placeholders from effective config
  try {
    const c = await api("config");
    const f = $("#start");
    if (c.default_sizes) f.sizes.placeholder = c.default_sizes;
    if (c.default_levels) f.levels.placeholder = c.default_levels;
    if (c.default_contexts) f.contexts.placeholder = c.default_contexts;
    if (c.default_warmup) f.warmup.placeholder = c.default_warmup;
    if (c.default_runs) { f.runs.placeholder = c.default_runs; }
    if (c.default_max_tokens) f.max_tokens.placeholder = c.default_max_tokens;
    $("#model").textContent = "bench · " + (c.base_url || "");
  } catch { /* offline */ }
  pollStatus();
  setInterval(pollStatus, 5000);
}
boot();