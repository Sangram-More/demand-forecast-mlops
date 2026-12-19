/* Live sandbox UI. Talks only to /demo/api/* and the production endpoints. */
"use strict";

const API = "/demo/api";
const STORES = ["S01", "S02", "S03"];
const $ = (id) => document.getElementById(id);
const charts = {};
let lastState = null;
let polling = null;

const css = (name) => getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(name).trim();
const storeColor = (s) => css({ S01: "--series-1", S02: "--series-2", S03: "--series-3" }[s]);
const pct = (v, d = 1) => (v == null || Number.isNaN(v) ? "–" : `${(v * 100).toFixed(d)}%`);
const num = (v, d = 2) => (v == null ? "–" : Number(v).toFixed(d));

async function call(path, opts = {}) {
  const res = await fetch(API + path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || res.statusText);
  return body;
}

function setBusy(on, text = "Working…") {
  $("busy").hidden = !on;
  $("busy").textContent = text;
  document.querySelectorAll(".controls button").forEach((b) => (b.disabled = on));
}

async function action(path, body, label) {
  setBusy(true, label);
  try {
    const st = await call(path, { method: "POST", body: JSON.stringify(body || {}) });
    await render(st);
  } catch (e) {
    alert(e.message);
  } finally {
    setBusy(false);
    if (lastState && lastState.job.status === "running") startPolling();
  }
}

/* ── Chart defaults ─────────────────────────────────────────────────────── */
function baseOptions(yFmt) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: { position: "top", align: "end", labels: { color: css("--text-secondary"), boxWidth: 14, boxHeight: 2 } },
      tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${c.raw == null ? "–" : yFmt(c.raw)}` } },
    },
    scales: {
      x: { ticks: { color: css("--text-secondary"), maxRotation: 0, autoSkipPadding: 18 }, grid: { display: false } },
      y: { beginAtZero: true, ticks: { color: css("--text-secondary"), callback: yFmt }, grid: { color: css("--grid") } },
    },
    elements: { line: { borderWidth: 2, tension: 0.15 }, point: { radius: 0, hoverRadius: 5, hitRadius: 10 } },
  };
}

function upsert(key, canvasId, config) {
  if (charts[key]) {
    charts[key].data = config.data;
    charts[key].options = config.options;
    charts[key].update();
  } else {
    charts[key] = new Chart($(canvasId), config);
  }
}

const refLine = (label, data, color, dash = [6, 4]) => ({
  label, data, borderColor: color, borderDash: dash, borderWidth: 1.5, pointRadius: 0, fill: false, spanGaps: true,
});

function table(el, headers, rows) {
  el.innerHTML = `<table><thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows
    .map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`)
    .join("")}</tbody></table>`;
}

/* ── Render ─────────────────────────────────────────────────────────────── */
async function render(st) {
  lastState = st || (await call("/state"));
  st = lastState;
  renderCards(st);
  renderGuide(st);
  renderLoop(st);
  renderEvents(st);
  renderPromotions(st);
  renderPsi(st);
  const weekly = await call("/weekly");
  renderMape(st, weekly);
  await renderSeries();
}

function status(el, kind, text) {
  const icon = { good: "●", warn: "▲", crit: "■" }[kind];
  el.innerHTML = `<span class="status ${kind}"><span aria-hidden="true">${icon}</span>${text}</span>`;
  const card = el.closest(".card");
  if (card) card.dataset.state = kind;
}

function renderLoop(st) {
  const last = st.checks[st.checks.length - 1] || {};
  const f = st.retrain_flag || {};
  const lastEvent = (st.events || [])[0] || {};
  const state = { forecast: "ok", actuals: "ok", monitor: "ok", retrain: "", promote: "" };
  $("lp-actuals").textContent = `week ending ${st.sim_date}`;
  $("lp-monitor").textContent = last.live_mape != null ? `MAPE ${pct(last.live_mape)} · PSI ${num(last.max_psi)}` : "waiting for data";
  $("lp-retrain").textContent = "when flagged";
  $("lp-promote").textContent = st.champion ? `serving v${st.champion.version}` : "";
  if (st.job.status === "running") {
    state.retrain = "active";
    $("lp-retrain").textContent = `training… ${st.job.elapsed}s`;
  } else if (f.retrain_needed) {
    state.monitor = "alert";
    state.retrain = "next";
    $("lp-monitor").textContent = `flag: ${(f.reasons || []).join(" + ")}`;
    $("lp-retrain").textContent = "press Retrain";
  } else if (st.challenger) {
    state.retrain = "ok";
    state.promote = "active";
    $("lp-promote").textContent = `v${st.challenger.version} in shadow`;
  } else if (lastEvent.kind === "decision") {
    state.retrain = "ok";
    state.promote = "ok";
  }
  document.querySelectorAll("#loop li").forEach((li) => { li.className = state[li.dataset.stage] || ""; });
}

function renderCards(st) {
  $("k-date").textContent = st.sim_date;
  $("k-weeks").textContent = `${st.weeks_advanced} of ${st.max_weeks} sandbox weeks used`;
  const c = st.champion;
  $("k-champ").textContent = c ? `v${c.version} · ${c.model_type}` : "loading";
  $("k-champ-mape").textContent = c ? `backtest MAPE ${pct(c.backtest_mape)} · 90% band coverage ${pct(c.interval_coverage_90, 0)}` : "";
  const ch = st.challenger;
  $("k-chal").textContent = ch ? `v${ch.version} · ${ch.model_type}` : "none";
  const last = st.checks[st.checks.length - 1] || {};
  $("k-chal-mape").textContent = ch
    ? last.shadow_mape != null
      ? `live ${pct(last.shadow_mape)} vs champion ${pct(last.champion_paired_mape)} on the same forecasts`
      : "collecting live shadow forecasts"
    : "appears after a rejected promotion";
  if (last.live_mape != null) {
    const bad = last.live_mape > (last.degradation_limit || Infinity);
    status($("k-live"), bad ? "crit" : "good", pct(last.live_mape));
    $("k-live-hint").textContent = `alarm above ${pct(last.degradation_limit)} (1.5× backtest)`;
  } else {
    $("k-live").textContent = "–";
  }
  if (last.max_psi != null) {
    const watch = (last.psi_watch || []).length > 0;
    const drift = (last.reasons || []).includes("drift");
    status($("k-psi"), drift ? "crit" : watch ? "warn" : "good", num(last.max_psi));
    const learned = last.psi_learned || [];
    $("k-psi-hint").textContent = `threshold ${num(last.psi_threshold)}${watch ? ` · above: ${last.psi_watch.join(", ")}` : ""}`
      + (learned.length ? ` (${learned.join(", ")} already in the champion's training data)` : "");
  }
  const f = st.retrain_flag || {};
  if (f.retrain_needed) {
    status($("k-flag"), "crit", "raised");
    $("k-flag-hint").textContent = (f.reasons || []).join(" + ");
  } else {
    status($("k-flag"), "good", "clear");
    $("k-flag-hint").textContent = f.last_decision ? `last retrain: ${f.last_decision}` : "";
  }
}

function renderGuide(st) {
  const f = st.retrain_flag || {};
  let msg;
  if (st.job.status === "running") msg = `⏳ Retraining… ${st.job.elapsed}s. Backtesting ${st.retrain_models} on the latest weeks. On a small free server this takes a few minutes.`;
  else if (f.retrain_needed) msg = `🚨 The monitor raised the retrain flag (${(f.reasons || []).join(" + ")}). Press <b>Retrain</b> to train a challenger and run champion/challenger.`;
  else if (st.pending_shock) msg = `📦 Shock scheduled: ${st.pending_shock.store} ×${st.pending_shock.multiplier}. <b>Advance</b> to see it arrive. The accuracy alarm usually fires first; drift is confirmed a week or two later.`;
  else if (st.challenger) msg = `👥 Challenger v${st.challenger.version} runs in shadow on every request. <b>Advance</b> a week to collect live evidence, then <b>Re-evaluate challenger</b>.`;
  else if (st.weeks_advanced < 6) msg = "👋 Start by advancing a few weeks: accuracy stays near the backtest and drift stays under its threshold.";
  else msg = "Try <b>Schedule shock</b> (e.g. S02 ×1.8), then advance 2–3 weeks and watch both monitors react.";
  $("guide").innerHTML = msg;
}

function renderEvents(st) {
  $("events").innerHTML = st.events
    .map((e) => `<li class="${e.kind}"><div>${escapeHtml(e.text)}</div><div class="meta">simulated ${e.sim_date || ""} · ${e.kind}</div></li>`)
    .join("");
}

function renderPromotions(st) {
  if (!st.promotions.length) {
    $("promotions").innerHTML = '<p class="small">No retraining yet.</p>';
    return;
  }
  table($("promotions"), ["Decision", "Champion → challenger", "MAPE old → new", "Basis"],
    st.promotions.map((p) => [
      p.decision === "promote" ? "✅ promote" : "⏸ keep champion",
      `v${p.old_version ?? "–"} → v${p.new_version}`,
      p.old_mape != null && Number.isFinite(p.old_mape) ? `${pct(p.old_mape)} → ${pct(p.new_mape)}` : "–",
      { paired_out_of_sample: "unseen weeks", recorded_backtest: "recorded backtests" }[p.method] || p.reason || "",
    ]));
}

function renderMape(st, weekly) {
  const champ = weekly.filter((r) => r.role === "champion");
  const weeks = [...new Set(champ.map((r) => r.week))].sort();
  const byKey = Object.fromEntries(champ.map((r) => [`${r.week}|${r.store_id}`, r.mape]));
  // backtest baseline per week: the champion's backtest at the time of that week's check
  const base = {};
  st.checks.forEach((c) => {
    const d = new Date(c.sim_date + "T00:00:00Z");
    d.setUTCDate(d.getUTCDate() - 6);
    base[d.toISOString().slice(0, 10)] = c.baseline_mape;
  });
  const baseline = weeks.map((w) => base[w] ?? null);
  const ds = STORES.map((s) => ({
    label: s, data: weeks.map((w) => byKey[`${w}|${s}`] ?? null), borderColor: storeColor(s), backgroundColor: storeColor(s),
  }));
  ds.push(refLine("backtest", baseline, css("--ref"), [2, 3]));
  ds.push(refLine("alarm (1.5×)", baseline.map((b) => (b == null ? null : b * 1.5)), css("--crit")));
  upsert("mape", "c-mape", { type: "line", data: { labels: weeks.map((w) => w.slice(5)), datasets: ds }, options: baseOptions((v) => pct(v, 0)) });
  table($("t-mape"), ["Week starting", ...STORES, "Backtest"],
    weeks.map((w, i) => [w, ...STORES.map((s) => pct(byKey[`${w}|${s}`])), pct(baseline[i])]));
}

function renderPsi(st) {
  const checks = st.checks;
  const labels = checks.map((c) => c.sim_date.slice(5));
  const ds = STORES.map((s) => ({
    label: s, data: checks.map((c) => c.psi_by_store?.[s] ?? null), borderColor: storeColor(s), backgroundColor: storeColor(s),
  }));
  ds.push(refLine("threshold", checks.map((c) => c.psi_threshold), css("--crit")));
  const opts = baseOptions((v) => num(v, 1));
  upsert("psi", "c-psi", { type: "line", data: { labels, datasets: ds }, options: opts });
  table($("t-psi"), ["Week ending", ...STORES, "Threshold", "Flag"],
    checks.map((c) => [c.sim_date, ...STORES.map((s) => num(c.psi_by_store?.[s])), num(c.psi_threshold), (c.reasons || []).join(" + ")]));
}

async function renderSeries() {
  const sku = $("sel-sku").value || "SKU_001";
  const store = $("sel-store").value;
  let promo = "";
  if ($("chk-promo").checked && lastState) {
    const d = new Date(lastState.sim_date + "T00:00:00Z");
    promo = [3, 4, 5].map((k) => { const x = new Date(d); x.setUTCDate(d.getUTCDate() + k); return x.toISOString().slice(0, 10); }).join(",");
  }
  const s = await call(`/series?sku_id=${sku}&store_id=${store}&promo=${promo}`);
  const fc = s.forecast.forecast;
  const labels = [...s.history.map((h) => h.date), ...fc.map((p) => p.date)];
  const idx = Object.fromEntries(labels.map((d, i) => [d, i]));
  const blank = () => labels.map(() => null);
  const actual = blank(); s.history.forEach((h) => (actual[idx[h.date]] = h.demand));
  const past = blank(); s.past_forecasts.forEach((p) => { if (idx[p.date] != null) past[idx[p.date]] = p.yhat; });
  const yhat = blank(), lo = blank(), hi = blank();
  fc.forEach((p) => { const i = idx[p.date]; yhat[i] = p.predicted_demand; lo[i] = p.lower_bound; hi[i] = p.upper_bound; });
  const champColor = css("--series-1");
  const ds = [
    { label: "actual", data: actual, borderColor: css("--text-primary"), borderWidth: 1.5, pointRadius: 0 },
    { label: "past forecasts", data: past, borderColor: champColor, borderDash: [4, 3], borderWidth: 1.5, spanGaps: false },
    { label: "90% interval", data: hi, borderColor: "transparent", backgroundColor: css("--band"), fill: "+1", pointRadius: 0 },
    { label: "lower", data: lo, borderColor: "transparent", pointRadius: 0, fill: false },
    { label: `forecast (champion v${s.forecast.model_version})`, data: yhat, borderColor: champColor, backgroundColor: champColor },
  ];
  if (s.challenger_forecast) {
    const ch = blank();
    s.challenger_forecast.forecast.forEach((p) => (ch[idx[p.date]] = p.predicted_demand));
    ds.push({ label: `shadow challenger v${s.challenger_forecast.model_version}`, data: ch, borderColor: css("--series-2"), borderDash: [6, 3] });
  }
  const opts = baseOptions((v) => Math.round(v).toLocaleString());
  opts.plugins.legend.labels.filter = (item) => item.text !== "lower";
  opts.plugins.tooltip.filter = (item) => item.dataset.label !== "lower" && item.raw != null;
  opts.scales.y.beginAtZero = false;
  upsert("series", "c-series", { type: "line", data: { labels: labels.map((d) => d.slice(5)), datasets: ds }, options: opts });
  $("series-note").textContent = s.live_mape != null
    ? `Live MAPE for ${sku} @ ${store} over the replayed weeks: ${pct(s.live_mape)}.${promo ? " Forecast includes the what-if promotion." : ""}`
    : "";
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

function startPolling() {
  if (polling) return;
  setBusy(true, "Retraining…");
  polling = setInterval(async () => {
    const st = await call("/state");
    if (st.job.status !== "running") {
      clearInterval(polling);
      polling = null;
      setBusy(false);
      await render(st);
    } else {
      renderGuide(st);
      renderLoop(st);
      $("busy").textContent = `Retraining… ${st.job.elapsed}s`;
    }
  }, 2000);
}

/* ── Theme ──────────────────────────────────────────────────────────────── */
const isDark = () => {
  const t = document.documentElement.dataset.theme;
  return t ? t === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
};

function updateThemeButton() {
  // The button names the theme you switch *to*.
  $("theme-toggle").textContent = isDark() ? "☀️ Light" : "🌙 Dark";
  $("theme-toggle").setAttribute("aria-label", isDark() ? "Switch to light mode" : "Switch to dark mode");
}

function rethemeCharts() {
  // Chart colors are read from CSS variables, so rebuild the charts in the new palette.
  Object.keys(charts).forEach((k) => { charts[k].destroy(); delete charts[k]; });
  if (lastState) render(lastState).catch(() => {});
}

function toggleTheme() {
  const next = isDark() ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("theme", next); } catch (e) { /* private mode */ }
  updateThemeButton();
  rethemeCharts();
}

/* ── Wire up ────────────────────────────────────────────────────────────── */
function init() {
  updateThemeButton();
  $("theme-toggle").onclick = toggleTheme;
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    if (!document.documentElement.dataset.theme) { updateThemeButton(); rethemeCharts(); }
  });
  for (let i = 1; i <= 20; i++) {
    const v = `SKU_${String(i).padStart(3, "0")}`;
    $("sel-sku").insertAdjacentHTML("beforeend", `<option>${v}</option>`);
  }
  $("sel-sku").value = "SKU_004";
  $("btn-adv1").onclick = () => action("/advance", { weeks: 1 }, "Simulating a week…");
  $("btn-adv4").onclick = () => action("/advance", { weeks: 4 }, "Simulating 4 weeks…");
  $("btn-shock").onclick = () => action("/shock", { store_id: $("shock-store").value, multiplier: Number($("shock-mult").value) }, "Scheduling…");
  $("btn-retrain").onclick = () => action("/retrain", {}, "Starting retraining…");
  $("btn-promote").onclick = () => action("/promote", {}, "Evaluating…");
  $("btn-reset").onclick = () => { if (confirm("Reset the shared sandbox to its initial state?")) action("/reset", {}, "Resetting…"); };
  $("shock-mult").oninput = (e) => ($("shock-mult-out").textContent = Number(e.target.value).toFixed(1));
  ["sel-sku", "sel-store", "chk-promo"].forEach((id) => ($(id).onchange = () => renderSeries().catch((e) => alert(e.message))));
  render().then(() => { if (lastState.job.status === "running") startPolling(); }).catch((e) => ($("guide").textContent = `Could not load: ${e.message}`));
}

document.addEventListener("DOMContentLoaded", init);
