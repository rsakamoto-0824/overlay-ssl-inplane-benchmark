// 画面の操作とサーバー（/api）とのやり取り
"use strict";

const POLL_INTERVAL_MS = 1000;
const TOAST_MS = 5000;
const $ = (id) => document.getElementById(id);
const S = { options: null, prep: null, results: null, progress: null, selectedKey: null, pollTimer: null };

// ---------- 共通 ----------
async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `通信エラー (${res.status})`);
  return body;
}
const postJson = (path, data) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

function toast(message, isError = false) {
  const t = $("toast");
  t.textContent = message;
  t.className = "toast" + (isError ? " error" : "");
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.hidden = true), isError ? TOAST_MS * 2 : TOAST_MS);
}

async function withBusy(button, fn) {
  button.disabled = true;
  try { await fn(); } catch (e) { toast(e.message, true); } finally { button.disabled = false; }
}

function showTab(name) {
  document.querySelectorAll("#steps button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${name}`));
  requestAnimationFrame(redrawVisible);
}

const num = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v) ? "—" : typeof v === "number" ? (Number.isInteger(v) ? v : v.toFixed(d)) : v);

function renderTable(table, rows, columns, opts = {}) {
  if (!rows || !rows.length) { table.innerHTML = "<tr><td class='left muted'>データがありません</td></tr>"; return; }
  const cols = columns || Object.keys(rows[0]).map((k) => ({ key: k, label: k }));
  const head = "<tr>" + cols.map((c) => `<th class="${c.left ? "left" : ""}">${Charts.esc(c.label)}</th>`).join("") + "</tr>";
  const body = rows.map((r, i) => {
    const cls = [opts.selectable ? "selectable" : "", opts.selected && opts.selected(r) ? "selected" : ""].join(" ");
    return `<tr class="${cls}" data-i="${i}">` + cols.map((c) => {
      const v = c.render ? c.render(r) : Charts.esc(num(r[c.key], c.digits ?? 3));
      return `<td class="${c.left ? "left" : ""} ${c.cls ? c.cls(r) : ""}">${v}</td>`;
    }).join("") + "</tr>";
  }).join("");
  table.innerHTML = head + body;
  if (opts.onClick) table.querySelectorAll("tr.selectable").forEach((tr) => (tr.onclick = () => opts.onClick(rows[+tr.dataset.i])));
}

const kpi = (k, v) => `<div class="kpi"><div class="v">${Charts.esc(v)}</div><div class="k">${Charts.esc(k)}</div></div>`;

// ---------- 1. 読み込み ----------
function showLoaded(r) {
  $("load-result").hidden = false;
  $("load-summary").innerHTML = kpi("読込元", r.source) + kpi("行数", r.rows.toLocaleString()) + kpi("Wafer 数", r.wafers);
  renderTable($("load-preview"), r.preview);
  $("prep-result").hidden = true;
  toast("読み込みました。次に「2. 前処理」を実行してください。");
}

$("btn-load-excel").onclick = (e) => withBusy(e.target, async () => {
  const f = $("excel-file").files[0];
  if (!f) throw new Error("Excel ファイルを選んでください。");
  const fd = new FormData();
  fd.append("file", f);
  showLoaded(await api("/api/load/excel", { method: "POST", body: fd }));
});
$("btn-load-odbc").onclick = (e) => withBusy(e.target, async () => showLoaded(await postJson("/api/load/odbc", { sql: $("sql").value })));
$("btn-load-demo").onclick = (e) => withBusy(e.target, async () => showLoaded(await postJson("/api/load/demo", { wafers: +$("demo-wafers").value })));

// ---------- 2. 前処理 ----------
const LOG_LABELS = {
  input_rows: "入力行数", dropped_bad_coordinate_rows: "座標が読めない行", invalid_status_x: "未計測 X（Sts≠0）",
  invalid_status_y: "未計測 Y（Sts≠0）", radius_mismatch_rows: "Radius 不一致行", outside_wafer_rows: "r≥150 mm で除外",
  duplicate_rows_merged: "重複を平均した行", wafers: "Wafer 数（前処理前）", shots: "Shot 数", marks_per_shot: "Shot あたり Mark 数",
  points_after_merge: "点数（重複処理後）", outlier_points: "異常値として除外", wafers_used: "使う Wafer 数",
};

$("btn-preprocess").onclick = (e) => withBusy(e.target, async () => {
  const r = await postJson("/api/preprocess", {
    outlier_method: $("outlier-method").value, outlier_z: +$("outlier-z").value,
    abs_limit_nm: +$("abs-limit").value, min_valid_ratio: +$("min-valid").value,
  });
  S.prep = r;
  $("prep-result").hidden = false;
  const log = r.log;
  $("prep-log").innerHTML = Object.entries(LOG_LABELS).filter(([k]) => k in log).map(([k, l]) => kpi(l, Number(log[k]).toLocaleString())).join("")
    + (log.dropped_sparse_wafers && log.dropped_sparse_wafers.length ? kpi("有効点が少なく除外した Wafer", log.dropped_sparse_wafers.join(", ")) : "");
  renderTable($("prep-summary"), r.summary);
  $("outlier-count").textContent = `（${r.n_outliers} 点${r.n_outliers > r.outliers.length ? `、先頭 ${r.outliers.length} 点を表示` : ""}）`;
  renderTable($("prep-outliers"), r.outliers);
  $("prep-wafer").innerHTML = r.summary.map((s) => `<option>${Charts.esc(s.Wafer)}</option>`).join("");
  await drawPrepMap();
  toast("前処理が終わりました。");
});

async function drawPrepMap() {
  const wafer = $("prep-wafer").value;
  if (!wafer) return;
  const m = await api(`/api/wafer_map?wafer=${encodeURIComponent(wafer)}`);
  S.prepMap = m;
  paintPrepMap();
}
function paintPrepMap() {
  const m = S.prepMap;
  if (!m || $("tab-prep").classList.contains("active") === false) return;
  const cross = m.outliers.map((o) => ({ x: o.x_mm, y: o.y_mm, label: `Shot ${o.shotNo} Mark ${o.markIndex} ${o.axis} = ${o.value_nm.toFixed(2)} nm（z=${(o.robust_z ?? NaN).toFixed?.(1) ?? "—"}）` }));
  Charts.waferMap($("prep-map"), { x: m.x, y: m.y, dx: m.dx, dy: m.dy, view: $("prep-view").value, cross,
    tooltipExtra: (i) => `<br>スキャン方向 ${m.direction[i] > 0 ? "1" : m.direction[i] < 0 ? "2" : "不明"}` });
}
$("prep-wafer").onchange = () => drawPrepMap().catch((e) => toast(e.message, true));
$("prep-view").onchange = paintPrepMap;

// ---------- 3. 分割・条件 ----------
function splitBody() {
  return { unit: $("split-unit").value, train_ratio: +$("train-ratio").value, val_ratio: +$("val-ratio").value, seed: +$("split-seed").value };
}
const SPLIT_LABEL = { train: "学習", val: "検証", test: "テスト" };
$("btn-split").onclick = (e) => withBusy(e.target, async () => {
  const r = await postJson("/api/split", splitBody());
  $("split-counts").innerHTML = ["train", "val", "test"].map((k) => {
    const c = r.counts.find((x) => x.split === k) || { wafers: 0, lots: 0 };
    return kpi(`${SPLIT_LABEL[k]}（Lot ${c.lots}）`, `${c.wafers} 枚`);
  }).join("");
});

function checkboxes(container, dict, checkedKeys, name) {
  container.innerHTML = Object.entries(dict).map(([k, label]) =>
    `<label><input type="checkbox" name="${name}" value="${k}" ${checkedKeys.includes(k) ? "checked" : ""}> ${Charts.esc(label)}</label>`).join("");
  container.querySelectorAll("input").forEach((i) => (i.onchange = updateCondCount));
}
const checked = (name) => [...document.querySelectorAll(`input[name="${name}"]:checked`)].map((i) => i.value);
function scanOptions() {
  const out = [];
  if ($("scan-off").checked) out.push(false);
  if ($("scan-on").checked) out.push(true);
  return out;
}
function updateCondCount() {
  const n = checked("rep").length * checked("model").length * checked("mask").length * scanOptions().length;
  $("cond-count").textContent = `学習する条件の数：${n}（＋参考の従来法）`;
}
$("scan-off").onchange = updateCondCount;
$("scan-on").onchange = updateCondCount;

$("btn-train").onclick = (e) => withBusy(e.target, async () => {
  const body = {
    representations: checked("rep"), models: checked("model"), mask_modes: checked("mask"), scan_options: scanOptions(),
    split: splitBody(),
    train: {
      epochs: +$("epochs").value, patience: +$("patience").value, batch_size: +$("batch").value,
      learning_rate: +$("lr").value, weight_decay: +$("wd").value, hidden_dim: +$("hidden").value,
      pt_blocks: +$("pt-blocks").value, pt_neighbors: +$("pt-k").value, unet_base_channels: +$("unet-ch").value,
      unet_depth: +$("unet-depth").value, mask_ratio: +$("mask-ratio").value, eval_repeats: +$("eval-repeats").value,
      seed: +$("train-seed").value,
    },
  };
  await postJson("/api/train", body);
  S.selectedKey = null;
  S.userSelected = false;
  showTab("train");
  startPolling();
});

// ---------- 4. 学習状況 ----------
const STATUS_LABEL = { idle: "待機中", running: "学習中", done: "完了", stopped: "中止", error: "エラー" };
function startPolling() {
  clearInterval(S.pollTimer);
  S.pollTimer = setInterval(poll, POLL_INTERVAL_MS);
  poll();
}
async function poll() {
  let p;
  try { p = await api("/api/progress"); } catch { return; }
  S.progress = p;
  const chip = $("status-chip");
  chip.textContent = STATUS_LABEL[p.status] || p.status;
  chip.className = "chip " + p.status;
  renderProgress(p);
  if (p.status !== "running") {
    clearInterval(S.pollTimer);
    if (p.status === "done") { await loadResults(); toast("学習と評価が終わりました。「5. 結果」で確認できます。"); }
    else if (p.message) toast(p.message, p.status === "error");
  }
}

function renderProgress(p) {
  const keys = p.order || [];
  const done = keys.filter((k) => p.conditions[k].status === "done").length;
  const cur = p.current && p.conditions[p.current];
  const last = cur && cur.history.length ? cur.history[cur.history.length - 1] : null;
  const frac = p.n_conditions ? (done + (cur && cur.status === "running" && last ? last.epoch / last.max_epochs : 0)) / p.n_conditions : 0;
  $("progress-all").style.width = `${Math.min(100, frac * 100).toFixed(1)}%`;
  const eta = frac > 0.02 && p.status === "running" ? `、残り目安 ${Math.round((p.elapsed_seconds / frac - p.elapsed_seconds) / 60)} 分（早期終了でもっと短くなります）` : "";
  $("progress-text").textContent = `条件 ${done} / ${p.n_conditions} 完了` +
    (cur && cur.status === "running" && last ? `｜実行中：${cur.label}（エポック ${last.epoch} / 最大 ${last.max_epochs}）` : "") +
    (p.elapsed_seconds != null ? `｜経過 ${Math.round(p.elapsed_seconds)} 秒${eta}` : "") + (p.message ? `｜${p.message}` : "");
  // 利用者が行を選ぶまでは、実行中の条件を自動で表示する
  if (!S.userSelected || !p.conditions[S.selectedKey]) S.selectedKey = p.current;
  const rows = keys.map((k) => {
    const c = p.conditions[k];
    const h = c.history;
    const best = h.length ? h.reduce((a, b) => ((b.val_rmse_x_nm + b.val_rmse_y_nm) < (a.val_rmse_x_nm + a.val_rmse_y_nm) ? b : a)) : null;
    return { key: k, label: c.label, status: c.status === "done" ? "完了" : "学習中", params: c.parameters,
      epochs: h.length, best_epoch: best ? best.epoch : null, vx: best ? best.val_rmse_x_nm : null, vy: best ? best.val_rmse_y_nm : null,
      sec: h.reduce((a, b) => a + b.seconds, 0), spark: h.map((r) => (r.val_rmse_x_nm + r.val_rmse_y_nm) / 2) };
  });
  renderTable($("cond-table"), rows, [
    { key: "label", label: "条件", left: true },
    { key: "status", label: "状態", left: true },
    { key: "params", label: "パラメータ数", render: (r) => r.params.toLocaleString() },
    { key: "epochs", label: "エポック" },
    { key: "best_epoch", label: "最良エポック" },
    { key: "vx", label: "検証RMSE X (nm)" },
    { key: "vy", label: "検証RMSE Y (nm)" },
    { key: "sec", label: "学習時間 (秒)", digits: 0 },
    { key: "spark", label: "検証RMSEの推移", render: () => `<canvas class="spark" width="120" height="22" style="width:120px;height:22px"></canvas>` },
  ], { selectable: true, selected: (r) => r.key === S.selectedKey, onClick: (r) => { S.selectedKey = r.key; S.userSelected = true; renderProgress(S.progress); } });
  $("cond-table").querySelectorAll("canvas.spark").forEach((cv, i) => Charts.sparkline(cv, rows[i].spark, Charts.series(0)));
  drawTrainCharts();
}

function drawTrainCharts() {
  if (!$("tab-train").classList.contains("active")) return;
  const p = S.progress;
  const c = p && S.selectedKey && p.conditions[S.selectedKey];
  const ids = ["chart-loss", "chart-val", "chart-lr", "chart-grad"];
  if (!c) { ids.forEach((id) => Charts.drawEmpty($(id), "学習を開始すると表示されます")); return; }
  const h = c.history;
  const pts = (f) => h.map((r) => [r.epoch, r[f]]);
  const bestEpoch = h.length ? h[h.length - 1].best_epoch : null;
  $("train-cond-label").textContent = `表示中：${c.label}`;
  Charts.line($("chart-loss"), { xLabel: "エポック", logY: true,
    series: [{ name: "学習損失", color: Charts.series(0), points: pts("train_loss") }, { name: "検証損失", color: Charts.series(1), points: pts("val_loss") }] });
  Charts.line($("chart-val"), { xLabel: "エポック", yLabel: "nm", vline: bestEpoch,
    series: [{ name: "X", color: Charts.series(0), points: pts("val_rmse_x_nm") }, { name: "Y", color: Charts.series(1), points: pts("val_rmse_y_nm") }] });
  Charts.line($("chart-lr"), { xLabel: "エポック", series: [{ name: "学習率", color: Charts.series(0), points: pts("lr") }] });
  Charts.line($("chart-grad"), { xLabel: "エポック", logY: true, series: [{ name: "勾配ノルム", color: Charts.series(0), points: pts("grad_norm") }] });
}

$("btn-stop").onclick = (e) => withBusy(e.target, async () => { await postJson("/api/stop", {}); toast("中止を受け付けました（今のエポックが終わると止まります）。"); });

// ---------- 5. 結果 ----------
async function loadResults() {
  const r = await api("/api/results");
  S.results = r;
  $("saved-to").textContent = r.saved_to ? `保存先：${r.saved_to}` : "";
  const rows = [...r.summary].sort((a, b) => a.rmse_mean_nm - b.rmse_mean_nm);
  const bestX = Math.min(...rows.map((x) => x.rmse_x_nm)), bestY = Math.min(...rows.map((x) => x.rmse_y_nm));
  renderTable($("result-table"), rows, [
    { key: "label", label: "条件", left: true },
    { key: "rmse_x_nm", label: "RMSE X (nm)", cls: (x) => (x.rmse_x_nm === bestX ? "best" : "") },
    { key: "rmse_y_nm", label: "RMSE Y (nm)", cls: (x) => (x.rmse_y_nm === bestY ? "best" : "") },
    { key: "rmse_mean_nm", label: "平均 (nm)" },
    { key: "mae_x_nm", label: "MAE X" }, { key: "mae_y_nm", label: "MAE Y" },
    { key: "r2_x", label: "R² X" }, { key: "r2_y", label: "R² Y" },
    { key: "n_x", label: "評価点数 X" },
    { key: "parameters", label: "パラメータ数", render: (x) => x.parameters.toLocaleString() },
    { key: "best_epoch", label: "最良エポック" }, { key: "train_seconds", label: "学習時間 (秒)", digits: 1 },
  ]);
  $("map-cond").innerHTML = rows.map((x) => `<option value="${Charts.esc(x.condition)}">${Charts.esc(x.label)}</option>`).join("");
  $("map-wafer").innerHTML = r.test_wafers.map((w) => `<option>${Charts.esc(w)}</option>`).join("");
  S.resultRows = rows;
  redrawResults();
  await drawResultMaps();
}

function redrawResults() {
  if (!S.results || !$("tab-result").classList.contains("active")) return;
  const rows = S.resultRows;
  Charts.hbar($("chart-rmse"), { categories: rows.map((x) => x.label), xLabel: "RMSE (nm)",
    series: [{ name: "X", color: Charts.series(0), values: rows.map((x) => x.rmse_x_nm) },
             { name: "Y", color: Charts.series(1), values: rows.map((x) => x.rmse_y_nm) }] });
  const perWafer = S.results.per_wafer;
  Charts.box($("chart-box"), { categories: rows.map((x) => x.label), xLabel: "Wafer ごとの RMSE (nm)",
    values: rows.map((x) => perWafer.filter((p) => p.condition === x.condition).map((p) => (p.rmse_x_nm + p.rmse_y_nm) / 2)) });
  paintResultMaps();
}

async function drawResultMaps() {
  const cond = $("map-cond").value, wafer = $("map-wafer").value;
  if (!cond || !wafer) return;
  S.resultMap = await api(`/api/result_map?condition=${encodeURIComponent(cond)}&wafer=${encodeURIComponent(wafer)}`);
  paintResultMaps();
}
function paintResultMaps() {
  const m = S.resultMap;
  if (!m || !$("tab-result").classList.contains("active")) return;
  const view = $("map-view").value;
  const errX = m.pred_dx.map((v, i) => (m.hidden[i] && Number.isFinite(m.true_dx[i]) ? v - m.true_dx[i] : NaN));
  const errY = m.pred_dy.map((v, i) => (m.hidden[i] && Number.isFinite(m.true_dy[i]) ? v - m.true_dy[i] : NaN));
  const base = { x: m.x, y: m.y, view, ring: m.hidden };
  const t = Charts.waferMap($("map-true"), { ...base, dx: m.true_dx, dy: m.true_dy });
  const shared = view === "vector" ? { vectorScale: t.usedVectorScale } : { colorLimit: t.usedColorLimit };
  Charts.waferMap($("map-pred"), { ...base, dx: m.pred_dx, dy: m.pred_dy, ...shared });
  // 誤差は、ベクトルでは実測と同じ倍率（大きさを比べるため）、色では誤差だけの範囲で表示
  const errScale = view === "vector" ? shared : {};
  Charts.waferMap($("map-err"), { ...base, dx: errX, dy: errY, onlyRing: true, ...errScale,
    tooltipExtra: (i) => `<br>実測 X ${num(m.true_dx[i], 2)} / Y ${num(m.true_dy[i], 2)}<br>推定 X ${num(m.pred_dx[i], 2)} / Y ${num(m.pred_dy[i], 2)}` });
}
$("map-cond").onchange = () => drawResultMaps().catch((e) => toast(e.message, true));
$("map-wafer").onchange = () => drawResultMaps().catch((e) => toast(e.message, true));
$("map-view").onchange = paintResultMaps;
$("btn-export").onclick = (e) => withBusy(e.target, async () => {
  const r = await postJson("/api/export", {});
  $("saved-to").textContent = `保存先：${r.saved_to}`;
  toast(`保存しました：${r.saved_to}`);
});

// ---------- 再描画と初期化 ----------
function redrawVisible() {
  paintPrepMap();
  drawTrainCharts();
  redrawResults();
}
let resizeTimer;
window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(redrawVisible, 150); });
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redrawVisible);
document.querySelectorAll("#steps button").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));

(async function init() {
  try {
    S.options = await api("/api/options");
    const d = S.options.defaults;
    checkboxes($("opt-rep"), S.options.representations, d.representations, "rep");
    checkboxes($("opt-model"), S.options.models, d.models, "model");
    checkboxes($("opt-mask"), S.options.mask_modes, d.mask_modes, "mask");
    updateCondCount();
    const p = await api("/api/progress");
    if (p.status === "running") { showTab("train"); startPolling(); }
    else if (p.status === "done") { S.progress = p; renderProgress(p); await loadResults(); }
  } catch (e) {
    toast("サーバーに接続できません: " + e.message, true);
  }
})();
