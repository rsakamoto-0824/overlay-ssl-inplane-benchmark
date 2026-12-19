// 画面の操作とサーバー（/api）とのやり取り
"use strict";

const POLL_INTERVAL_MS = 1000;
const TOAST_MS = 5000;
const CHART_ROW_PX = 40;          // 横棒・箱ひげ図の1行の高さ
const CHART_BASE_PX = 56;
const MEAN_MAP = "__mean__", STD_MAP = "__std__";
const $ = (id) => document.getElementById(id);
const S = { options: null, prep: null, prepMap: null, results: null, progress: null, selectedKey: null, userSelected: false,
  pollTimer: null, histories: {}, maps: null };

// ---------- 共通 ----------
async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof body.detail === "string" ? body.detail : `通信エラー (${res.status})`);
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
  const label = button.textContent;
  button.disabled = true;
  button.textContent = "処理中…";
  try { await fn(); } catch (e) { toast(e.message, true); } finally { button.disabled = false; button.textContent = label; }
}
const onClick = (id, fn) => { $(id).onclick = (e) => withBusy(e.currentTarget, fn); };
const isActive = (name) => $(`tab-${name}`).classList.contains("active");

function showTab(name) {
  document.querySelectorAll("#steps button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${name}`));
  window.scrollTo(0, 0);
  requestAnimationFrame(redrawVisible);
}

const num = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v) ? "—" : typeof v === "number" ? (Number.isInteger(v) ? v.toLocaleString() : v.toFixed(d)) : v);
const percent = (v, d = 1) => (v === null || v === undefined ? "—" : `${v > 0 ? "+" : ""}${v.toFixed(d)}%`);

function renderTable(table, rows, columns, opts = {}) {
  if (!rows || !rows.length) { table.innerHTML = "<tr><td class='left muted'>データがありません</td></tr>"; return; }
  const cols = columns || Object.keys(rows[0]).map((k) => ({ key: k, label: k }));
  const head = "<thead><tr>" + cols.map((c) => `<th class="${c.left ? "left" : ""}">${Charts.esc(c.label)}</th>`).join("") + "</tr></thead>";
  const body = rows.map((r, i) => {
    const selected = opts.selected && opts.selected(r);
    const attrs = opts.onClick ? ` class="selectable${selected ? " selected" : ""}" tabindex="0" aria-selected="${!!selected}"` : "";
    return `<tr data-i="${i}"${attrs}>` + cols.map((c) => {
      const v = c.render ? c.render(r) : Charts.esc(num(r[c.key], c.digits ?? 3));
      return `<td class="${c.left ? "left" : ""} ${c.cls ? c.cls(r) : ""}">${v}</td>`;
    }).join("") + "</tr>";
  }).join("");
  table.innerHTML = head + `<tbody>${body}</tbody>`;
  if (opts.onClick) table.querySelectorAll("tr.selectable").forEach((tr) => {
    tr.onclick = () => opts.onClick(rows[+tr.dataset.i]);
    tr.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); tr.click(); } };
  });
}
const kpi = (k, v) => `<div class="kpi"><div class="v">${Charts.esc(v)}</div><div class="k">${Charts.esc(k)}</div></div>`;

// ---------- 手法の色と線：同じモデルはどの図でも同じ色 ----------
function methodStyle(row) {
  if (row.kind === "gpr") {
    if (row.model === S.options.gpr_benchmark) return { color: Charts.css("--reference"), width: 3 };
    return { color: Charts.css("--reference-2"), width: 2, dash: row.model === "gpr_additive" ? [3, 3] : [8, 4] };
  }
  if (row.kind === "ensemble") return { color: Charts.css("--ensemble"), width: 3, dash: row.model === "ens_nn" ? [2, 3] : [] };
  return { color: Charts.series(Object.keys(S.options.models).indexOf(row.model)), width: 2, dash: row.regime === "scratch" ? [5, 4] : [] };
}

// ---------- 1. 読み込み ----------
function showLoaded(r) {
  $("load-result").hidden = false;
  $("load-summary").innerHTML = kpi("読込元", r.source) + kpi("行数", r.rows.toLocaleString()) + kpi("Wafer 数", r.wafers);
  renderTable($("load-preview"), r.preview);
  $("prep-result").hidden = true;
  S.prepMap = null;
  toast("読み込みました。次に「2. 前処理・面内傾向」を実行してください。");
}
document.querySelectorAll('input[name="source"]').forEach((radio) => {
  radio.onchange = () => ["demo", "excel", "odbc"].forEach((k) => { $(`source-${k}`).hidden = k !== radio.value; });
});
const demoBody = () => ({ scenario: $("demo-scenario").value, wafers: +$("demo-wafers").value, shared_ratio: +$("demo-shared").value, seed: +$("demo-seed").value });
onClick("btn-load-demo", async () => showLoaded(await postJson("/api/load/demo", demoBody())));
onClick("btn-demo-excel", async () => toast(`保存しました：${(await postJson("/api/demo_excel", demoBody())).saved_to}`));
onClick("btn-load-excel", async () => {
  const f = $("excel-file").files[0];
  if (!f) throw new Error("Excel ファイルを選んでください。");
  const fd = new FormData();
  fd.append("file", f);
  fd.append("sheet", $("excel-sheet").value);
  showLoaded(await api("/api/load/excel", { method: "POST", body: fd }));
});
onClick("btn-load-odbc", async () => showLoaded(await postJson("/api/load/odbc", { sql: $("sql").value, dsn: $("odbc-dsn").value })));

async function refreshSaved() {
  const { results } = await api("/api/saved");
  $("saved-card").hidden = !results.length;
  $("saved-list").innerHTML = results.map((r) => `<option value="${Charts.esc(r.name)}">${Charts.esc(`${r.name}｜${r.source}｜最良 ${r.best}`)}</option>`).join("");
}
onClick("btn-open-saved", async () => {
  await postJson("/api/saved/open", { name: $("saved-list").value });
  Object.assign(S, { selectedKey: null, userSelected: false, histories: {}, maps: null });
  await fetchProgress();
  await loadResults();
  showTab("result");
});

function setupOdbc(odbc) {
  const env = `環境変数 OVL_ODBC_CONN の接続文字列${odbc.env_ready ? "" : "（未設定）"}`;
  $("odbc-dsn").innerHTML = `<option value="">${env}</option>` + odbc.sources.map((s) => `<option value="${Charts.esc(s)}">データソース（DSN）：${Charts.esc(s)}</option>`).join("");
  if (!odbc.env_ready && odbc.sources.length) $("odbc-dsn").selectedIndex = 1;
  $("odbc-note").textContent = odbc.error
    ? `この PC では ODBC を使えません（${odbc.error}）。ODBC ドライバーの導入が必要です。`
    : "データソース（DSN）は Windows の「ODBC データ ソース」で登録したもので、Windows 認証で接続します。パスワードが必要な接続は、環境変数 OVL_ODBC_CONN に接続文字列を設定してください。";
}

// ---------- 2. 前処理 ----------
const LOG_LABELS = {
  input_rows: "入力行数", dropped_bad_coordinate_rows: "座標が読めない行", invalid_status_x: "未計測 X",
  invalid_status_y: "未計測 Y", radius_mismatch_rows: "Radius が合わない行", outside_wafer_rows: "150 mm 以上で除外",
  duplicate_rows_merged: "重複を平均した行", shots: "Shot 数", marks_per_shot: "Shot あたりの Mark 数",
  outlier_points: "異常値として除外", wafers: "Wafer 数（前処理前）", wafers_used: "使う Wafer 数",
};
onClick("btn-preprocess", async () => {
  const r = await postJson("/api/preprocess", {
    outlier_method: $("outlier-method").value, outlier_z: +$("outlier-z").value,
    abs_limit_nm: +$("abs-limit").value, min_valid_ratio: +$("min-valid").value,
  });
  S.prep = r;
  $("prep-result").hidden = false;
  const log = r.log, dropped = log.dropped_sparse_wafers || [];
  $("prep-log").innerHTML = Object.entries(LOG_LABELS).filter(([k]) => k in log).map(([k, l]) => kpi(l, Number(log[k]).toLocaleString())).join("")
    + (dropped.length ? kpi("有効点が少なく除いた Wafer", dropped.join(", ")) : "");
  renderTable($("prep-summary"), r.summary);
  $("outlier-count").textContent = `（${r.n_outliers} 点${r.n_outliers > r.outliers.length ? `、先頭 ${r.outliers.length} 点を表示` : ""}）`;
  renderTable($("prep-outliers"), r.outliers);
  $("prep-wafer").innerHTML = `<option value="${MEAN_MAP}">全 Wafer の平均</option><option value="${STD_MAP}">全 Wafer の標準偏差</option>`
    + r.summary.map((s) => `<option>${Charts.esc(s.Wafer)}</option>`).join("");
  $("prep-wafer").value = r.summary[0].Wafer;
  await drawPrepMap();
  toast("前処理が終わりました。面内傾向を確かめたら「3. 比較の条件」へ進んでください。");
});

async function drawPrepMap() {
  S.prepMap = await api(`/api/wafer_map?wafer=${encodeURIComponent($("prep-wafer").value)}`);
  paintPrepMap();
}
function paintPrepMap() {
  const m = S.prepMap;
  if (!m || !isActive("prep")) return;
  const sequential = m.wafer === STD_MAP;
  const limit = Charts.robustLimit([...m.dx, ...m.dy].filter((v) => v !== null));
  ["vector", "dx", "dy"].forEach((view) => {
    const canvas = $(`prep-map-${view}`);
    if (view === "vector" && sequential) { Charts.drawEmpty(canvas, "標準偏差は X・Y の図で表示します"); return; }
    const cross = m.outliers.filter((o) => view === "vector" || `d${o.axis.toLowerCase()}` === view)
      .map((o) => ({ x: o.x_mm, y: o.y_mm, label: `Shot ${o.shotNo} Mark ${o.markIndex} ${o.axis} = ${num(o.value_nm, 2)} nm` }));
    Charts.waferMap(canvas, { ...m, view, cross, sequential, colorLimit: limit,
      tooltipExtra: (i) => (m.direction ? `<br>スキャン方向 ${m.direction[i] > 0 ? "1" : m.direction[i] < 0 ? "2" : "不明"}` : "") });
  });
}
$("prep-wafer").onchange = () => drawPrepMap().catch((e) => toast(e.message, true));

// ---------- 3. 条件 ----------
const splitBody = () => ({ unit: $("split-unit").value, train_ratio: +$("train-ratio").value, val_ratio: +$("val-ratio").value, seed: +$("split-seed").value });
const SPLIT_LABEL = { train: "学習", val: "検証", test: "テスト" };
onClick("btn-split", async () => {
  const r = await postJson("/api/split", splitBody());
  $("split-counts").innerHTML = Object.entries(SPLIT_LABEL).map(([k, label]) => {
    const c = r.counts.find((x) => x.split === k) || { wafers: 0, lots: 0 };
    return kpi(`${label}（${c.lots} Lot）`, `${c.wafers} 枚`);
  }).join("");
});

function checkboxes(containerId, dict, checkedKeys, name, locked = []) {
  $(containerId).innerHTML = Object.entries(dict).map(([k, label]) =>
    `<label><input type="checkbox" name="${name}" value="${k}" ${checkedKeys.includes(k) ? "checked" : ""} ${locked.includes(k) ? "disabled" : ""}> ${Charts.esc(label)}${locked.includes(k) ? "（基準）" : ""}</label>`).join("");
  $(containerId).querySelectorAll("input").forEach((i) => (i.onchange = updateCondCount));
}
const checked = (name) => [...document.querySelectorAll(`input[name="${name}"]:checked`)].map((i) => i.value);
const scanOptions = () => [["scan-on", true], ["scan-off", false]].filter(([id]) => $(id).checked).map(([, v]) => v);
function updateCondCount() {
  const n = checked("rep").length * checked("model").length * checked("mask").length * checked("regime").length * checked("norm").length * scanOptions().length;
  $("cond-count").textContent = `学習する組み合わせ：${n} 通り。すべて順番に学習します（「学習の繰り返し」と「データ量の評価」で回数が増えます）。`;
  Params.showModels(checked("model"));
}
$("scan-off").onchange = updateCondCount;
$("scan-on").onchange = updateCondCount;
onClick("preset-quick", async () => { Params.fill(S.options.defaults, QUICK_PRESET); toast("短時間の設定にしました。動作の確認用で、学習は収束しません。"); });
onClick("preset-standard", async () => { Params.fill(S.options.defaults); toast("標準の設定にしました。"); });

onClick("btn-train", async () => {
  const params = Params.read();
  await postJson("/api/train", {
    representations: checked("rep"), models: checked("model"), mask_modes: checked("mask"), regimes: checked("regime"), normalizations: checked("norm"), ensembles: checked("ensemble"),
    scan_options: scanOptions(), split: splitBody(), train: params.train, gpr: { ...params.gpr, variants: checked("gpr") },
  });
  Object.assign(S, { selectedKey: null, userSelected: false, histories: {}, results: null, maps: null });
  $("result-body").hidden = true;
  $("result-empty").hidden = false;
  showTab("train");
  startPolling();
});

// ---------- 4. 学習の収束 ----------
const STATUS_LABEL = { idle: "待機中", running: "学習中", done: "完了", stopped: "中止", error: "エラー" };
const meanRmse = (r) => (r.val_rmse_x_nm + r.val_rmse_y_nm) / 2;
function startPolling() {
  clearInterval(S.pollTimer);
  S.pollTimer = setInterval(poll, POLL_INTERVAL_MS);
  poll();
}
async function fetchProgress() {
  const p = await api(`/api/progress?have=${encodeURIComponent(Object.keys(S.histories).join(","))}`);
  // 終わった条件の履歴は手元に残し、次から受け取らない
  Object.entries(p.conditions).forEach(([k, c]) => {
    if (c.history === null) c.history = S.histories[k];
    else if (c.status === "done") S.histories[k] = c.history;
  });
  S.progress = p;
  const chip = $("status-chip");
  chip.textContent = STATUS_LABEL[p.status] || p.status;
  chip.className = "chip " + p.status;
  renderProgress(p);
  return p;
}
async function poll() {
  if (poll.busy) return;          // 前の取得が終わる前に重ねて取得しない
  poll.busy = true;
  try {
    const p = await fetchProgress();
    if (p.status === "running") return;
    clearInterval(S.pollTimer);
    if (p.status === "done") { await loadResults(); await refreshSaved(); toast("学習と比較が終わりました。「5. 結果の比較」で確認できます。"); }
    else if (p.message) toast(p.message, p.status === "error");
  } catch (e) {
    $("status-chip").textContent = "サーバーに接続できません";
  } finally { poll.busy = false; }
}

function fractionDone(c) {
  if (c.status === "done") return 1;
  if (c.kind === "gpr") return c.total ? c.done / c.total : 0;
  const last = c.history[c.history.length - 1];
  return last ? last.epoch / c.max_epochs : 0;
}
const convergenceClass = (status) => ({ "収束": "good", "未収束": "bad", "一部未収束": "bad" }[status] || "");
const bestEpoch = (c) => c.history[c.history.length - 1].best_epoch;      // 回帰の何エポック目か。0 は事前学習の終わり
const STAGE_LABEL = { pretrain: "事前学習", regression: "回帰" };
function statusText(c) {
  if (c.status === "done") return "完了";
  if (c.kind === "gpr") return `当てはめ中 ${c.done} / ${c.total}`;
  const last = c.history[c.history.length - 1];
  return last ? `${STAGE_LABEL[last.stage]} ${last.stage_epoch} / ${last.stage_epochs}` : "準備中";
}

function renderProgress(p) {
  const keys = p.order || [];
  const done = keys.filter((k) => p.conditions[k].status === "done").length;
  const nn = keys.filter((k) => p.conditions[k].kind === "nn");
  const frac = p.n_conditions ? keys.reduce((a, k) => a + fractionDone(p.conditions[k]), 0) / p.n_conditions : 0;
  $("progress-all").style.width = `${Math.min(100, frac * 100).toFixed(1)}%`;
  $("progress-text").textContent = p.n_conditions
    ? `${done} / ${p.n_conditions} 件が完了｜経過 ${duration(p.elapsed_seconds)}${p.message ? `｜${p.message}` : ""}` : "まだ始めていません。";
  $("btn-stop").hidden = p.status !== "running";
  // 利用者が行を選ぶまでは、実行中の手法を自動で表示する
  if (!S.userSelected || !p.conditions[S.selectedKey]) S.selectedKey = nn.includes(p.current) ? p.current : nn[nn.length - 1] || null;
  const rows = keys.map((k) => {
    const c = p.conditions[k];
    const reg = c.history.filter((h) => h.stage === "regression");
    const best = reg.length ? reg.reduce((a, b) => (meanRmse(b) < meanRmse(a) ? b : a)) : null;
    return { key: k, c, best, sec: c.seconds ?? c.history.reduce((a, b) => a + b.seconds, 0), spark: c.history.map(meanRmse) };
  });
  renderTable($("cond-table"), rows, [
    { label: "手法", left: true, render: (r) => Charts.esc(r.c.label) },
    { label: "状況", left: true, render: (r) => Charts.esc(statusText(r.c)) },
    { label: "収束の判定", left: true, render: (r) => (r.c.convergence ? Charts.esc(r.c.convergence.status) : "—"),
      cls: (r) => convergenceClass(r.c.convergence && r.c.convergence.status) },
    { label: "検証 RMSE（nm）", render: (r) => (r.best ? num(meanRmse(r.best)) : "—") },
    { label: "最良のエポック", render: (r) => (r.best ? (bestEpoch(r.c) === 0 ? "事前学習の終わり" : `回帰 ${bestEpoch(r.c)}`) : "—") },
    { label: "検証 RMSE の推移", render: () => `<canvas class="spark" width="140" height="26" style="width:140px;height:26px"></canvas>` },
    { label: "重みの数", render: (r) => num(r.c.parameters) },
    { label: "時間（秒）", render: (r) => num(Math.round(r.sec)) },
  ], { selected: (r) => r.key === S.selectedKey, onClick: (r) => { S.selectedKey = r.key; S.userSelected = true; renderProgress(S.progress); } });
  $("cond-table").querySelectorAll("canvas.spark").forEach((cv, i) => Charts.sparkline(cv, rows[i].spark, Charts.css("--text-secondary")));
  drawTrainCharts();
}
const duration = (s) => (s == null ? "—" : s < 90 ? `${Math.round(s)} 秒` : `${Math.floor(s / 60)} 分 ${Math.round(s % 60)} 秒`);

function drawTrainCharts() {
  if (!isActive("train")) return;
  const p = S.progress;
  const c = p && S.selectedKey && p.conditions[S.selectedKey];
  const ids = ["chart-loss", "chart-val", "chart-lr", "chart-grad"];
  $("train-cond-label").textContent = c ? c.label : "";
  $("train-cond-note").textContent = c && c.convergence ? `${c.convergence.status}：${c.convergence.detail}` : "";
  if (!c || !c.history.length) {
    ids.forEach((id) => Charts.drawEmpty($(id), c && c.kind === "gpr" ? "ガウス過程回帰に学習のエポックはありません" : "学習が始まると表示されます"));
  } else {
    const h = c.history;
    const pts = (f) => h.map((r) => [r.epoch, r[f]]);
    const pre = h.filter((r) => r.stage === "pretrain").length;
    const divider = pre && pre < h.length ? pre + 0.5 : null;
    const reg = h.filter((r) => r.stage === "regression");
    const best = reg.length ? reg[0].epoch - 1 + bestEpoch(c) : null;
    const blue = Charts.series(0), orange = Charts.series(1), common = { xLabel: "エポック", divider };
    Charts.line($("chart-loss"), { ...common, logY: true, vline: best, series: [{ name: "学習", color: blue, points: pts("train_loss") }, { name: "検証", color: orange, points: pts("val_loss") }] });
    Charts.line($("chart-val"), { ...common, yLabel: "nm", vline: best, series: [{ name: "X", color: blue, points: pts("val_rmse_x_nm") }, { name: "Y", color: orange, points: pts("val_rmse_y_nm") }] });
    Charts.line($("chart-lr"), { ...common, series: [{ name: "学習率", color: blue, points: pts("lr") }] });
    Charts.line($("chart-grad"), { ...common, logY: true, series: [{ name: "勾配の大きさ", color: blue, points: pts("grad_norm") }] });
  }
  // データ量の評価の学習（キーの終わりが |n枚数）は、線が増えすぎるので全体のグラフには描かない
  const all = ((p && p.order) || []).filter((k) => p.conditions[k].history.length && !/\|n\d+(#|$)/.test(k));
  Charts.line($("chart-all"), { xLabel: "エポック（事前学習から通算）", yLabel: "nm", logY: true, endLabels: true, series: all.map((k) => {
    const [, model, , , regime] = k.split("#")[0].split("|");
    return { name: p.conditions[k].label, ...methodStyle({ kind: "nn", model, regime }), points: p.conditions[k].history.map((r) => [r.epoch, meanRmse(r)]) };
  }) });
}
onClick("btn-stop", async () => { await postJson("/api/stop", {}); toast("中止を受け付けました。計算中のエポックが終わると止まります。"); });

// ---------- 5. 結果 ----------
async function loadResults() {
  const r = await api("/api/results");
  S.results = r;
  const masks = [...new Set(r.summary.map((x) => x.mask_mode))];
  $("result-mask").innerHTML = masks.map((m) => `<option value="${m}">${Charts.esc(S.options.mask_modes[m])}</option>`).join("");
  const norms = [...new Set(r.summary.filter((x) => x.kind !== "gpr").map(normOf))];
  $("result-norm").innerHTML = norms.map((n) => `<option value="${n}">${Charts.esc(S.options.normalization_names[n])}</option>`).join("");
  $("result-norm-field").hidden = norms.length < 2;
  $("map-wafer").innerHTML = r.test_wafers.map((w) => `<option>${Charts.esc(w)}</option>`).join("");
  $("result-source").textContent = `データ：${r.source}`;
  $("saved-to").textContent = r.saved_to ? `自動保存先：${r.saved_to}` : "";
  $("result-empty").hidden = true;
  $("result-body").hidden = false;
  await changeMask();
}
// 選んだ隠し方・標準化の行。ガウス過程回帰は標準化によらないので常に含める（古い結果には標準化の列がない）
const normOf = (x) => x.normalization ?? "global";
const byMask = (list) => list.filter((x) => x.mask_mode === $("result-mask").value && (["-", $("result-norm").value].includes(normOf(x)) || x.kind === "gpr"));
const maskRows = () => byMask(S.results.summary).sort((a, b) => a.rmse_mean_nm - b.rmse_mean_nm);
async function changeMask() { renderSummary(); redrawResults(); await loadMaps(); }

function renderSummary() {
  const rows = maskRows();
  const bench = rows.find((x) => x.model === S.options.gpr_benchmark);
  const learned = rows.find((x) => x.kind === "nn");
  const notConverged = rows.filter((x) => convergenceClass(x.convergence) === "bad").length;
  $("result-kpis").innerHTML = kpi("基準の RMSE（加法GPR＋交互作用）", `${num(bench.rmse_mean_nm)} nm`)
    + kpi("最も誤差が小さい手法", rows[0].label)
    + (learned ? kpi(`学習した手法で最良：${learned.label}`, `${num(learned.rmse_mean_nm)} nm（基準より誤差 ${percent(-learned.improvement_pct)}）`) : "")
    + kpi("計測した Shot の数（平均）", num(bench.visible_shots, 1)) + kpi("テスト Wafer", `${S.results.split.test} 枚`)
    + (notConverged ? kpi("収束していない手法", `${notConverged} 件`) : "");
  const dot = (x) => `<span class="mark" style="background:${methodStyle(x).color}"></span>`;
  renderTable($("result-table"), rows, [
    { label: "手法", left: true, render: (x) => dot(x) + Charts.esc(x.label), cls: (x) => (x === rows[0] ? "best" : "") },
    { key: "rmse_mean_nm", label: "RMSE 平均（nm）" }, { key: "rmse_x_nm", label: "RMSE X" }, { key: "rmse_y_nm", label: "RMSE Y" },
    { label: "誤差の増減", render: (x) => (x === bench ? "基準" : percent(-x.improvement_pct)) },
    { label: "基準との差", left: true, render: (x) => Charts.esc(x.verdict), cls: (x) => ({ "基準より良い": "good", "基準より悪い": "bad" }[x.verdict] || "") },
    { label: "差の範囲（nm）", render: (x) => (x.diff_low_nm == null ? "—" : `${num(x.diff_low_nm)} 〜 ${num(x.diff_high_nm)}`) },
    { label: "基準より良い Wafer", render: (x) => (x.wafers_better == null ? "—" : `${x.wafers_better} / ${x.wafers_total}`) },
    { label: "種によるぶれ（標準偏差）", render: (x) => num(x.rmse_seed_sd_nm) },
    { key: "mae_x_nm", label: "MAE X" }, { key: "mae_y_nm", label: "MAE Y" }, { key: "r2_x", label: "R² X" }, { key: "r2_y", label: "R² Y" },
    { label: "収束", left: true, render: (x) => Charts.esc(x.convergence), cls: (x) => (convergenceClass(x.convergence)) },
    { label: "重みの数", render: (x) => num(x.parameters) }, { label: "時間（秒）", render: (x) => (x.train_seconds == null ? "—" : num(Math.round(x.train_seconds))) },
  ]);
  renderNormTable();
  renderCurveTable();
  renderEnsembleTable();
  const gpr = S.results.gpr_summary.filter((g) => g.condition.endsWith(`|${$("result-mask").value}`));
  renderTable($("gpr-table"), gpr, [
    { label: "手法", left: true, render: (g) => Charts.esc(S.options.gpr_variants[g.condition.split("|")[0]]) },
    { label: "計測しない割合", render: (g) => num(g.hidden_ratio, 2) }, { key: "axis", label: "軸" },
    { key: "length_mm", label: "長さスケール（mm）", digits: 1 }, { key: "signal_nm", label: "面内傾向の大きさ（nm）", digits: 2 },
    { key: "tau_scan_nm", label: "τ Scan（nm）" }, { key: "tau_mark_nm", label: "τ Mark（nm）" }, { key: "tau_scan_mark_nm", label: "τ Scan×Mark（nm）" },
    { key: "noise_nm", label: "ノイズ（nm）" },
    { label: "最適化の収束", render: (g) => `${(100 * g.converged).toFixed(0)}%` }, { label: "探索範囲の端", render: (g) => `${(100 * g.at_bound).toFixed(0)}%` },
  ]);
}

const VERDICT_CLASS = { "改善": "good", "悪化": "bad" };
function renderNormTable() {
  const rows = S.results.normalization_trend.filter((x) => x.mask_mode === $("result-mask").value);
  $("norm-card").hidden = !rows.length;
  if (!rows.length) return;
  const names = S.options.normalization_names, reference = rows[0].reference;
  const norms = Object.keys(names).filter((n) => rows.some((x) => x.normalization === n));
  const bases = [...new Map(rows.map((x) => [x.base_key, x.base_label])).entries()];
  const cell = (key, n) => rows.find((x) => x.base_key === key && x.normalization === n);
  const text = (x) => num(x.rmse_mean_nm) + (x.normalization === reference ? "" : `（${percent(x.change_pct)} ${x.verdict}）`);
  $("norm-reference").textContent = names[reference];
  renderTable($("norm-table"), bases, [
    { label: "手法", left: true, render: ([, label]) => Charts.esc(label) },
    ...norms.map((n) => ({ label: names[n], render: ([key]) => Charts.esc(text(cell(key, n))), cls: ([key]) => VERDICT_CLASS[cell(key, n).verdict] || "" })),
  ]);
}
function renderCurveTable() {
  const rows = byMask(S.results.curve_trend);
  $("curve-empty").hidden = rows.length > 0;
  $("curve-body").hidden = rows.length === 0;
  if (!rows.length) return;
  const first = rows[0];
  renderTable($("curve-table"), rows, [
    { label: "手法", left: true, render: (x) => Charts.esc(x.label) },
    { key: "rmse_min_wafers_nm", label: `${first.min_wafers} 枚（nm）` }, { key: "rmse_max_wafers_nm", label: `${first.max_wafers} 枚（nm）` },
    { label: "誤差の増減", render: (x) => percent(x.total_change_pct) },
    { label: "判定", left: true, render: (x) => Charts.esc(x.total_verdict), cls: (x) => VERDICT_CLASS[x.total_verdict] || "" },
    { label: "2倍にするごと", render: (x) => percent(x.per_doubling_pct) },
    { label: `${first.previous_wafers}→${first.max_wafers} 枚`, render: (x) => percent(x.last_change_pct) },
    { label: "判定", left: true, render: (x) => Charts.esc(x.last_verdict), cls: (x) => VERDICT_CLASS[x.last_verdict] || "" },
  ]);
}
function renderEnsembleTable() {
  const rows = byMask(S.results.ensemble_weights).filter((x) => x.condition.startsWith("ens_weighted|"));
  $("ensemble-card").hidden = !rows.length;
  if (!rows.length) return;
  const ratios = [...new Set(rows.map((x) => x.hidden_ratio))].sort((a, b) => a - b);
  const lines = [...new Set(rows.map((x) => `${x.label}\t${x.member}`))].map((k) => k.split("\t"));
  const weight = ([label, member], ratio) => rows.find((x) => x.label === label && x.member === member && x.hidden_ratio === ratio)?.weight;
  renderTable($("ensemble-table"), lines, [
    { label: "アンサンブル", left: true, render: (l) => Charts.esc(l[0]) }, { label: "足し合わせる手法", left: true, render: (l) => Charts.esc(l[1]) },
    ...ratios.map((r) => ({ label: `計測しない割合 ${num(r, 2)}`, render: (l) => weight(l, r).toFixed(2) })),
  ]);
}

function drawCurve() {
  const points = byMask(S.results.curve);
  if (!points.length) return;
  const rows = maskRows().filter((x) => points.some((p) => p.condition === x.condition));
  const counts = [...new Set(points.map((p) => p.train_wafers))].sort((a, b) => a - b);
  Charts.line($("chart-curve"), { markers: true, endLabels: true, xTicks: counts, xLabel: "学習に使った Wafer の数（対数）", yLabel: "RMSE (nm)",
    series: rows.map((x) => ({ name: x.label, ...methodStyle(x), points: points.filter((p) => p.condition === x.condition)
      .map((p) => [p.train_wafers, p.rmse_mean_nm]).sort((a, b) => a[0] - b[0]) })) });
}

function redrawResults() {
  if (!S.results || !isActive("result")) return;
  const rows = maskRows(), byKey = (list, key) => list.filter((x) => x.condition === key);
  const height = `${CHART_BASE_PX + CHART_ROW_PX * rows.length}px`;
  $("chart-rmse").style.height = height;
  $("chart-box").style.height = height;
  const labels = rows.map((x) => x.label), styles = rows.map(methodStyle), colors = styles.map((s) => s.color);
  const bench = rows.find((x) => x.model === S.options.gpr_benchmark);
  Charts.hbar($("chart-rmse"), { categories: labels, values: rows.map((x) => x.rmse_mean_nm), colors, reference: bench.rmse_mean_nm, xLabel: "RMSE (nm)" });
  const sweep = rows.map((x, i) => ({ name: x.label, ...styles[i], points: byKey(S.results.sweep, x.condition).map((s) => [s.visible_shots, s.rmse_mean_nm]).sort((a, b) => a[0] - b[0]) }));
  Charts.line($("chart-sweep"), { series: sweep, markers: true, endLabels: true, zeroBase: true, xLabel: "計測した Shot の数", yLabel: "RMSE (nm)" });
  const zones = [...new Set(S.results.by_radius.map((z) => z.zone))];
  Charts.line($("chart-radius"), { series: rows.map((x, i) => ({ name: x.label, ...styles[i], points: byKey(S.results.by_radius, x.condition).map((z) => [zones.indexOf(z.zone), z.rmse_mean_nm]) })),
    categories: zones.map((z) => z.replace(" mm", "")), markers: true, endLabels: true, zeroBase: true, xLabel: "Wafer 中心からの距離 (mm)", yLabel: "RMSE (nm)" });
  Charts.box($("chart-box"), { categories: labels, colors, xLabel: "Wafer ごとの RMSE (nm)",
    values: rows.map((x) => byKey(S.results.per_wafer, x.condition).map((p) => (p.rmse_x_nm + p.rmse_y_nm) / 2)) });
  drawCurve();
  paintMaps();
}

// 面内傾向の比較：すべての図を同じ色の範囲・同じ矢印の倍率で並べる
async function loadMaps() {
  const what = $("map-what").value, mask = $("result-mask").value;
  $("map-wafer").disabled = what === "rms";
  [...$("map-view").options].find((o) => o.value === "vector").disabled = what === "rms";
  if (what === "rms" && $("map-view").value === "vector") $("map-view").value = "dx";
  S.maps = what === "rms" ? await api(`/api/rms_maps?mask_mode=${mask}`)
    : await api(`/api/compare_maps?mask_mode=${mask}&wafer=${encodeURIComponent($("map-wafer").value)}`);
  S.maps.what = what;
  const cards = [...(what === "rms" ? [] : [{ key: "true", label: "実測" }]), ...maskRows().map((x) => ({ key: x.condition, label: x.label }))];
  $("map-grid").innerHTML = cards.map((c) => `<div><h3>${Charts.esc(c.label)}</h3><canvas class="map" data-key="${Charts.esc(c.key)}"></canvas></div>`).join("");
  $("map-note").textContent = {
    pred: "● は計測した（手法に渡した）点です。ほかの点の値を、計測した点から推定しています。",
    error: "● は計測した点で、誤差は計測しなかった点だけに表示します。色が薄いほど推定が合っています。実測の図だけ色の範囲が異なります。",
    rms: "色が濃い場所ほど、その位置の推定を外しやすいことを表します。",
  }[what];
  paintMaps();
}
function paintMaps() {
  const m = S.maps;
  if (!m || !isActive("result")) return;
  const view = $("map-view").value, finite = (list) => list.filter((v) => v !== null);
  const base = { x: m.x, y: m.y, tiles: m.tiles, view, measured: m.hidden && m.hidden.map((h, i) => !h && (m.true[0][i] !== null || m.true[1][i] !== null)) };
  const data = {};
  if (m.what === "rms") m.methods.forEach((k) => { data[k.key] = { dx: k.rms[0], dy: k.rms[1] }; });
  else {
    const error = (pred, axis) => pred[axis].map((v, i) => (m.hidden[i] && m.true[axis][i] !== null ? v - m.true[axis][i] : null));
    m.methods.forEach((k) => { data[k.key] = m.what === "pred" ? { dx: k.pred[0], dy: k.pred[1] } : { dx: error(k.pred, 0), dy: error(k.pred, 1) }; });
  }
  const truth = m.true && { dx: m.true[0], dy: m.true[1] };
  const shared = m.what === "pred" ? [truth, ...Object.values(data)] : Object.values(data);
  const limits = view === "vector" ? {} : { colorLimit: Charts.robustLimit(finite(shared.flatMap((d) => d[view]))) };
  // 矢印の倍率は、誤差の図でも実測に合わせる（誤差の大きさを実測と比べられるように）
  const scale = view === "vector" ? { vectorScale: Charts.vectorScale([truth]) } : {};
  $("map-grid").querySelectorAll("canvas").forEach((canvas) => {
    const isTruth = canvas.dataset.key === "true";
    const own = isTruth && m.what === "error" ? {} : limits;
    Charts.waferMap(canvas, { ...base, ...(isTruth ? truth : data[canvas.dataset.key]), ...own, ...scale, sequential: m.what === "rms" });
  });
}
const report = (fn) => () => Promise.resolve(fn()).catch((e) => toast(e.message, true));
$("result-mask").onchange = report(changeMask);
$("result-norm").onchange = report(changeMask);
$("map-what").onchange = report(loadMaps);
$("map-wafer").onchange = report(loadMaps);
$("map-view").onchange = paintMaps;
onClick("btn-export", async () => {
  const r = await postJson("/api/export", {});
  $("saved-to").textContent = `保存先：${r.saved_to}`;
  toast(`保存しました：${r.saved_to}`);
});

onClick("btn-open-folder", async () => { await postJson("/api/open_folder", {}); });

// ---------- 再描画と初期化 ----------
function redrawVisible() {
  paintPrepMap();
  drawTrainCharts();
  redrawResults();
}
let resizeTimer;
window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(redrawVisible, 150); });
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { redrawVisible(); if (S.results) renderSummary(); });
document.querySelectorAll("#steps button").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));

(async function init() {
  try {
    const o = S.options = await api("/api/options");
    const d = o.defaults;
    $("demo-scenario").innerHTML = Object.entries(o.scenarios).map(([k, v]) => `<option value="${k}">${Charts.esc(v)}</option>`).join("");
    $("demo-scenario").onchange = () => { $("demo-shared").disabled = $("demo-scenario").value !== "production"; };
    setupOdbc(o.odbc);
    checkboxes("opt-gpr", o.gpr_variants, d.gpr.variants, "gpr", [o.gpr_benchmark]);
    checkboxes("opt-model", o.models, d.models, "model");
    checkboxes("opt-norm", o.normalizations, d.normalizations, "norm");
    checkboxes("opt-ensemble", o.ensembles, d.ensembles, "ensemble");
    checkboxes("opt-regime", o.regimes, d.regimes, "regime");
    checkboxes("opt-mask", o.mask_modes, d.mask_modes, "mask");
    checkboxes("opt-rep", o.representations, d.representations, "rep");
    Params.render($("param-groups"), o);
    updateCondCount();
    await refreshSaved();
    const p = await fetchProgress();
    if (p.status === "running") { showTab("train"); startPolling(); }
    else if (p.status === "done") await loadResults();
  } catch (e) {
    toast("サーバーに接続できません: " + e.message, true);
  }
})();
