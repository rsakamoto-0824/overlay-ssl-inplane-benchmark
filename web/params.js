// ハイパーパラメータの入力欄の定義。既定値はサーバー（config.py）から受け取る
"use strict";

// section: 送信するときの入れ物（train / gpr）。type 省略時は数値
const PARAM_GROUPS = [
  { title: "共通", open: true, items: [
    { key: "mask_ratio", label: "計測しない割合", step: 0.05, min: 0.05, max: 0.95, note: "主な比較に使う割合。0.7 なら約3割の Shot だけを計測" },
    { key: "sweep_ratios", label: "比べる割合の一覧", type: "list", note: "計測点数を変えた比較。例：0.3, 0.5, 0.7, 0.85" },
    { key: "plan_shots", label: "計測する shotNo", type: "list", note: "「計測Shotを固定」のとき。空欄なら均等に配置" },
    { key: "eval_repeats", label: "テストの隠し方の数", step: 1, min: 1 },
    { key: "n_seeds", label: "学習の繰り返し", step: 1, min: 1, note: "乱数の種を変えて学習し、結果のぶれを見る" },
    { key: "seed", label: "乱数の種", step: 1 },
  ] },
  { title: "事前学習と回帰の学習", open: true, items: [
    { key: "pretrain_epochs", label: "事前学習のエポック", step: 10, min: 0 },
    { key: "pretrain_mask_ratio", label: "事前学習で隠す割合", step: 0.05, min: 0.05, max: 0.95 },
    { key: "pretrain_learning_rate", label: "事前学習の学習率", step: 0.0001, min: 0 },
    { key: "epochs", label: "回帰の最大エポック", step: 10, min: 1 },
    { key: "learning_rate", label: "回帰の学習率", step: 0.0001, min: 0 },
    { key: "patience", label: "早期終了", step: 5, min: 1, note: "検証 RMSE がこの回数改善しなければ終了。回帰の最大エポック以上なら打ち切らない" },
    { key: "finetune_fraction", label: "回帰に使う Wafer の割合", step: 0.1, min: 0.05, max: 1 },
    { key: "vary_ratio", label: "隠す割合を毎回変える", type: "check", note: "1回の学習で、いろいろな計測点数に対応させる" },
    { key: "batch_size", label: "バッチサイズ", step: 1, min: 1 },
    { key: "epoch_wafers", label: "1エポックの Wafer の上限", step: 50, min: 1, note: "学習 Wafer がこれより多いときは、エポックごとに選び直して使う。計算時間が延び続けるのを防ぐ" },
    { key: "device", label: "計算装置", type: "select", options: "devices" },
    { key: "weight_decay", label: "重み減衰", step: 0.0001, min: 0 },
    { key: "warmup_epochs", label: "ウォームアップ", step: 1, min: 0 },
    { key: "mix_strength", label: "水増しの強さ", step: 0.5, min: 0, note: "別の2枚の差を足して学習データを増やす。0 で使わない" },
  ] },
  { title: "データ量の評価", open: true, items: [
    { key: "curve_counts", label: "学習 Wafer 数の一覧", type: "list", note: "例：35, 70, 140。空欄なら評価しない。1つ増やすごとに、選んだ手法の学習が1回ずつ増える" },
  ] },
  { title: "ガウス過程回帰", section: "gpr", items: [
    { key: "kernel", label: "面内傾向のカーネル", type: "select", options: "gpr_kernels" },
    { key: "use_radius", label: "半径を説明変数に加える", type: "check" },
    { key: "restarts", label: "最適化のやり直し", step: 1, min: 0, max: 20, note: "初期値を変えて探し直す回数" },
    { key: "noise_floor_ratio", label: "ノイズの下限", step: 0.01, min: 0.0001, max: 0.9, note: "計測値の標準偏差に対する比" },
  ] },
  { title: "U-Net", model: "unet", items: [
    { key: "unet_base_channels", label: "1段目のチャネル", step: 8, min: 8 },
    { key: "unet_depth", label: "段数", step: 1, min: 1, max: 4 },
  ] },
  { title: "Masked Autoencoder (MAE)", model: "mae", items: [
    { key: "mae_dim", label: "エンコーダの次元", step: 16, min: 8 },
    { key: "mae_depth", label: "エンコーダの層数", step: 1, min: 1 },
    { key: "mae_heads", label: "注意のヘッド数", step: 1, min: 1 },
    { key: "mae_decoder_dim", label: "デコーダの次元", step: 16, min: 8 },
    { key: "mae_decoder_depth", label: "デコーダの層数", step: 1, min: 1 },
  ] },
  { title: "PointMAE", model: "pointmae", items: [
    { key: "pmae_groups", label: "グループの数", step: 8, min: 4 },
    { key: "pmae_group_size", label: "1グループの点数", step: 1, min: 2 },
    { key: "pmae_dim", label: "エンコーダの次元", step: 16, min: 8 },
    { key: "pmae_depth", label: "エンコーダの層数", step: 1, min: 1 },
    { key: "pmae_heads", label: "注意のヘッド数", step: 1, min: 1 },
    { key: "pmae_decoder_depth", label: "デコーダの層数", step: 1, min: 1 },
  ] },
  { title: "Point Transformer", model: "point_transformer", items: [
    { key: "hidden_dim", label: "次元", step: 8, min: 8 },
    { key: "pt_blocks", label: "ブロック数", step: 1, min: 1 },
    { key: "pt_neighbors", label: "近くの点の数", step: 1, min: 2 },
  ] },
];
// 「短時間の設定」で標準から変える値
const QUICK_PRESET = { pretrain_epochs: 30, epochs: 60, patience: 60, eval_repeats: 1, sweep_ratios: [0.5, 0.7],
  unet_base_channels: 32, mae_dim: 96, mae_decoder_dim: 48, pmae_dim: 96 };

const Params = (() => {
  const section = (group) => group.section || "train";
  const id = (group, item) => `param-${section(group)}-${item.key}`;
  const each = (fn) => PARAM_GROUPS.forEach((g) => g.items.forEach((item) => fn(g, item, document.getElementById(id(g, item)))));

  function field(group, item, options) {
    const attrs = ["step", "min", "max"].filter((a) => item[a] !== undefined).map((a) => `${a}="${item[a]}"`).join(" ");
    const name = id(group, item);
    const control = {
      list: `<input type="text" id="${name}">`,
      check: `<input type="checkbox" id="${name}">`,
      select: `<select id="${name}">${Object.entries(options[item.options] || {}).map(([k, v]) => `<option value="${k}">${Charts.esc(v)}</option>`).join("")}</select>`,
    }[item.type] || `<input type="number" id="${name}" ${attrs}>`;
    const note = item.note ? `<span class="field-note">${Charts.esc(item.note)}</span>` : "";
    return `<div class="field"><label for="${name}">${Charts.esc(item.label)}</label>${control}${note}</div>`;
  }

  function render(container, options) {
    container.innerHTML = PARAM_GROUPS.map((g) => `<details class="param-group" data-model="${g.model || ""}" ${g.open ? "open" : ""}>
      <summary>${Charts.esc(g.title)}</summary><div class="fields">${g.items.map((i) => field(g, i, options)).join("")}</div></details>`).join("");
    fill(options.defaults);
  }

  function setValue(item, input, value) {
    if (item.type === "check") input.checked = value;
    else if (item.type === "list") input.value = value.join(", ");
    else input.value = value;
  }
  function fill(defaults, override = {}) {
    each((g, item, input) => setValue(item, input, override[item.key] ?? defaults[section(g)][item.key]));
  }

  function readNumber(text, label) {
    const value = Number(text);
    if (String(text).trim() === "" || !Number.isFinite(value)) throw new Error(`「${label}」に数値を入れてください。`);
    return value;
  }
  function read() {
    const out = { train: {}, gpr: {} };
    each((g, item, input) => {
      let value;
      if (item.type === "check") value = input.checked;
      else if (item.type === "select") value = input.value;
      else if (item.type === "list") value = input.value.split(/[,、\s]+/).filter(Boolean).map((v) => readNumber(v, item.label));
      else value = readNumber(input.value, item.label);
      out[section(g)][item.key] = value;
    });
    return out;
  }
  // 選んでいないモデルの設定は隠す
  function showModels(models) {
    document.querySelectorAll(".param-group").forEach((d) => { d.hidden = !!d.dataset.model && !models.includes(d.dataset.model); });
  }
  return { render, fill, read, showModels };
})();
