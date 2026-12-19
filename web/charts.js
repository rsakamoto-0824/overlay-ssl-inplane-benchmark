// 外部ライブラリを使わない小さなグラフ描画（Canvas）。社内PCでオフラインでも動くようにするため。
"use strict";

const Charts = (() => {
  const FONT = '13px "Segoe UI", "Hiragino Sans", "Meiryo", sans-serif';
  const PAD = { left: 56, right: 16, top: 26, bottom: 36 };
  const WAFER_RADIUS_MM = 150;
  const MAX_ARROW_MM = 18;
  const HIT_RADIUS_PX = 10;

  const css = (name) => getComputedStyle(document.body).getPropertyValue(name).trim();
  const series = (i) => css(`--series-${i + 1}`);
  const END_LABEL_GAP_PX = 16;

  function setup(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(rect.width, 50), h = Math.max(rect.height, 50);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.font = FONT;
    return { ctx, w, h };
  }

  // ---- ツールチップ ----
  const tip = () => document.getElementById("tooltip");
  function attachHover(canvas, finder) {
    canvas.onmousemove = (ev) => {
      const r = canvas.getBoundingClientRect();
      const html = finder(ev.clientX - r.left, ev.clientY - r.top);
      const t = tip();
      if (!html) { t.hidden = true; return; }
      t.innerHTML = html;
      t.hidden = false;
      const x = Math.min(ev.clientX + 14, window.innerWidth - t.offsetWidth - 8);
      t.style.left = `${x}px`;
      t.style.top = `${ev.clientY + 14}px`;
    };
    canvas.onmouseleave = () => { tip().hidden = true; };
  }

  function niceTicks(min, max, count = 5) {
    if (!isFinite(min) || !isFinite(max)) return [0, 1];
    if (min === max) { min -= 1; max += 1; }
    const step0 = (max - min) / count;
    const mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) || step0;
    const ticks = [];
    for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) ticks.push(+v.toPrecision(12));
    return ticks;
  }
  // 対数軸の目盛り（1, 2, 5 × 10^n）。log10 の値で返す
  function logTicks(l0, l1) {
    const out = [];
    for (let e = Math.floor(l0); e <= Math.ceil(l1); e++) {
      [1, 2, 5].forEach((m) => { const t = Math.log10(m) + e; if (t >= l0 && t <= l1) out.push(t); });
    }
    return out.length > 7 ? out.filter((t) => Math.abs(t - Math.round(t)) < 1e-9) : out;
  }
  const fmt = (v) => (Math.abs(v) >= 1000 || (Math.abs(v) < 0.01 && v !== 0) ? v.toExponential(1) : +v.toPrecision(3)).toString();
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  function drawEmpty(canvas, message) {
    const { ctx, w, h } = setup(canvas);
    ctx.fillStyle = css("--text-secondary");
    ctx.textAlign = "center";
    ctx.fillText(message, w / 2, h / 2);
    canvas.onmousemove = null;
  }

  // 文字が幅に収まるよう末尾を省く
  function fitText(ctx, text, width) {
    let s = text;
    while (ctx.measureText(s).width > width && s.length > 4) s = s.slice(0, -2);
    return s === text ? s : s + "…";
  }

  // ---- 折れ線 ----
  // opts: {series: [{name, color, points: [[x, y]], dash, width}], xLabel, yLabel, logY, zeroBase, markers,
  //        xTicks: 対数の横軸にして、この値だけに目盛りを書く, categories: 横軸が区分のときの名前, vline: 点線の位置, divider: 実線の位置, endLabels: 右端に名前を書く}
  function line(canvas, opts) {
    const list = (opts.series || []).filter((s) => s.points.length);
    if (!list.length) return drawEmpty(canvas, "データがありません");
    const { ctx, w, h } = setup(canvas);
    const labelW = opts.endLabels ? Math.min(230, w * 0.36) : 0;
    const pad = { ...PAD, right: PAD.right + labelW };
    const logY = !!opts.logY;
    const ty = (v) => (logY ? Math.log10(Math.max(v, 1e-12)) : v);
    const tx = (v) => (opts.xTicks ? Math.log2(v) : v);
    const xs = list.flatMap((s) => s.points.map((p) => tx(p[0])));
    const ys = list.flatMap((s) => s.points.map((p) => ty(p[1]))).filter(Number.isFinite);
    let x0 = Math.min(...xs), x1 = Math.max(...xs);
    if (x0 === x1) x1 = x0 + 1;
    if (opts.categories) { x0 -= 0.35; x1 += 0.35; }
    let y0 = Math.min(...ys), y1 = Math.max(...ys);
    if (!logY && opts.zeroBase) y0 = Math.min(0, y0);
    const span = y1 - y0 || 1;
    if (!opts.zeroBase || logY) y0 -= span * 0.05;
    y1 += span * 0.05;
    const pw = w - pad.left - pad.right, ph = h - pad.top - pad.bottom;
    const sx = (v) => pad.left + ((tx(v) - x0) / (x1 - x0)) * pw;
    const sy = (v) => pad.top + (1 - (ty(v) - y0) / (y1 - y0)) * ph;

    // 目盛りと格子（控えめに）
    ctx.strokeStyle = css("--grid"); ctx.fillStyle = css("--text-secondary"); ctx.lineWidth = 1;
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    const yt = logY ? logTicks(y0, y1) : niceTicks(y0, y1);
    yt.forEach((t) => {
      if (t < y0 || t > y1) return;
      const yy = pad.top + (1 - (t - y0) / (y1 - y0)) * ph;
      ctx.beginPath(); ctx.moveTo(pad.left, yy); ctx.lineTo(pad.left + pw, yy); ctx.stroke();
      ctx.fillText(logY ? fmt(Math.pow(10, t)) : fmt(t), pad.left - 6, yy);
    });
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    if (opts.xTicks) opts.xTicks.forEach((t) => ctx.fillText(t.toLocaleString(), sx(t), h - pad.bottom + 6));
    else if (opts.categories) opts.categories.forEach((c, i) => ctx.fillText(c, sx(i), h - pad.bottom + 6));
    else niceTicks(x0, x1, 6).forEach((t) => { if (t >= x0 && t <= x1) ctx.fillText(fmt(t), sx(t), h - pad.bottom + 6); });
    if (opts.xLabel) ctx.fillText(opts.xLabel, pad.left + pw / 2, h - 15);
    if (opts.yLabel) { ctx.textAlign = "left"; ctx.fillText(opts.yLabel, 4, 6); }

    const vertical = (x, dash) => {
      ctx.strokeStyle = css("--text-secondary"); ctx.lineWidth = 1; ctx.setLineDash(dash);
      ctx.beginPath(); ctx.moveTo(sx(x), pad.top); ctx.lineTo(sx(x), pad.top + ph); ctx.stroke(); ctx.setLineDash([]);
    };
    if (opts.vline != null) vertical(opts.vline, [4, 4]);
    if (opts.divider != null) vertical(opts.divider, []);
    list.forEach((s) => {
      ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2; ctx.lineJoin = "round"; ctx.setLineDash(s.dash || []);
      ctx.beginPath();
      s.points.forEach((p, i) => (i ? ctx.lineTo(sx(p[0]), sy(p[1])) : ctx.moveTo(sx(p[0]), sy(p[1]))));
      ctx.stroke(); ctx.setLineDash([]);
      if (opts.markers) s.points.forEach((p) => {
        ctx.beginPath(); ctx.arc(sx(p[0]), sy(p[1]), 4, 0, Math.PI * 2); ctx.fillStyle = s.color; ctx.fill();
        ctx.lineWidth = 2; ctx.strokeStyle = css("--surface-1"); ctx.stroke();
      });
    });
    if (opts.endLabels) drawEndLabels(ctx, list, sx, sy, pad.left + pw + 8, labelW - 8, pad.top, pad.top + ph);
    else if (list.length > 1) {
      const widths = list.map((s) => ctx.measureText(s.name).width + 34);
      let lx = pad.left + pw - widths.reduce((a, b) => a + b, 0) + 16;
      ctx.textBaseline = "middle"; ctx.textAlign = "left";
      list.forEach((s, i) => {
        ctx.fillStyle = s.color; ctx.fillRect(lx, 10, 14, 3);
        ctx.fillStyle = css("--text-primary"); ctx.fillText(s.name, lx + 18, 11);
        lx += widths[i];
      });
    }
    attachHover(canvas, (mx) => {
      if (mx < pad.left - 6 || mx > pad.left + pw + 6) return null;
      const xv = x0 + ((mx - pad.left) / pw) * (x1 - x0);
      const rows = list.map((s) => ({ s, p: s.points.reduce((a, b) => (Math.abs(tx(b[0]) - xv) < Math.abs(tx(a[0]) - xv) ? b : a)) }));
      const title = opts.categories ? opts.categories[rows[0].p[0]] : `${opts.xLabel || "x"} ${fmt(rows[0].p[0])}`;
      return `<b>${esc(title)}</b><br>` + rows.sort((a, b) => b.p[1] - a.p[1]).map((r) =>
        `<span class="sw" style="background:${r.s.color}"></span>${esc(r.s.name)}: ${fmt(r.p[1])}`).join("<br>");
    });
  }

  // 線の右端に名前を書く。重なる名前は上下にずらし、線で結ぶ
  function drawEndLabels(ctx, list, sx, sy, x, width, top, bottom) {
    const items = list.map((s) => {
      const p = s.points.reduce((a, b) => (b[0] > a[0] ? b : a));
      return { s, px: sx(p[0]), py: sy(p[1]), y: sy(p[1]) };
    }).sort((a, b) => a.y - b.y);
    items.forEach((it, i) => { it.y = Math.max(it.y, i ? items[i - 1].y + END_LABEL_GAP_PX : top); });
    const over = items[items.length - 1].y - bottom;
    if (over > 0) for (let i = items.length - 1, limit = bottom; i >= 0; i--, limit -= END_LABEL_GAP_PX) items[i].y = Math.min(items[i].y, limit);
    ctx.textAlign = "left"; ctx.textBaseline = "middle";
    items.forEach((it) => {
      ctx.strokeStyle = it.s.color; ctx.lineWidth = 2; ctx.setLineDash(it.s.dash || []);
      ctx.beginPath(); ctx.moveTo(x, it.y); ctx.lineTo(x + 16, it.y); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = css("--text-primary");
      ctx.fillText(fitText(ctx, it.s.name, width - 22), x + 20, it.y);
    });
  }

  // ---- 横向きの棒（条件名が長いため横向き） ----
  // opts: {categories, values, colors, reference: 基準の値（縦線）, xLabel}
  function hbar(canvas, opts) {
    const cats = opts.categories || [];
    if (!cats.length) return drawEmpty(canvas, "データがありません");
    const { ctx, w, h } = setup(canvas);
    const labelW = Math.min(400, w * 0.42);
    const left = labelW + 10, right = 60, top = 10, bottom = 34;
    const pw = w - left - right, ph = h - top - bottom;
    const max = Math.max(...opts.values.filter(Number.isFinite), 1e-9) * 1.02;
    const band = ph / cats.length, barH = Math.max(6, Math.min(20, band - 10));
    const sx = (v) => left + (v / max) * pw;
    ctx.strokeStyle = css("--grid"); ctx.fillStyle = css("--text-secondary"); ctx.textAlign = "center"; ctx.textBaseline = "top";
    niceTicks(0, max, 6).forEach((t) => {
      if (t > max) return;
      ctx.beginPath(); ctx.moveTo(sx(t), top); ctx.lineTo(sx(t), top + ph); ctx.stroke();
      ctx.fillText(fmt(t), sx(t), top + ph + 4);
    });
    if (opts.xLabel) { ctx.textAlign = "right"; ctx.fillText(opts.xLabel, left + pw, h - 14); }
    cats.forEach((c, i) => {
      const yc = top + band * (i + 0.5), v = opts.values[i];
      ctx.fillStyle = css("--text-primary"); ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(fitText(ctx, c, labelW - 4), left - 8, yc);
      if (!Number.isFinite(v)) return;
      ctx.fillStyle = opts.colors[i];
      roundRight(ctx, left, yc - barH / 2, sx(v) - left, barH, 4);
    });
    if (Number.isFinite(opts.reference)) {
      ctx.strokeStyle = css("--text-primary"); ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(sx(opts.reference), top); ctx.lineTo(sx(opts.reference), top + ph); ctx.stroke(); ctx.setLineDash([]);
    }
    // 数値は基準の線より後に、下地を敷いて書く（線と重なって読めなくならないように）
    ctx.textAlign = "left"; ctx.textBaseline = "middle";
    opts.values.forEach((v, i) => {
      if (!Number.isFinite(v)) return;
      const yc = top + band * (i + 0.5), text = v.toFixed(3);
      ctx.fillStyle = css("--surface-1"); ctx.fillRect(sx(v) + 4, yc - 9, ctx.measureText(text).width + 4, 18);
      ctx.fillStyle = css("--text-primary"); ctx.fillText(text, sx(v) + 6, yc);
    });
    attachHover(canvas, (mx, my) => {
      const i = Math.floor((my - top) / band);
      return i >= 0 && i < cats.length && mx > left ? `<b>${esc(cats[i])}</b><br>${fmt(opts.values[i])} nm` : null;
    });
  }

  function roundRight(ctx, x, y, w, h, r) {
    if (w <= 0) return;
    r = Math.min(r, w);
    ctx.beginPath();
    ctx.moveTo(x, y); ctx.lineTo(x + w - r, y); ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r); ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h); ctx.lineTo(x, y + h);
    ctx.closePath(); ctx.fill();
  }

  // ---- 横向きの箱ひげ図（Wafer ごとの RMSE） ----
  function box(canvas, opts) {
    const cats = opts.categories || [];
    if (!cats.length) return drawEmpty(canvas, "データがありません");
    const { ctx, w, h } = setup(canvas);
    const labelW = Math.min(400, w * 0.42);
    const left = labelW + 10, right = 30, top = 12, bottom = 34;
    const pw = w - left - right, ph = h - top - bottom;
    const all = opts.values.flat().filter(Number.isFinite);
    const max = Math.max(...all, 1e-9) * 1.05;
    const sx = (v) => left + (v / max) * pw;
    const band = ph / cats.length;
    ctx.strokeStyle = css("--grid"); ctx.fillStyle = css("--text-secondary"); ctx.textAlign = "center"; ctx.textBaseline = "top";
    niceTicks(0, max, 6).forEach((t) => {
      if (t > max) return;
      ctx.beginPath(); ctx.moveTo(sx(t), top); ctx.lineTo(sx(t), top + ph); ctx.stroke();
      ctx.fillText(fmt(t), sx(t), top + ph + 6);
    });
    if (opts.xLabel) { ctx.textAlign = "right"; ctx.fillText(opts.xLabel, w - right, h - 14); }
    const hits = [];
    cats.forEach((c, i) => {
      const vals = opts.values[i].filter(Number.isFinite).sort((a, b) => a - b);
      const yc = top + band * i + band / 2;
      ctx.fillStyle = css("--text-primary"); ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(fitText(ctx, c, labelW - 4), left - 8, yc);
      if (!vals.length) return;
      const q = (p) => vals[Math.min(vals.length - 1, Math.max(0, Math.round(p * (vals.length - 1))))];
      const [mn, q1, md, q3, mx] = [vals[0], q(0.25), q(0.5), q(0.75), vals[vals.length - 1]];
      const bh = Math.min(16, band * 0.6);
      const color = opts.colors ? opts.colors[i] : series(0);
      ctx.strokeStyle = color; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(sx(mn), yc); ctx.lineTo(sx(q1), yc); ctx.moveTo(sx(q3), yc); ctx.lineTo(sx(mx), yc); ctx.stroke();
      ctx.strokeRect(sx(q1), yc - bh / 2, Math.max(sx(q3) - sx(q1), 1), bh);
      ctx.beginPath(); ctx.moveTo(sx(md), yc - bh / 2); ctx.lineTo(sx(md), yc + bh / 2); ctx.stroke();
      hits.push({ y0: yc - band / 2, y1: yc + band / 2, html: `<b>${esc(c)}</b><br>Wafer数 ${vals.length}<br>最小 ${fmt(mn)} / 中央値 ${fmt(md)} / 最大 ${fmt(mx)}<br>25% ${fmt(q1)} / 75% ${fmt(q3)}` });
    });
    attachHover(canvas, (mx, my) => {
      const hit = mx > left && hits.find((b) => my >= b.y0 && my < b.y1);
      return hit ? hit.html : null;
    });
  }

  // ---- 発散カラー（0 を灰色） ----
  function hexToRgb(hex) {
    const v = parseInt(hex.replace("#", ""), 16);
    return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
  }
  function divergingColor(t) {
    const mid = hexToRgb(css("--div-mid"));
    const end = hexToRgb(t < 0 ? css("--div-neg") : css("--div-pos"));
    const a = Math.min(1, Math.abs(t));
    const c = mid.map((m, i) => Math.round(m + (end[i] - m) * a));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }

  // 大きさ（0以上）の色：1色の濃淡
  function sequentialColor(t) {
    const low = hexToRgb(css("--seq-low")), high = hexToRgb(css("--seq-high"));
    const a = Math.max(0, Math.min(1, t));
    return `rgb(${low.map((c, i) => Math.round(c + (high[i] - c) * a)).join(",")})`;
  }

  // 色の範囲：外れた点に引きずられないよう 98% 点を使う
  function robustLimit(values) {
    const abs = values.filter(Number.isFinite).map(Math.abs).sort((a, b) => a - b);
    return (abs.length && (abs[Math.floor(abs.length * 0.98)] || abs[abs.length - 1])) || 1;
  }

  // ---- Wafer Map ----
  // opts: {x, y, dx, dy, tiles: [[x0,y0,x1,y1]], view: "vector"|"dx"|"dy", measured: bool[]（計測した点に印）,
  //        cross: [{x,y,label}], vectorScale, colorLimit, sequential: 0以上の値として塗る}
  function waferMap(canvas, opts) {
    const { ctx, w, h } = setup(canvas);
    const size = Math.min(w, h);
    const margin = 8;
    const scale = (size / 2 - margin) / WAFER_RADIUS_MM;      // px / mm
    const cx = w / 2, cy = h / 2;
    const px = (x) => cx + x * scale, py = (y) => cy - y * scale;
    ctx.strokeStyle = css("--border"); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(cx, cy, WAFER_RADIUS_MM * scale, 0, Math.PI * 2); ctx.stroke();
    const n = opts.x.length;
    const hits = [];
    if (opts.view === "vector") {
      // ベクトルの倍率：指定がなければ最大長が約 18 mm（Shot 1個分弱）になるように
      const vs = opts.vectorScale || vectorScale([opts]);
      ctx.strokeStyle = css("--text-primary"); ctx.lineWidth = 1.2;
      for (let i = 0; i < n; i++) {
        if (!Number.isFinite(opts.dx[i]) || !Number.isFinite(opts.dy[i])) continue;
        const x0 = px(opts.x[i]), y0 = py(opts.y[i]);
        arrow(ctx, x0, y0, px(opts.x[i] + opts.dx[i] * vs), py(opts.y[i] + opts.dy[i] * vs));
        hits.push({ x: x0, y: y0, i });
      }
      drawScaleBar(ctx, w, h, vs * scale);
    } else {
      const vals = opts[opts.view];
      const lim = opts.colorLimit || robustLimit(vals);
      const color = (v) => (opts.sequential ? sequentialColor(v / lim) : divergingColor(v / lim));
      ctx.save();
      ctx.beginPath(); ctx.arc(cx, cy, WAFER_RADIUS_MM * scale, 0, Math.PI * 2); ctx.clip();
      for (let i = 0; i < n; i++) {
        if (!Number.isFinite(vals[i])) continue;
        ctx.fillStyle = color(vals[i]);
        const [x0, y0, x1, y1] = opts.tiles[i];
        // すき間に下地が見えないよう、わずかに広げて塗る
        ctx.fillRect(px(x0) - 0.3, py(y1) - 0.3, (x1 - x0) * scale + 0.6, (y1 - y0) * scale + 0.6);
        hits.push({ x: px(opts.x[i]), y: py(opts.y[i]), i });
      }
      ctx.restore();
      drawColorBar(ctx, w, h, lim, !!opts.sequential, color);
    }
    if (opts.measured) {
      ctx.fillStyle = css("--text-primary");
      for (let i = 0; i < n; i++) if (opts.measured[i]) {
        ctx.beginPath(); ctx.arc(px(opts.x[i]), py(opts.y[i]), Math.max(1.5, scale * 1.6), 0, Math.PI * 2); ctx.fill();
      }
    }
    (opts.cross || []).forEach((c) => {
      const x = px(c.x), y = py(c.y), d = 5;
      ctx.strokeStyle = css("--danger"); ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(x - d, y - d); ctx.lineTo(x + d, y + d); ctx.moveTo(x + d, y - d); ctx.lineTo(x - d, y + d); ctx.stroke();
      hits.push({ x, y, cross: c });
    });
    attachHover(canvas, (mx, my) => {
      let best = null, bestD = HIT_RADIUS_PX;
      hits.forEach((p) => { const d = Math.hypot(p.x - mx, p.y - my); if (d < bestD) { bestD = d; best = p; } });
      if (!best) return null;
      if (best.cross) return `<b>除外した異常値</b><br>${esc(best.cross.label)}`;
      const i = best.i;
      const extra = opts.tooltipExtra ? opts.tooltipExtra(i) : "";
      return `x ${opts.x[i].toFixed(1)} mm, y ${opts.y[i].toFixed(1)} mm<br>X ${fmtNum(opts.dx[i])} nm / Y ${fmtNum(opts.dy[i])} nm${extra}`;
    });
  }

  // 複数の図で共通に使うベクトルの倍率（mm / nm）
  function vectorScale(maps) {
    const lengths = maps.flatMap((m) => m.dx.map((v, i) => Math.hypot(v, m.dy[i]))).filter(Number.isFinite);
    return lengths.length && Math.max(...lengths) > 0 ? MAX_ARROW_MM / robustLimit(lengths) : 1;
  }
  const fmtNum = (v) => (Number.isFinite(v) ? v.toFixed(2) : "—");

  function arrow(ctx, x0, y0, x1, y1) {
    const len = Math.hypot(x1 - x0, y1 - y0);
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1);
    if (len > 4) {
      const a = Math.atan2(y1 - y0, x1 - x0), head = Math.min(4, len * 0.35);
      ctx.moveTo(x1, y1); ctx.lineTo(x1 - head * Math.cos(a - 0.45), y1 - head * Math.sin(a - 0.45));
      ctx.moveTo(x1, y1); ctx.lineTo(x1 - head * Math.cos(a + 0.45), y1 - head * Math.sin(a + 0.45));
    }
    ctx.stroke();
  }

  function drawScaleBar(ctx, w, h, pxPerNm) {
    const target = 40;
    const nm = niceTicks(0, target / pxPerNm, 2)[1] || 1;
    const len = nm * pxPerNm;
    ctx.strokeStyle = css("--text-primary"); ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(w - 16 - len, h - 14); ctx.lineTo(w - 16, h - 14); ctx.stroke();
    ctx.fillStyle = css("--text-secondary"); ctx.textAlign = "right"; ctx.textBaseline = "bottom";
    ctx.fillText(`${fmt(nm)} nm`, w - 16, h - 18);
  }

  function drawColorBar(ctx, w, h, lim, sequential, color) {
    const bw = Math.min(110, w * 0.35), bh = 8, x = w - bw - 6, y = h - 24;
    for (let i = 0; i < bw; i++) {
      const t = i / (bw - 1);
      ctx.fillStyle = color((sequential ? t : t * 2 - 1) * lim);
      ctx.fillRect(x + i, y, 1.5, bh);
    }
    ctx.fillStyle = css("--text-secondary"); ctx.textBaseline = "top";
    ctx.textAlign = "left"; ctx.fillText(sequential ? "0" : `−${fmt(lim)}`, x, y + bh + 2);
    ctx.textAlign = "right"; ctx.fillText(`${sequential ? "" : "+"}${fmt(lim)} nm`, x + bw, y + bh + 2);
  }

  // ---- 表の中の小さな折れ線（検証RMSEの推移） ----
  function sparkline(canvas, values, color) {
    const { ctx, w, h } = setup(canvas);
    const v = values.filter(Number.isFinite);
    if (v.length < 2) return;
    const mn = Math.min(...v), mx = Math.max(...v);
    ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath();
    v.forEach((y, i) => {
      const xx = 2 + (i / (v.length - 1)) * (w - 4);
      const yy = 2 + (1 - (y - mn) / (mx - mn || 1)) * (h - 4);
      i ? ctx.lineTo(xx, yy) : ctx.moveTo(xx, yy);
    });
    ctx.stroke();
  }

  return { line, hbar, box, waferMap, vectorScale, robustLimit, sparkline, series, css, esc, drawEmpty };
})();
