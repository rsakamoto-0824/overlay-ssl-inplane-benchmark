// 外部ライブラリを使わない小さなグラフ描画（Canvas）。社内PCでオフラインでも動くようにするため。
"use strict";

const Charts = (() => {
  const FONT = '12px "Segoe UI", "Hiragino Sans", "Meiryo", sans-serif';
  const PAD = { left: 56, right: 16, top: 26, bottom: 36 };
  const WAFER_RADIUS_MM = 150;
  const MARKER_RADIUS = 4;
  const MAX_ARROW_MM = 18;
  const DOT_RADIUS_MM = 2.5;   // 隣の Shot の Mark とは約 2 mm しか離れないため小さめ
  const HIT_RADIUS_PX = 10;

  const css = (name) => getComputedStyle(document.body).getPropertyValue(name).trim();
  const series = (i) => css(`--series-${(i % 4) + 1}`);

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

  // ---- 折れ線（横軸はエポック） ----
  function line(canvas, opts) {
    const list = (opts.series || []).filter((s) => s.points.length);
    if (!list.length) return drawEmpty(canvas, "データがありません");
    const { ctx, w, h } = setup(canvas);
    const logY = !!opts.logY;
    const ty = (v) => (logY ? Math.log10(Math.max(v, 1e-12)) : v);
    const xs = list.flatMap((s) => s.points.map((p) => p[0]));
    const ys = list.flatMap((s) => s.points.map((p) => ty(p[1]))).filter(Number.isFinite);
    let x0 = Math.min(...xs), x1 = Math.max(...xs);
    if (x0 === x1) x1 = x0 + 1;
    let y0 = Math.min(...ys), y1 = Math.max(...ys);
    if (!logY && opts.zeroBase) y0 = Math.min(0, y0);
    const span = y1 - y0 || 1;
    y0 -= span * 0.05; y1 += span * 0.05;
    const pw = w - PAD.left - PAD.right, ph = h - PAD.top - PAD.bottom;
    const sx = (v) => PAD.left + ((v - x0) / (x1 - x0)) * pw;
    const sy = (v) => PAD.top + (1 - (ty(v) - y0) / (y1 - y0)) * ph;

    // 目盛りと格子（控えめに）
    ctx.strokeStyle = css("--grid"); ctx.fillStyle = css("--text-secondary"); ctx.lineWidth = 1;
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    const yt = logY ? logTicks(y0, y1) : niceTicks(y0, y1);
    yt.forEach((t) => {
      if (t < y0 || t > y1) return;
      const yy = PAD.top + (1 - (t - y0) / (y1 - y0)) * ph;
      ctx.beginPath(); ctx.moveTo(PAD.left, yy); ctx.lineTo(w - PAD.right, yy); ctx.stroke();
      ctx.fillText(logY ? fmt(Math.pow(10, t)) : fmt(t), PAD.left - 6, yy);
    });
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    niceTicks(x0, x1, 6).forEach((t) => { if (t >= x0 && t <= x1) ctx.fillText(fmt(t), sx(t), h - PAD.bottom + 6); });
    if (opts.xLabel) ctx.fillText(opts.xLabel, PAD.left + pw / 2, h - 14);
    if (opts.yLabel) { ctx.textAlign = "left"; ctx.fillText(opts.yLabel, 4, 6); }

    if (opts.vline != null) {
      ctx.strokeStyle = css("--text-secondary"); ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(sx(opts.vline), PAD.top); ctx.lineTo(sx(opts.vline), PAD.top + ph); ctx.stroke();
      ctx.setLineDash([]);
    }
    list.forEach((s) => {
      ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.lineJoin = "round";
      ctx.beginPath();
      s.points.forEach((p, i) => (i ? ctx.lineTo(sx(p[0]), sy(p[1])) : ctx.moveTo(sx(p[0]), sy(p[1]))));
      ctx.stroke();
    });
    // 凡例（2系列以上）
    if (list.length > 1) {
      const widths = list.map((s) => ctx.measureText(s.name).width + 34);
      let lx = w - PAD.right - widths.reduce((a, b) => a + b, 0) + 16;
      ctx.textBaseline = "middle"; ctx.textAlign = "left";
      list.forEach((s, i) => {
        ctx.fillStyle = s.color; ctx.fillRect(lx, 10, 14, 3);
        ctx.fillStyle = css("--text-primary"); ctx.fillText(s.name, lx + 18, 11);
        lx += widths[i];
      });
    }
    attachHover(canvas, (mx) => {
      if (mx < PAD.left || mx > w - PAD.right) return null;
      const xv = x0 + ((mx - PAD.left) / pw) * (x1 - x0);
      const rows = list.map((s) => {
        let best = s.points[0];
        s.points.forEach((p) => { if (Math.abs(p[0] - xv) < Math.abs(best[0] - xv)) best = p; });
        return { s, p: best };
      });
      return `<b>${esc(opts.xLabel || "x")} ${fmt(rows[0].p[0])}</b><br>` +
        rows.map((r) => `<span class="sw" style="background:${r.s.color}"></span>${esc(r.s.name)}: ${fmt(r.p[1])}`).join("<br>");
    });
  }

  // ---- 横向きの棒（条件名が長いため横向き） ----
  function hbar(canvas, opts) {
    const cats = opts.categories || [];
    if (!cats.length) return drawEmpty(canvas, "データがありません");
    const { ctx, w, h } = setup(canvas);
    const labelW = Math.min(360, w * 0.45);
    const left = labelW + 10, right = 50, top = 28, bottom = 30;
    const pw = w - left - right, ph = h - top - bottom;
    const max = Math.max(...opts.series.flatMap((s) => s.values).filter(Number.isFinite), 1e-9) * 1.05;
    const band = ph / cats.length;
    const n = opts.series.length;
    const gap = 2;
    const barH = Math.max(3, Math.min(14, (band - 6 - gap * (n - 1)) / n));
    const sx = (v) => left + (v / max) * pw;
    ctx.strokeStyle = css("--grid"); ctx.fillStyle = css("--text-secondary"); ctx.textAlign = "center"; ctx.textBaseline = "top";
    niceTicks(0, max, 6).forEach((t) => {
      if (t > max) return;
      ctx.beginPath(); ctx.moveTo(sx(t), top); ctx.lineTo(sx(t), top + ph); ctx.stroke();
      ctx.fillText(fmt(t), sx(t), top + ph + 6);
    });
    if (opts.xLabel) { ctx.textAlign = "right"; ctx.fillText(opts.xLabel, w - right, h - 14); }
    const hits = [];
    cats.forEach((c, i) => {
      const yc = top + band * i + band / 2;
      ctx.fillStyle = opts.highlight === i ? css("--text-primary") : css("--text-secondary");
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      let label = c;
      while (ctx.measureText(label).width > labelW - 4 && label.length > 4) label = label.slice(0, -2);
      if (label !== c) label += "…";
      ctx.fillText(label, left - 8, yc);
      const groupH = n * barH + (n - 1) * gap;
      opts.series.forEach((s, j) => {
        const v = s.values[i];
        if (!Number.isFinite(v)) return;
        const y = yc - groupH / 2 + j * (barH + gap);
        ctx.fillStyle = s.color;
        roundRight(ctx, left, y, sx(v) - left, barH, Math.min(4, barH / 2));
        hits.push({ x0: left, x1: Math.max(sx(v), left + 6), y0: y - 1, y1: y + barH + 1, c, s, v });
      });
    });
    let lx = left; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    opts.series.forEach((s) => {
      ctx.fillStyle = s.color; ctx.fillRect(lx, 10, 12, 8);
      ctx.fillStyle = css("--text-primary"); ctx.fillText(s.name, lx + 16, 14);
      lx += ctx.measureText(s.name).width + 32;
    });
    attachHover(canvas, (mx, my) => {
      const hit = hits.find((b) => mx >= b.x0 && mx <= b.x1 + 4 && my >= b.y0 && my <= b.y1);
      return hit ? `<b>${esc(hit.c)}</b><br><span class="sw" style="background:${hit.s.color}"></span>${esc(hit.s.name)}: ${fmt(hit.v)}` : null;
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
    const labelW = Math.min(360, w * 0.45);
    const left = labelW + 10, right = 30, top = 12, bottom = 30;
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
      ctx.fillStyle = css("--text-secondary"); ctx.textAlign = "right"; ctx.textBaseline = "middle";
      let label = c;
      while (ctx.measureText(label).width > labelW - 4 && label.length > 4) label = label.slice(0, -2);
      if (label !== c) label += "…";
      ctx.fillText(label, left - 8, yc);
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

  // ---- Wafer Map ----
  // opts: {x, y, dx, dy, view: "vector"|"dx"|"dy", ring: bool[], cross: [{x,y,label}], vectorScale, colorLimit, onlyRing}
  function waferMap(canvas, opts) {
    const { ctx, w, h } = setup(canvas);
    const size = Math.min(w, h);
    const margin = 18;
    const scale = (size / 2 - margin) / WAFER_RADIUS_MM;      // px / mm
    const cx = w / 2, cy = h / 2;
    const px = (x) => cx + x * scale, py = (y) => cy - y * scale;
    ctx.strokeStyle = css("--border"); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(cx, cy, WAFER_RADIUS_MM * scale, 0, Math.PI * 2); ctx.stroke();
    const n = opts.x.length;
    const show = (i) => (!opts.onlyRing || (opts.ring && opts.ring[i]));
    const hits = [];
    if (opts.view === "vector") {
      // ベクトルの倍率：指定がなければ最大長が約 18 mm（Shot 1個分弱）になるように
      let vs = opts.vectorScale;
      if (!vs) {
        let maxLen = 0;
        for (let i = 0; i < n; i++) if (show(i) && Number.isFinite(opts.dx[i])) maxLen = Math.max(maxLen, Math.hypot(opts.dx[i], opts.dy[i] || 0));
        vs = maxLen > 0 ? MAX_ARROW_MM / maxLen : 1;      // mm / nm
      }
      ctx.strokeStyle = css("--text-primary"); ctx.lineWidth = 1.2;
      for (let i = 0; i < n; i++) {
        if (!show(i) || !Number.isFinite(opts.dx[i]) || !Number.isFinite(opts.dy[i])) continue;
        const x0 = px(opts.x[i]), y0 = py(opts.y[i]);
        const x1 = px(opts.x[i] + opts.dx[i] * vs), y1 = py(opts.y[i] + opts.dy[i] * vs);
        arrow(ctx, x0, y0, x1, y1);
        hits.push({ x: x0, y: y0, i });
      }
      drawScaleBar(ctx, w, h, vs * scale);
      opts.usedVectorScale = vs;
    } else {
      const key = opts.view;
      const vals = opts[key];
      let lim = opts.colorLimit;
      if (!lim) {
        const abs = [];
        for (let i = 0; i < n; i++) if (show(i) && Number.isFinite(vals[i])) abs.push(Math.abs(vals[i]));
        abs.sort((a, b) => a - b);
        lim = abs.length ? abs[Math.floor(abs.length * 0.98)] || abs[abs.length - 1] : 1;
        lim = lim || 1;
      }
      const r = Math.max(3, scale * DOT_RADIUS_MM);
      for (let i = 0; i < n; i++) {
        if (!show(i) || !Number.isFinite(vals[i])) continue;
        ctx.fillStyle = divergingColor(vals[i] / lim);
        // 隠した点は四角、見えている点は丸（色に頼らず形で区別）
        if (opts.ring && opts.ring[i]) ctx.fillRect(px(opts.x[i]) - r, py(opts.y[i]) - r, 2 * r, 2 * r);
        else { ctx.beginPath(); ctx.arc(px(opts.x[i]), py(opts.y[i]), r, 0, Math.PI * 2); ctx.fill(); }
        hits.push({ x: px(opts.x[i]), y: py(opts.y[i]), i });
      }
      drawColorBar(ctx, w, h, lim);
      opts.usedColorLimit = lim;
    }
    if (opts.ring && opts.view === "vector") {
      // 隠した点の印は色に頼らない中立色の細い輪（発散カラーの赤と混同しないため）
      ctx.strokeStyle = css("--text-primary"); ctx.lineWidth = 1;
      const ringR = MARKER_RADIUS;
      for (let i = 0; i < n; i++) {
        if (!opts.ring[i] || opts.onlyRing) continue;
        ctx.beginPath(); ctx.arc(px(opts.x[i]), py(opts.y[i]), ringR, 0, Math.PI * 2); ctx.stroke();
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
    return opts;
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

  function drawColorBar(ctx, w, h, lim) {
    const bw = 110, bh = 8, x = w - bw - 14, y = h - 22;
    for (let i = 0; i < bw; i++) { ctx.fillStyle = divergingColor((i / (bw - 1)) * 2 - 1); ctx.fillRect(x + i, y, 1, bh); }
    ctx.fillStyle = css("--text-secondary"); ctx.textBaseline = "top";
    ctx.textAlign = "left"; ctx.fillText(`−${fmt(lim)}`, x, y + bh + 2);
    ctx.textAlign = "right"; ctx.fillText(`+${fmt(lim)} nm`, x + bw, y + bh + 2);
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

  return { line, hbar, box, waferMap, sparkline, series, css, esc, drawEmpty };
})();
