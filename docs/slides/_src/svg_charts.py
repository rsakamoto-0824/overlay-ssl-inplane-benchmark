"""スライド用の小さな SVG グラフ（標準ライブラリのみ）。値はすべて呼び出し側が渡す実データ。"""

from __future__ import annotations

import math
from html import escape

# 系列の色（dataviz の検証済み順序：青・橙）。参考線・従来法は灰色
COLOR_PT = "#257de0"
COLOR_UNET = "#f47230"
COLOR_BASE = "#8a8069"
COLOR_X = "#257de0"
COLOR_Y = "#f47230"
INK = "#3d372e"
MUTED = "#8a8069"
GRID = "#e6dfd0"
DIV_NEG = "#257de0"
DIV_MID = "#e6e1d6"
DIV_POS = "#ec4647"
FONT = 'font-family="-apple-system, Segoe UI, Hiragino Sans, Meiryo, sans-serif"'


def nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1
    step0 = (hi - lo) / count
    mag = 10 ** math.floor(math.log10(step0))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= step0)
    first = math.ceil(lo / step) * step
    ticks, v = [], first
    while v <= hi + step * 1e-9:
        ticks.append(round(v, 10))
        v += step
    return ticks


def fmt(v: float) -> str:
    return f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}"


def text(x, y, s, size=12, anchor="start", color=INK, weight="normal") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{color}" '
            f'font-weight="{weight}" {FONT}>{escape(str(s))}</text>')


def legend(items: list[tuple[str, str]], x: float, y: float) -> str:
    out = []
    for name, color in items:
        out.append(f'<rect x="{x:.1f}" y="{y - 9:.1f}" width="12" height="10" rx="2" fill="{color}"/>')
        out.append(text(x + 17, y, name, 12))
        x += 30 + 7.5 * len(name) * (1.7 if any(ord(c) > 255 for c in name) else 1)
    return "".join(out)


def hbar(rows: list[dict], width=560, height=440, x_max=None, label_w=220, title="",
         ref_value=None, ref_label="") -> str:
    """横棒。rows: {label, value, color, note?}。ref_value に縦の参考線。"""
    top, bottom, right = 30, 30, 46
    pw = width - label_w - right
    ph = height - top - bottom
    vmax = x_max or max(r["value"] for r in rows) * 1.08
    band = ph / len(rows)
    bar_h = min(18, band * 0.68)
    sx = lambda v: label_w + v / vmax * pw
    out = [f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" role="img">']
    if title:
        out.append(text(label_w, 16, title, 13, weight="bold"))
    for t in nice_ticks(0, vmax, 5):
        if t > vmax:
            continue
        out.append(f'<line x1="{sx(t):.1f}" y1="{top}" x2="{sx(t):.1f}" y2="{top + ph}" stroke="{GRID}"/>')
        out.append(text(sx(t), top + ph + 16, fmt(t), 11, "middle", MUTED))
    for i, r in enumerate(rows):
        yc = top + band * (i + 0.5)
        out.append(text(label_w - 8, yc + 4, r["label"], 12, "end", INK if not r.get("dim") else MUTED))
        w = max(sx(r["value"]) - label_w, 1)
        out.append(f'<rect x="{label_w}" y="{yc - bar_h / 2:.1f}" width="{w:.1f}" height="{bar_h:.1f}" '
                   f'rx="3" fill="{r["color"]}"/>')
        out.append(text(sx(r["value"]) + 5, yc + 4, fmt(r["value"]), 11, "start", INK))
    if ref_value is not None:
        out.append(f'<line x1="{sx(ref_value):.1f}" y1="{top - 4}" x2="{sx(ref_value):.1f}" y2="{top + ph}" '
                   f'stroke="{MUTED}" stroke-dasharray="4 3" stroke-width="1.5"/>')
        out.append(text(sx(ref_value) + 4, top - 8, ref_label, 11, "start", MUTED))
    out.append(text(label_w + pw, height - 2, "RMSE（nm、X・Y の平均）", 11, "end", MUTED))
    out.append("</svg>")
    return "".join(out)


def dot_pairs(groups: list[dict], width=560, height=300, x_label="", zero_line=True) -> str:
    """差の点図。groups: {label, values:[(value, color, name)]}。0 を基準線にする。"""
    label_w, top, bottom, right = 200, 20, 34, 20
    vals = [v for g in groups for v, _, _ in g["values"]]
    lo, hi = min(vals + [0]), max(vals + [0])
    span = hi - lo or 1
    lo, hi = lo - span * 0.08, hi + span * 0.08
    pw, ph = width - label_w - right, height - top - bottom
    sx = lambda v: label_w + (v - lo) / (hi - lo) * pw
    band = ph / len(groups)
    out = [f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" role="img">']
    for t in nice_ticks(lo, hi, 5):
        if lo <= t <= hi:
            out.append(f'<line x1="{sx(t):.1f}" y1="{top}" x2="{sx(t):.1f}" y2="{top + ph}" stroke="{GRID}"/>')
            out.append(text(sx(t), top + ph + 15, f"{t:+.2f}" if t else "0", 11, "middle", MUTED))
    if zero_line:
        out.append(f'<line x1="{sx(0):.1f}" y1="{top}" x2="{sx(0):.1f}" y2="{top + ph}" stroke="{INK}" stroke-width="1.2"/>')
    for i, g in enumerate(groups):
        yc = top + band * (i + 0.5)
        out.append(text(label_w - 8, yc + 4, g["label"], 12, "end"))
        n = len(g["values"])
        for j, (v, color, _) in enumerate(g["values"]):
            y = yc + (j - (n - 1) / 2) * 9
            out.append(f'<circle cx="{sx(v):.1f}" cy="{y:.1f}" r="5" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>')
    out.append(text(label_w + pw, height - 2, x_label, 11, "end", MUTED))
    out.append("</svg>")
    return "".join(out)


def small_lines(panels: list[dict], cols=3, width=1100, height=380, y_max=None, y_min=None, ref_label="") -> str:
    """小さな折れ線の並び。panels: {title, series:[(name, color, [(x,y)])], ref, best}"""
    rows = math.ceil(len(panels) / cols)
    pw_all, ph_all = width / cols, (height - 22) / rows
    left, top, bottom, right = 40, 22, 26, 10
    ys = [y for p in panels for _, _, pts in p["series"] for _, y in pts]
    y_hi = y_max or max(ys) * 1.05
    y_lo = y_min if y_min is not None else min(min(ys), min((p["ref"] for p in panels if p.get("ref") is not None), default=min(ys))) * 0.9
    out = [f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" role="img">']
    for k, p in enumerate(panels):
        ox, oy = (k % cols) * pw_all, (k // cols) * ph_all
        pw, ph = pw_all - left - right, ph_all - top - bottom
        xs = [x for _, _, pts in p["series"] for x, _ in pts]
        x_hi = max(xs) if xs else 1
        sx = lambda v: ox + left + (v - 1) / max(x_hi - 1, 1) * pw
        sy = lambda v: oy + top + (1 - (min(v, y_hi) - y_lo) / (y_hi - y_lo)) * ph
        out.append(text(ox + left, oy + 14, p["title"], 12, weight="bold"))
        for t in nice_ticks(y_lo, y_hi, 4):
            if y_lo <= t <= y_hi:
                out.append(f'<line x1="{ox + left}" y1="{sy(t):.1f}" x2="{ox + left + pw}" y2="{sy(t):.1f}" stroke="{GRID}"/>')
                out.append(text(ox + left - 5, sy(t) + 4, fmt(t), 10, "end", MUTED))
        for t in nice_ticks(1, x_hi, 4):
            if 1 <= t <= x_hi:
                out.append(text(sx(t), oy + top + ph + 14, f"{t:g}", 10, "middle", MUTED))
        if p.get("ref") is not None:
            out.append(f'<line x1="{ox + left}" y1="{sy(p["ref"]):.1f}" x2="{ox + left + pw}" y2="{sy(p["ref"]):.1f}" '
                       f'stroke="{MUTED}" stroke-dasharray="4 3" stroke-width="1.3"/>')
        if p.get("best"):
            out.append(f'<line x1="{sx(p["best"]):.1f}" y1="{oy + top}" x2="{sx(p["best"]):.1f}" y2="{oy + top + ph}" '
                       f'stroke="{INK}" stroke-dasharray="2 3" stroke-width="1"/>')
        for _, color, pts in p["series"]:
            d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
            out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
    out.append("</svg>")
    return "".join(out)


def wafer_quiver(x, y, dx, dy, hidden, scale_mm_per_nm, size=330, title="", only_hidden=False,
                 scale_bar_nm=None) -> str:
    """Wafer のベクトル図。hidden の点は ○ で囲む。"""
    margin = 14
    s = (size / 2 - margin) / 150.0
    c = size / 2
    out = [f'<svg viewBox="0 0 {size} {size + 44}" xmlns="http://www.w3.org/2000/svg" role="img">']
    out.append(text(4, 14, title, 14, weight="bold"))
    cy0 = c + 22
    out.append(f'<circle cx="{c}" cy="{cy0}" r="{150 * s:.1f}" fill="none" stroke="{GRID}" stroke-width="1.5"/>')
    for i in range(len(x)):
        if only_hidden and not hidden[i]:
            continue
        if not (math.isfinite(dx[i]) and math.isfinite(dy[i])):
            continue
        x0, y0 = c + x[i] * s, cy0 - y[i] * s
        x1 = c + (x[i] + dx[i] * scale_mm_per_nm) * s
        y1 = cy0 - (y[i] + dy[i] * scale_mm_per_nm) * s
        color = COLOR_Y if hidden[i] and not only_hidden else INK
        out.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{color}" stroke-width="1.8" stroke-linecap="round"/>')
        out.append(f'<circle cx="{x0:.1f}" cy="{y0:.1f}" r="1.6" fill="{color}"/>')
    if scale_bar_nm:
        L = scale_bar_nm * scale_mm_per_nm * s
        out.append(f'<line x1="{size - 10 - L:.1f}" y1="{size + 36}" x2="{size - 10}" y2="{size + 36}" stroke="{INK}" stroke-width="2"/>')
        out.append(text(size - 10 - L - 6, size + 40, f"{scale_bar_nm:g} nm", 12, "end", MUTED))
    out.append("</svg>")
    return "".join(out)
