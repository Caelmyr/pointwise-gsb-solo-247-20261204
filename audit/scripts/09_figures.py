#!/usr/bin/env python3
"""Render review figures with PIL (no matplotlib):
1) order-ring-map.png  : annulus design heights + r27 registration + keyway seam E199 + sector
2) edge-steps.png      : per-form |physical edge dh| on every registered ring edge
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/workspace/audit/scripts")
import ringlib as R

OUT = Path("/workspace/audit/out")
ORDER = Path("/workspace/audit/out/order")
PKT = Path("/workspace/audit/out/order-packet")

try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    FONT_S = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    FONT_B = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
except Exception:
    FONT = FONT_S = FONT_B = ImageFont.load_default()

# ------------------------------------------------------------ figure 1: ring map
order = json.loads((ORDER / "production-order.json").read_text(encoding="utf-8"))
ann = np.genfromtxt(ORDER / "adopted-height-annulus.csv", delimiter=",", names=True,
                    encoding="utf-8")
regs, _, _, _ = R.register_ring_cells()
edges = R.cyclic_edges(regs)

S = 7  # scale pixels per native cell
Wc, Hc = 146, 98
pad = 70
img = Image.new("RGB", (Wc * S + 2 * pad, Hc * S + 2 * pad + 40), "white")
d = ImageDraw.Draw(img, "RGBA")
ox, oy = pad, pad + 20


def px(c, r):
    return ox + c * S, oy + r * S


# height colormap (600 blue -> 840 red)
hmin, hmax = 599.98, 838.96

def hcolor(h):
    t = np.clip((h - hmin) / (hmax - hmin), 0, 1)
    # blue-cyan-yellow-red
    stops = [(0.0, (40, 60, 180)), (0.35, (40, 180, 220)),
             (0.65, (240, 210, 60)), (1.0, (210, 40, 40))]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]; t1, c1 = stops[i + 1]
        if t0 <= t <= t1:
            u = (t - t0) / (t1 - t0)
            return tuple(int(c0[k] + (c1[k] - c0[k]) * u) for k in range(3))
    return stops[-1][1]

for row in ann:
    c, r = int(row["col"]), int(row["row"])
    d.rectangle([ox + c * S, oy + r * S, ox + (c + 1) * S - 1, oy + (r + 1) * S - 1],
                fill=hcolor(row["adopted_height_nm"]))

# concession sector wedge 285..360 at r 17..38 (overlay)
cx, cy = px(R.CENTER_COL + 0.5, R.CENTER_ROW + 0.5)
r_out = 38 * S
r_in = 17 * S
# PIL angles: 0 at +x, clockwise positive in screen coords because y down; our
# theta convention matches screen atan2(row-down, col-right), so draw pieslice
# with start=-75? PIL pieslice angles measured clockwise from +x in screen? Use
# polygon fan instead to be safe.
def fan(radius, t0, t1, n=120):
    ts = np.deg2rad(np.linspace(t0, t1, n))
    return [(cx + radius * np.cos(t), cy + radius * np.sin(t)) for t in ts]

wedge_outer = fan(r_out, 285, 360)
wedge_inner = fan(r_in, 360, 285)
d.polygon(wedge_outer + wedge_inner, fill=(30, 120, 220, 46))

# r=27 registered polyline
pts = [px(rg["col"] + 0.5, rg["row"] + 0.5) for rg in regs]
d.line(pts + [pts[0]], fill=(20, 20, 20), width=2)
for rg in regs:
    x, y = px(rg["col"] + 0.5, rg["row"] + 0.5)
    d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(20, 20, 20))

# keyway rectangle inclusive cells 97..101 / 45..50
k = R.KEYWAY
d.rectangle([ox + k["col0"] * S, oy + k["row0"] * S,
             ox + (k["col1"] + 1) * S - 1, oy + (k["row1"] + 1) * S - 1],
            outline=(255, 170, 0), width=3)
d.text((ox + k["col1"] * S - 150, oy + (k["row0"] - 1) * S - 18), "East keyway cols97-101 rows45-50",
       fill=(200, 120, 0), font=FONT_S)

# registered seam E199: (99,47)->(99,48)
e199 = next(e for e in edges if e["edge_index"] == 199)
x0, y0 = px(e199["from_col"] + 0.5, e199["from_row"] + 0.5)
x1, y1 = px(e199["to_col"] + 0.5, e199["to_row"] + 0.5)
d.line([x0, y0, x1, y1], fill=(220, 0, 0), width=6)
d.polygon([(x1, y1 - 8), (x1 - 7, y1 + 4), (x1 + 7, y1 + 4)], fill=(220, 0, 0))
d.text((x1 + 14, y1 - 30), "E199 REGISTERED SEAM\n(99,47)->(99,48)\ndesign -238.6 nm",
       fill=(200, 0, 0), font=FONT_S)

# center + ring radii labels
d.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=(0, 0, 0))
d.text((cx + 8, cy - 20), "center (72,48)", fill=(0, 0, 0), font=FONT_S)
d.text((ox + 6, oy + 6), "r17 inner / r38 outer (original mask 3624 cells)", fill=(0, 0, 0), font=FONT_S)
d.text((ox + 6, oy + Hc * S - 22), "r27 stylus line: 512 angles -> 201 registrations (head/tail both cell (99,48), the two cycle ends)",
       fill=(0, 0, 0), font=FONT_S)
d.text((pad, 18), "Annular phase plate order - scheme Alpha: single-valued adopted height raster (nm, color 600->839); blue wedge = card concession sector 285-360 (not invoked)",
       fill=(0, 0, 0), font=FONT_B)
img.save(OUT / "order-ring-map.png")
print("wrote", OUT / "order-ring-map.png", img.size)

# ------------------------------------------------------------ figure 2: edge steps
audit = json.loads((OUT / "return-audit.json").read_text(encoding="utf-8"))
forms = list("abcdef")
PW, PH = 1500, 1040
fig = Image.new("RGB", (PW, PH), "white")
dd = ImageDraw.Draw(fig)
dd.text((20, 14), "Per-edge independent physical height difference on the actual r27 ring line (own gauge-block ruler; red dash = 100 nm mechanical limit)",
        fill=(0, 0, 0), font=FONT_B)
panel_w, panel_h = 720, 300
x0s = [20, 760]
y0s = [46, 372, 698]
for idx, f in enumerate(forms):
    px0, py0 = x0s[idx % 2], y0s[idx // 2]
    dd.rectangle([px0, py0, px0 + panel_w, py0 + panel_h], outline=(120, 120, 120), width=1)
    title = f"ring-form-{f}"
    verdict = {"a": "ACCEPT (= order Alpha piece)", "b": "REJECT: unauthorized E71/E117",
               "c": "Beta: continuous mechanics / optical concession", "d": "REJECT: wrong seams E61/E80",
               "e": "HOLD: mask gap E67-122", "f": "HOLD/non-Alpha: gap E56-86"}[f]
    dd.text((px0 + 12, py0 + 8), title + "  " + verdict, fill=(0, 0, 0), font=FONT_B)
    # plot area
    gx, gy, gw, gh = px0 + 55, py0 + 55, panel_w - 80, panel_h - 110
    ymax = 260.0
    # axes
    dd.line([gx, gy, gx, gy + gh], fill=(0, 0, 0), width=1)
    dd.line([gx, gy + gh, gx + gw, gy + gh], fill=(0, 0, 0), width=1)
    for v in (0, 100, 200):
        yy = gy + gh - v / ymax * gh
        dd.line([gx - 4, yy, gx + gw, yy], fill=(220, 220, 220), width=1)
        dd.text((gx - 44, yy - 8), str(v), fill=(80, 80, 80), font=FONT_S)
    y100 = gy + gh - 100 / ymax * gh
    dd.line([gx, y100, gx + gw, y100], fill=(220, 0, 0), width=2)
    dd.text((gx + gw - 190, y100 - 18), "100 nm limit (registered seam excepted)", fill=(200, 0, 0), font=FONT_S)
    # edge series from the profile edge audit stored in production-order for a;
    # for all forms recompute from return-audit? It only stores big edges. Recompute:
    src, code, mask = R.load_profile(f"/workspace/audit/extract/ring-form-{f}-profilometer")
    cal = R.calibrate_ruler(src, code, mask)
    hrows = R.profile_ring_heights(code, mask, cal, regs)
    ed = R.edge_height_diffs(hrows, edges)
    m = len(ed)
    bw = max(1.0, gw / m * 0.7)
    for e in ed:
        i = e["edge_index"]
        x = gx + i / m * gw
        if e["abs_dh_nm"] is None:
            dd.rectangle([x, gy + gh - 6, x + max(2, gw / m), gy + gh], fill=(120, 120, 120))
            continue
        val = min(e["abs_dh_nm"], ymax)
        y = gy + gh - val / ymax * gh
        authorized = (f == "a" and i == 199) or (f == "e" and i == 199)
        color = (220, 0, 0) if e["abs_dh_nm"] > 100 else (40, 110, 200)
        if authorized:
            color = (255, 140, 0)
        dd.rectangle([x, y, x + bw, gy + gh], fill=color)
    # annotate big edges
    for b in audit["forms"][f]["profile"]["edges_over_100nm"]:
        i = b["edge_index"]
        x = gx + (i + 0.5) / m * gw
        val = min(b["abs_dh_nm"], ymax)
        y = gy + gh - val / ymax * gh
        tag = f"E{i} {b['abs_dh_nm']:.0f}"
        dd.text((x - 30, max(gy + 4, y - 30)), tag, fill=(200, 0, 0), font=FONT_S)
    dd.text((gx, gy + gh + 8), "edge index along 512-angle registration (0..200; E200 degenerate same-cell closure)",
            fill=(80, 80, 80), font=FONT_S)

fig.save(OUT / "edge-steps-all-forms.png")
print("wrote", OUT / "edge-steps-all-forms.png", fig.size)

# also download workbench phase-gradient layer PNGs via HTTP for the packet
import urllib.request
for rid, name in [("run-940a0948507db7683522470118ad", "order"),
                  ("run-c49803eb6089cc6f98477f53158c", "form-a")]:
    url = f"http://127.0.0.1:20650/api/results/{rid}/layers/projected-wrapped-slope.png"
    try:
        data = urllib.request.urlopen(url, timeout=60).read()
        (PKT / f"workbench-{name}-projected-slope.png").write_bytes(data)
        print("downloaded layer", name, len(data))
    except Exception as exc:
        print("layer download failed", name, exc)
