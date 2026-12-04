#!/usr/bin/env python3
"""Core ring audit library for the annular phase plate order.

All paths are passed as arguments; this module never runs code from the
untrusted extraction directories. Uses the TalbotScatter package itself for
the native 16-bit phase reduction.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/opt/pointwise-env/site-packages")

import numpy as np
from PIL import Image

from talbotscatter.native import parse_capture
from talbotscatter.fringe import Study
from talbotscatter.channels import optical_planes

CENTER_COL = 72
CENTER_ROW = 48
RADIUS_CELLS = 27
N_ANGLES = 512
PHASE_PERIOD_NM = 240.0
HEIGHT_ANCHOR_NM = 600.0
HEIGHT_MIN_NM = 500.0
HEIGHT_MAX_NM = 1150.0
EDGE_LIMIT_NM = 100.0
PHASE_TOL_RAD = 0.04
KEYWAY = {"col0": 97, "col1": 101, "row0": 45, "row1": 50}  # inclusive bounds per card
CONCESSION_SECTOR_DEG = (285.0, 360.0)
TWO_PI = 2.0 * np.pi


def wrap_pi(x):
    return (np.asarray(x, dtype=float) + np.pi) % TWO_PI - np.pi


# ---------------------------------------------------------------- geometry
def ring_samples(center=(CENTER_COL, CENTER_ROW), radius=RADIUS_CELLS, n=N_ANGLES,
                 angle_offset_deg=0.0):
    """512 real angles; angle grows from +column toward +row (row down)."""
    off = np.deg2rad(angle_offset_deg)
    theta = (TWO_PI * np.arange(n) / n + off) % TWO_PI
    cx, cy = center
    x = cx + radius * np.cos(theta)
    y = cy + radius * np.sin(theta)
    col = np.rint(x).astype(int)
    row = np.rint(y).astype(int)
    return theta, x, y, col, row


def register_ring_cells(center=(CENTER_COL, CENTER_ROW), radius=RADIUS_CELLS, n=N_ANGLES,
                        angle_offset_deg=0.0):
    """Compress consecutive identical nearest cells (linear run dedup)."""
    theta, x, y, col, row = ring_samples(center, radius, n, angle_offset_deg)
    regs = []
    for k in range(n):
        c, r = int(col[k]), int(row[k])
        if not regs or regs[-1]["col"] != c or regs[-1]["row"] != r:
            regs.append({"run_index": len(regs), "first_sample": k, "last_sample": k,
                         "col": c, "row": r, "theta_start": float(theta[k]),
                         "theta_end": float(theta[k]), "samples": [k]})
        else:
            regs[-1]["last_sample"] = k
            regs[-1]["theta_end"] = float(theta[k])
            regs[-1]["samples"].append(k)
    for reg in regs:
        ts = [theta[k] for k in reg["samples"]]
        reg["theta_mid"] = float(np.mean(ts))
        reg["n_samples"] = len(reg["samples"])
    return regs, theta, col, row


def cyclic_edges(regs):
    """Ordered necessary edges: consecutive registrations plus last->first."""
    edges = []
    m = len(regs)
    pairs = [(i, i + 1) for i in range(m - 1)] + [(m - 1, 0)]
    for ei, (a, b) in enumerate(pairs):
        ra, rb = regs[a], regs[b]
        edges.append({
            "edge_index": ei,
            "from_reg": a, "to_reg": b,
            "from_col": ra["col"], "from_row": ra["row"],
            "to_col": rb["col"], "to_row": rb["row"],
            "dcol": rb["col"] - ra["col"], "drow": rb["row"] - ra["row"],
            "closure": ei == m - 1,
            "theta_from": ra["theta_mid"], "theta_to": rb["theta_mid"],
        })
    return edges


def in_keyway(col, row, keyway=KEYWAY):
    return bool(keyway["col0"] <= col <= keyway["col1"] and
                keyway["row0"] <= row <= keyway["row1"])


def in_concession(theta_deg):
    lo, hi = CONCESSION_SECTOR_DEG
    t = float(theta_deg) % 360.0
    return bool(lo <= t <= hi)


# ---------------------------------------------------------------- optics
def load_optical_phase(zip_path, turn_id="normal-sense"):
    raw = Path(zip_path).read_bytes()
    capture = parse_capture(raw)
    study = Study(capture, {})
    pair = study.pair(turn_id)
    planes = optical_planes(study, pair)
    return capture, pair, planes


def phase_at_cells(phase_channel, regs):
    values = phase_channel.values
    flags = phase_channel.flags
    out = []
    for reg in regs:
        c, r = reg["col"], reg["row"]
        out.append({
            "col": c, "row": r,
            "phase_wrapped": float(values[r, c]) if np.isfinite(values[r, c]) else None,
            "phase_sigma": float(phase_channel.sigma[r, c]) if np.isfinite(phase_channel.sigma[r, c]) else None,
            "fit_flag": int(flags[r, c]),
            "valid": bool(phase_channel.valid[r, c]),
        })
    return out


def load_specimen_mask(capture):
    frame = capture.frame(capture.turn().specimen[0])
    return (frame.present > 0).astype(np.uint8), frame.spec.support_hash


def unwrap_ring(phases_wrapped, edges, regs):
    """Cumulative principal-increment unwrap along the registration chain;
    closure edge gets an explicit integer cycle correction."""
    n = len(regs)
    psi = np.full(n, np.nan)
    cycle = np.zeros(n, dtype=int)
    psi[0] = phases_wrapped[0]
    edge_rows = []
    for e in edges:
        a, b = e["from_reg"], e["to_reg"]
        pa = phases_wrapped[a]
        pb = phases_wrapped[b]
        base = {k: e[k] for k in ("edge_index", "from_reg", "to_reg", "from_col", "from_row",
                                  "to_col", "to_row", "dcol", "drow", "closure",
                                  "theta_from", "theta_to")}
        if pa is None or pb is None or not np.isfinite(pa) or not np.isfinite(pb):
            edge_rows.append({**base, "dphi_wrapped": None, "cycle_k": None,
                              "dphi_numbered": None})
            continue
        d_w = float(wrap_pi(pb - pa))
        if e["closure"]:
            k_close = int(round((psi[0] - psi[a] - d_w) / TWO_PI))
            d_num = d_w + TWO_PI * k_close
            edge_rows.append({**base, "dphi_wrapped": d_w, "cycle_k": k_close,
                              "dphi_numbered": float(d_num)})
        else:
            psi[b] = psi[a] + d_w
            cycle[b] = int(round((psi[b] - pb) / TWO_PI))
            edge_rows.append({**base, "dphi_wrapped": d_w,
                              "cycle_k": int(cycle[b] - cycle[a]),
                              "dphi_numbered": float(psi[b] - psi[a])})
    total = float(sum(row["dphi_numbered"] for row in edge_rows
                      if row["dphi_numbered"] is not None))
    return psi, cycle, edge_rows, total


def phase_to_height_nm(phi_numbered):
    return HEIGHT_ANCHOR_NM + PHASE_PERIOD_NM * np.asarray(phi_numbered, dtype=float) / TWO_PI


def height_to_phase_rad(h_nm):
    return TWO_PI * (np.asarray(h_nm, dtype=float) - HEIGHT_ANCHOR_NM) / PHASE_PERIOD_NM


# ---------------------------------------------------------------- profilometer
def load_profile(profile_dir):
    d = Path(profile_dir)
    src = json.loads((d / "source.json").read_text(encoding="utf-8"))
    h = np.array(Image.open(d / "height.png"))
    m = np.array(Image.open(d / "height-mask.png"))
    mask = (m > 0).astype(np.uint8)
    return src, h, mask


def _box_median(code, mask, bounds):
    x0, y0, x1, y1 = bounds
    sub_code = code[y0:y1, x0:x1]
    sub_mask = mask[y0:y1, x0:x1]
    vals = sub_code[sub_mask > 0]
    used_mask = True
    if vals.size == 0:
        vals = sub_code.ravel()
        used_mask = False
    return float(np.median(vals)), int(vals.size), used_mask


def calibrate_ruler(src, code, mask):
    """Per-trip common physical code ruler from the two gauge blocks using
    in-mask median codes (600 nm and 840 nm)."""
    sites = src["reference_sites_nm"]
    (b1, h1), (b2, h2) = [(s["bounds_xyxy"], float(s["height_nm"])) for s in sites]
    c1, n1, m1 = _box_median(code, mask, b1)
    c2, n2, m2 = _box_median(code, mask, b2)
    slope = (h2 - h1) / (c2 - c1)
    intercept = h1 - slope * c1
    return {"code_600_median": c1, "code_840_median": c2, "n_600": n1, "n_840": n2,
            "block1_maskmed": m1, "block2_maskmed": m2,
            "slope_nm_per_code": slope, "intercept_nm": intercept,
            "h600_check_nm": float(slope * c1 + intercept),
            "h840_check_nm": float(slope * c2 + intercept)}


def codes_to_nm(code, cal):
    return cal["slope_nm_per_code"] * code + cal["intercept_nm"]


def profile_ring_heights(code, mask, cal, regs):
    rows = []
    for reg in regs:
        c, r = reg["col"], reg["row"]
        if 0 <= r < code.shape[0] and 0 <= c < code.shape[1] and mask[r, c] > 0:
            rows.append({"col": c, "row": r, "code": int(code[r, c]),
                         "height_nm": float(codes_to_nm(code[r, c], cal)),
                         "masked": True})
        else:
            rows.append({"col": c, "row": r, "code": None, "height_nm": None, "masked": False})
    return rows


def edge_height_diffs(height_rows, edges):
    by_cell = {(h["col"], h["row"]): h for h in height_rows}
    out = []
    for e in edges:
        ha = by_cell[(e["from_col"], e["from_row"])]
        hb = by_cell[(e["to_col"], e["to_row"])]
        row = {k: e[k] for k in ("edge_index", "from_reg", "to_reg", "from_col", "from_row",
                                 "to_col", "to_row", "dcol", "drow", "closure",
                                 "theta_from", "theta_to")}
        if ha["height_nm"] is None or hb["height_nm"] is None:
            row.update({"dh_nm": None, "abs_dh_nm": None, "evidence": "missing_mask"})
        else:
            dh = hb["height_nm"] - ha["height_nm"]
            row.update({"dh_nm": float(dh), "abs_dh_nm": float(abs(dh)),
                        "h_from": ha["height_nm"], "h_to": hb["height_nm"],
                        "code_from": ha["code"], "code_to": hb["code"],
                        "evidence": "evidenced"})
        out.append(row)
    return out


def circular_error_rad(phi_meas_wrapped, h_nm):
    phi_h = height_to_phase_rad(h_nm)
    return wrap_pi(np.asarray(phi_meas_wrapped, dtype=float) - phi_h)
