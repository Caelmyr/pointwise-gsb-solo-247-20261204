#!/usr/bin/env python3
"""Characterize the concession-sector (scheme beta) variants c/d/f optics and
the mechanically-continuous profile design of c/f."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/workspace/audit/scripts")
import ringlib as R

INPUTS = Path("/workspace/data/annular-phase-inputs")
EXTRACT = Path("/workspace/audit/extract")

regs, _, _, _ = R.register_ring_cells()
edges = R.cyclic_edges(regs)
cap_s, _, pl_s = R.load_optical_phase(str(INPUTS / "substrate-optic.zip"))
pw_s = pl_s.phase.values

for f in ["c", "f"]:
    cap, _, pl = R.load_optical_phase(str(INPUTS / f"ring-form-{f}-optic.zip"))
    pw = pl.phase.values
    print("=" * 70, "FORM", f, "OPTIC sector detail")
    # ring-line per registration error vs substrate
    ph_f = R.phase_at_cells(pl.phase, regs)
    pw_line = np.array([p["phase_wrapped"] for p in ph_f])
    sub_line = np.array([p["phase_wrapped"] for p in R.phase_at_cells(pl_s.phase, regs)])
    err = R.wrap_pi(pw_line - sub_line)
    for i, r in enumerate(regs):
        th = np.rad2deg(r["theta_mid"]) % 360
        if 280 <= th <= 360 or abs(err[i]) > 0.04:
            print(f" reg{i:3d} th={th:7.2f} cell=({r['col']:3d},{r['row']:3d}) "
                  f"sub={sub_line[i]:+.3f} form={pw_line[i]:+.3f} err={err[i]:+.3f}")

for f in ["c", "f"]:
    src, code, mask = R.load_profile(EXTRACT / f"ring-form-{f}-profilometer")
    cal = R.calibrate_ruler(src, code, mask)
    h = R.codes_to_nm(code, cal)
    print("=" * 70, "FORM", f, "PROFILE beta design")
    hrows = R.profile_ring_heights(code, mask, cal, regs)
    vals = [(i, x["col"], x["row"], x["height_nm"], x["masked"]) for i, x in enumerate(hrows)]
    # print height sequence around the ring in compact form (every reg) for sector + keyway
    seq = []
    for i, c, r, hv, msk in vals:
        th = np.rad2deg(regs[i]["theta_mid"]) % 360
        seq.append((i, th, c, r, hv, msk))
    # summarize height as function of theta: fit slope over evidenced line
    ev = [s for s in seq if s[4] is not None]
    ths = np.deg2rad([s[1] for s in ev])
    hs = np.array([s[4] for s in ev])
    # unwrap theta for regression
    th_un = np.unwrap(ths)
    A = np.column_stack([np.ones_like(th_un), th_un])
    coef, *_ = np.linalg.lstsq(A, hs, rcond=None)
    print("linear h vs unwrapped theta: h = %.2f + %.4f*theta_rad (period slope nm/rad; 240nm/2pi=38.2)"
          % (coef[0], coef[1]))
    print("height min/max evidenced line:", np.nanmin(hs), np.nanmax(hs))
    # edges max and list any >50nm
    ed = R.edge_height_diffs(hrows, edges)
    big = [e for e in ed if e["evidence"] == "evidenced" and abs(e["abs_dh_nm"]) > 50]
    print("edges >50nm:", [(e["edge_index"], (e["from_col"], e["from_row"]), (e["to_col"], e["to_row"]),
                            round(e["dh_nm"], 1)) for e in big])
    # keyway incident edges
    for ei in (0, 199):
        e = ed[ei]
        print(" edge", ei, (e["from_col"], e["from_row"]), "->", (e["to_col"], e["to_row"]),
              "dh", e["dh_nm"], "ev", e["evidence"])
    # missing arc angular extent
    miss = [e for e in ed if e["evidence"] == "missing_mask"]
    if miss:
        idxs = [e["edge_index"] for e in miss]
        print("missing edge indices min/max/count:", min(idxs), max(idxs), len(idxs))
