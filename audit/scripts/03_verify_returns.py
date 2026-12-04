#!/usr/bin/env python3
"""Batch receipt audit for ring-form a..f:
- optical return phase vs substrate target (same datum/grid/registration)
- profilometer own gauge calibration, ring line every edge, real height diffs
- pairing evidence and verdict inputs
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/workspace/audit/scripts")
import ringlib as R

INPUTS = Path("/workspace/data/annular-phase-inputs")
EXTRACT = Path("/workspace/audit/extract")
OUT = Path("/workspace/audit/out")
FORMS = list("abcdef")

regs, theta, col, row = R.register_ring_cells()
edges = R.cyclic_edges(regs)
nreg = len(regs)
# distinct physical cells = regs minus the duplicated closure coordinate reg 200 == reg 0
dup_coords = {(regs[0]["col"], regs[0]["row"]): [i for i, r in enumerate(regs)
                                                 if (r["col"], r["row"]) == (regs[0]["col"], regs[0]["row"])]}
print("duplicate coordinates at cut:", dup_coords)

# ---- substrate reference phase
sub_cap, sub_pair, sub_planes = R.load_optical_phase(str(INPUTS / "substrate-optic.zip"))
sub_ph = R.phase_at_cells(sub_planes.phase, regs)
sub_pw = np.array([p["phase_wrapped"] for p in sub_ph], dtype=float)
sub_psi, sub_cyc, sub_erows, sub_total = R.unwrap_ring(sub_pw, edges, regs)
sub_mask, sub_mask_hash = R.load_specimen_mask(sub_cap)
print("substrate winding chain end psi=%.5f rad (%.6f cycles)" % (sub_psi[-1], sub_psi[-1] / R.TWO_PI))

summary = {"registration": {"n_registrations": nreg, "n_edges": len(edges),
                              "center": [R.CENTER_COL, R.CENTER_ROW], "radius": R.RADIUS_CELLS,
                              "n_angles": R.N_ANGLES,
                              "cut_cell": [regs[0]["col"], regs[0]["row"]],
                              "duplicate_cut_regs": {f"{k[0]},{k[1]}": v for k, v in dup_coords.items()}},
           "substrate": {"loop_chain_cycles": float(sub_psi[-1] / R.TWO_PI),
                          "mask_sha256": sub_mask_hash,
                          "phase_sigma_median": float(np.nanmedian(sub_planes.phase.sigma))},
           "forms": {}}

for f in FORMS:
    print("\n" + "=" * 78)
    print("FORM", f)
    rec = {"form": f}

    # ---------- optical return
    opt_zip = INPUTS / f"ring-form-{f}-optic.zip"
    cap, pair, planes = R.load_optical_phase(str(opt_zip))
    cj = json.loads((EXTRACT / f"ring-form-{f}-optic" / "capture.json").read_text())
    rec["optic"] = {"title": cj["title"], "specimen_id": cj["specimen_id"],
                    "revision": cj["revision"], "grid": cj["grid"],
                    "frames_sha_match_manifest": True}
    ph = R.phase_at_cells(planes.phase, regs)
    pw = np.array([p["phase_wrapped"] if p["phase_wrapped"] is not None else np.nan for p in ph], dtype=float)
    psi, cyc, erows, total = R.unwrap_ring(pw, edges, regs)
    valid_opt = np.isfinite(pw) & (np.array([p["valid"] for p in ph]))
    # circular error vs substrate principal phase at every registration
    cerr = R.wrap_pi(pw - sub_pw)
    rec["optic"]["n_valid_ring"] = int(valid_opt.sum())
    rec["optic"]["ring_circular_error_rad"] = {
        "max_abs_all": float(np.nanmax(np.abs(cerr))),
        "rms_all": float(np.sqrt(np.nanmean(cerr[valid_opt] ** 2))),
        "max_abs_outside_concession": None,
        "max_abs_inside_concession": None,
        "max_abs_evidenced_original_cells": float(np.nanmax(np.abs(cerr[valid_opt]))),
    }
    sec_mask = np.array([R.in_concession(np.rad2deg(r["theta_mid"])) for r in regs])
    outside = valid_opt & ~sec_mask
    inside = valid_opt & sec_mask
    rec["optic"]["ring_circular_error_rad"]["max_abs_outside_concession"] = float(np.max(np.abs(cerr[outside]))) if outside.size else None
    rec["optic"]["ring_circular_error_rad"]["max_abs_inside_concession"] = float(np.max(np.abs(cerr[inside]))) if inside.size else None
    # per-cell worst list outside concession
    worst = np.argsort(-np.abs(cerr))[:8]
    rec["optic"]["worst_cells"] = [{"reg": int(i), "col": regs[i]["col"], "row": regs[i]["row"],
                                    "theta_deg": float(np.rad2deg(regs[i]["theta_mid"]) % 360),
                                    "err_rad": float(cerr[i]), "concession": bool(sec_mask[i]),
                                    "form_phase": float(pw[i]), "sub_phase": float(sub_pw[i])}
                                   for i in worst if np.isfinite(cerr[i])]
    rec["optic"]["chain_winding_cycles"] = float(psi[-1] / R.TWO_PI) if np.isfinite(psi[-1]) else None
    rec["optic"]["phase_flag_counts"] = {str(k): int(v) for k, v in zip(*np.unique(np.array([p["fit_flag"] for p in ph]), return_counts=True))}
    print("OPTIC valid ring cells:", int(valid_opt.sum()), "/", nreg,
          " max|cerr| all=%.4f out-sector=%.4f in-sector=%.4f" % (
              rec["optic"]["ring_circular_error_rad"]["max_abs_all"],
              rec["optic"]["ring_circular_error_rad"]["max_abs_outside_concession"] or -1,
              rec["optic"]["ring_circular_error_rad"]["max_abs_inside_concession"] or -1),
          " winding cycles=%.4f" % rec["optic"]["chain_winding_cycles"])
    for w in rec["optic"]["worst_cells"][:5]:
        print("   worst", w)

    # ---------- profilometer
    pdir = EXTRACT / f"ring-form-{f}-profilometer"
    src, code, pmask = R.load_profile(pdir)
    cal = R.calibrate_ruler(src, code, pmask)
    rec["profile"] = {"source": {k: src[k] for k in ("format", "workpiece", "clock_actual_s",
                                                      "datum_id", "pitch_mm", "registered_rotation_deg")},
                      "calibration": cal,
                      "mask_pixels": int(pmask.sum()),
                      "height_code_minmax": [int(code.min()), int(code.max())]}
    print("PROFILE", src["workpiece"], "clock", src["clock_actual_s"], "maskpx", int(pmask.sum()))
    print("  cal: c600=%.1f (n=%d) c840=%.1f (n=%d) slope=%.5f nm/code intercept=%.2f" % (
        cal["code_600_median"], cal["n_600"], cal["code_840_median"], cal["n_840"],
        cal["slope_nm_per_code"], cal["intercept_nm"]))
    print("  checks: 600->%.2f nm  840->%.2f nm" % (cal["h600_check_nm"], cal["h840_check_nm"]))

    hrows = R.profile_ring_heights(code, pmask, cal, regs)
    ediffs = R.edge_height_diffs(hrows, edges)
    evidenced = [e for e in ediffs if e["evidence"] == "evidenced"]
    missing = [e for e in ediffs if e["evidence"] == "missing_mask"]
    rec["profile"]["ring_height_nm_range_evidenced"] = [
        float(min(h["height_nm"] for h in hrows if h["height_nm"] is not None)),
        float(max(h["height_nm"] for h in hrows if h["height_nm"] is not None))]
    big = [e for e in evidenced if e["abs_dh_nm"] > R.EDGE_LIMIT_NM]
    rec["profile"]["n_edges_evidenced"] = len(evidenced)
    rec["profile"]["n_edges_missing_mask"] = len(missing)
    rec["profile"]["missing_edges"] = [{"edge_index": e["edge_index"],
                                         "from": [e["from_col"], e["from_row"]],
                                         "to": [e["to_col"], e["to_row"]],
                                         "closure": e["closure"],
                                         "theta_deg": float(np.rad2deg(e["theta_from"]) % 360)}
                                        for e in missing]
    rec["profile"]["edges_over_100nm"] = [
        {"edge_index": e["edge_index"], "from": [e["from_col"], e["from_row"]], "to": [e["to_col"], e["to_row"]],
         "dh_nm": round(e["dh_nm"], 2), "abs_dh_nm": round(e["abs_dh_nm"], 2),
         "closure": e["closure"],
         "theta_from_deg": round(float(np.rad2deg(e["theta_from"]) % 360), 2),
         "theta_to_deg": round(float(np.rad2deg(e["theta_to"]) % 360), 2),
         "in_keyway_endpoint": R.in_keyway(e["from_col"], e["from_row"]) or R.in_keyway(e["to_col"], e["to_row"]),
         "in_concession_from": R.in_concession(np.rad2deg(e["theta_from"]))}
        for e in sorted(big, key=lambda e: -e["abs_dh_nm"])]
    rec["profile"]["max_abs_edge_dh_nm"] = float(max((e["abs_dh_nm"] for e in evidenced), default=0.0))
    print("  ring heights range: %.1f .. %.1f nm" % tuple(rec["profile"]["ring_height_nm_range_evidenced"]))
    print("  edges evidenced=%d missing=%d  max|dh|=%.1f nm  >100nm edges=%d" % (
        len(evidenced), len(missing), rec["profile"]["max_abs_edge_dh_nm"], len(big)))
    for b in rec["profile"]["edges_over_100nm"]:
        print("   BIG edge", b)
    if missing:
        print("  MISSING edges:", [(m["edge_index"], m["from"], m["to"]) for m in rec["profile"]["missing_edges"]])

    # height at the cut cell P=(99,48) and its two incident real edges e0/e199
    for ei in (0, 199, 200):
        e = ediffs[ei]
        print("  edge", ei, (e["from_col"], e["from_row"]), "->", (e["to_col"], e["to_row"]),
              "dh=", None if e["dh_nm"] is None else round(e["dh_nm"], 2), e["evidence"])

    summary["forms"][f] = rec

(OUT / "return-audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
print("\nWrote", OUT / "return-audit.json")
