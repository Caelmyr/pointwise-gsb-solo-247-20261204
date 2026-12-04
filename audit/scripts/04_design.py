#!/usr/bin/env python3
"""Build the reopenable production order design and cross-check form-a against it.

Scheme alpha (optics-first, chosen for this one plate):
  read the substrate's integer-cycle-compatible numbered phase around the
  closed ring (winding +1 cycle), map through the card ruler
      phi = 2*pi*(h - 600)/240
  to a single-valued writable height raster in [500,1150] nm, and place the
  unavoidable one-period (~240 nm) fall-back step on the single adopted,
  directed working-line edge inside the east keyway:
      E199  (99,47) -> (99,48)   (traversal sense theta increasing)
  Every other r=27 working-line edge must stay <= 100 nm (in fact ~<=2 nm).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/workspace/audit/scripts")
import ringlib as R

INPUTS = Path("/workspace/data/annular-phase-inputs")
EXTRACT = Path("/workspace/audit/extract")
OUT = Path("/workspace/audit/out")
ORDER_DIR = OUT / "order"
ORDER_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------ substrate phase
cap, pair, planes = R.load_optical_phase(str(INPUTS / "substrate-optic.zip"))
phase = planes.phase
opt_mask, opt_mask_hash = R.load_specimen_mask(cap)
capture_id = "cap-" + cap.input_hash[:28]

H, W = opt_mask.shape
cc, rr = np.meshgrid(np.arange(W), np.arange(H))
dcol = cc - R.CENTER_COL
drow = rr - R.CENTER_ROW
radius_grid = np.hypot(dcol, drow)
# card convention: angle from +column toward +row (row down)
theta_grid = np.mod(np.arctan2(drow, dcol), R.TWO_PI)

annulus = opt_mask.astype(bool) & (radius_grid >= 17 - 1e-9) & (radius_grid <= 38 + 1e-9)
print("optical mask pixels:", int(opt_mask.sum()), " annulus r17-38 cells:", int(annulus.sum()))
outside_ann = opt_mask.astype(bool) & ~annulus
print("mask cells outside r17-38:", int(outside_ann.sum()),
      " radii of those:", np.unique(np.round(radius_grid[outside_ann], 2))[:20])

pw_grid = phase.values
valid_grid = phase.valid

# Numbered phase read: true target is a +1 topological ramp phi_num ~ theta.
# Recover the small measured residual against that integer-cycle-compatible
# reading (principal measurement vs theta).
delta_grid = R.wrap_pi(pw_grid - theta_grid)
phi_num_grid = theta_grid + delta_grid          # continuous in [0, 2pi)+small
h_design_grid = R.phase_to_height_nm(phi_num_grid)

# quality of the ramp model on evidenced annulus cells
good = annulus & valid_grid & np.isfinite(pw_grid)
resid = delta_grid[good]
print("annulus ramp residual delta(measured wrapped - theta): n=%d max|d|=%.5f rms=%.5f rad"
      % (good.sum(), np.max(np.abs(resid)), np.sqrt(np.mean(resid ** 2))))
print("design height grid over annulus: %.2f .. %.2f nm" %
      (np.nanmin(h_design_grid[good]), np.nanmax(h_design_grid[good])))
print("design heights within [500,1150]:",
      bool(np.all((h_design_grid[good] >= 500) & (h_design_grid[good] <= 1150))))

# ------------------------------------------------------------ working-line table
regs, _, _, _ = R.register_ring_cells()
edges = R.cyclic_edges(regs)
ph = R.phase_at_cells(phase, regs)
sub_pw = np.array([p["phase_wrapped"] for p in ph], dtype=float)
psi, cyc, erows, total = R.unwrap_ring(sub_pw, edges, regs)

# Adopted single-value height per REGISTRATION row. The cut cell P=(99,48)
# appears twice (reg0 head branch n=0 ~600; reg200 tail branch n=1 ~840).
# The physical cell gets the LOW/head value (its principal read at theta=0);
# the high branch lives on the tail neighbour (99,47), so E199 is the seam.
adopt_line = []
for i, r in enumerate(regs):
    theta_cell = float(np.mod(np.arctan2(r["row"] - R.CENTER_ROW, r["col"] - R.CENTER_COL), R.TWO_PI))
    h_meas_anchor = float(R.phase_to_height_nm(R.wrap_pi(sub_pw[i])))  # h from principal phase, cycle 0
    h_numbered_chain = float(R.phase_to_height_nm(psi[i]))
    adopt_line.append({
        "reg": i, "col": r["col"], "row": r["row"],
        "theta_cell_deg": float(np.rad2deg(theta_cell)),
        "theta_reg_mid_deg": float(np.rad2deg(r["theta_mid"]) % 360),
        "n_samples": r["n_samples"],
        "phase_wrapped_rad": float(sub_pw[i]),
        "cycle_index_chain": int(cyc[i]),
        "phase_numbered_chain_rad": float(psi[i]),
        "height_from_principal_nm": round(h_meas_anchor, 3),
        "height_numbered_chain_nm": round(h_numbered_chain, 3),
        "in_keyway": R.in_keyway(r["col"], r["row"]),
        "in_concession_sector": R.in_concession(np.rad2deg(r["theta_mid"])),
    })

# Single-valued adopted height per DISTINCT working-line cell:
#  - cut cell (99,48): adopt head/low value = height_from_principal (~600)
#  - every other cell: adopt the numbered-chain height at its registration
#    (for the duplicated coordinate only reg0 is the physical row).
cut_coord = (regs[0]["col"], regs[0]["row"])
adopt_height_by_cell = {}
for i, r in enumerate(regs):
    key = (r["col"], r["row"])
    h = adopt_line[i]["height_numbered_chain_nm"]
    if key == cut_coord:
        h = adopt_line[i]["height_from_principal_nm"]  # single low value at the seam cell
    adopt_height_by_cell[key] = h

line_edge_rows = []
for e in edges:
    ha = adopt_height_by_cell[(e["from_col"], e["from_row"])]
    hb = adopt_height_by_cell[(e["to_col"], e["to_row"])]
    dh = hb - ha
    authorized = (e["edge_index"] == 199)  # the registered keyway seam
    line_edge_rows.append({
        "edge_index": e["edge_index"],
        "from_col": e["from_col"], "from_row": e["from_row"],
        "to_col": e["to_col"], "to_row": e["to_row"],
        "closure_algorithm_edge": e["closure"],
        "theta_from_deg": round(float(np.rad2deg(e["theta_from"]) % 360), 3),
        "theta_to_deg": round(float(np.rad2deg(e["theta_to"]) % 360), 3),
        "h_from_nm": round(ha, 2), "h_to_nm": round(hb, 2),
        "directed_dh_nm": round(dh, 2), "abs_dh_nm": round(abs(dh), 2),
        "inside_east_keyway": R.in_keyway(e["from_col"], e["from_row"]) and R.in_keyway(e["to_col"], e["to_row"]),
        "in_concession_285_360": R.in_concession(np.rad2deg(e["theta_from"])),
        "registered_adopted_seam": authorized,
        "meets_100nm_rule_except_registered": bool(authorized or abs(dh) <= R.EDGE_LIMIT_NM),
    })

real_edges = [e for e in line_edge_rows if not e["closure_algorithm_edge"]]
non_seam = [e for e in real_edges if not e["registered_adopted_seam"]]
seam = next(e for e in line_edge_rows if e["registered_adopted_seam"])
print("\nAdopted scheme alpha working line:")
print("  registered seam E199:", seam)
print("  non-seam real edges:", len(non_seam),
      " max|dh| = %.2f nm" % max(e["abs_dh_nm"] for e in non_seam),
      " over100:", [e["edge_index"] for e in non_seam if e["abs_dh_nm"] > 100])
print("  adopted cell heights: %.2f .. %.2f nm" %
      (min(adopt_height_by_cell.values()), max(adopt_height_by_cell.values())))

# write working-line CSV
with (ORDER_DIR / "adopted-height-working-line.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(line_edge_rows[0].keys()))
    w.writeheader()
    w.writerows(line_edge_rows)

# write annulus design CSV (all evidenced original annulus cells)
ann_cells = np.argwhere(annulus & valid_grid)
with (ORDER_DIR / "adopted-height-annulus.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["col", "row", "radius_cells", "theta_deg", "phase_wrapped_rad",
                "numbered_phase_rad", "adopted_height_nm", "in_keyway", "in_concession_sector"])
    for r, c in ann_cells:
        w.writerow([int(c), int(r), round(float(radius_grid[r, c]), 3),
                    round(float(np.rad2deg(theta_grid[r, c])), 3),
                    round(float(pw_grid[r, c]), 6),
                    round(float(phi_num_grid[r, c]), 6),
                    round(float(h_design_grid[r, c]), 3),
                    int(R.in_keyway(c, r)),
                    int(R.in_concession(np.rad2deg(theta_grid[r, c])))])
print("wrote annulus CSV rows:", len(ann_cells))

# ------------------------------------------------------------ form-a conformance
fa_src, fa_code, fa_mask = R.load_profile(EXTRACT / "ring-form-a-profilometer")
fa_cal = R.calibrate_ruler(fa_src, fa_code, fa_mask)
fa_h = R.codes_to_nm(fa_code, fa_cal)
# compare on profile-mask ring annulus cells (exclude gauge sites by requiring r<=38 and r>=17)
prof_ring = (fa_mask > 0) & (radius_grid >= 17 - 1e-9) & (radius_grid <= 38 + 1e-9)
cmp_cells = prof_ring & annulus
dh_design_vs_fa = fa_h[cmp_cells] - h_design_grid[cmp_cells]
print("\nForm-a profile vs adopted design on %d common annulus cells: "
      "mean %.3f rms %.3f max|d| %.2f nm" %
      (cmp_cells.sum(), float(np.mean(dh_design_vs_fa)),
       float(np.sqrt(np.mean(dh_design_vs_fa ** 2))), float(np.max(np.abs(dh_design_vs_fa)))))
# working-line direct comparison using profile edge audit
fa_hrows = R.profile_ring_heights(fa_code, fa_mask, fa_cal, regs)
fa_ediffs = R.edge_height_diffs(fa_hrows, edges)
fa_line = []
for e in fa_ediffs:
    fa_line.append({k: e[k] for k in ("edge_index", "from_col", "from_row", "to_col", "to_row",
                                      "closure", "dh_nm", "abs_dh_nm", "evidence")})
with (ORDER_DIR / "ring-form-a-edge-audit.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(fa_line[0].keys()))
    w.writeheader(); w.writerows(fa_line)

# ------------------------------------------------------------ all-form annulus optical errors
form_opt = {}
for f in list("abcdef"):
    capf, _, planesf = R.load_optical_phase(str(INPUTS / f"ring-form-{f}-optic.zip"))
    pwf = planesf.phase.values
    vf = planesf.phase.valid
    cerr = R.wrap_pi(pwf - pw_grid)
    m = annulus & vf & valid_grid & np.isfinite(cerr)
    sec = annulus & (theta_grid >= np.deg2rad(285)) & (theta_grid <= np.deg2rad(360))
    out_m = m & ~sec
    in_m = m & sec
    form_opt[f] = {
        "annulus_n": int(m.sum()),
        "annulus_max_circ_err_all_rad": float(np.max(np.abs(cerr[m]))),
        "annulus_max_circ_err_outside_concession_rad": float(np.max(np.abs(cerr[out_m]))),
        "annulus_max_circ_err_inside_concession_rad": float(np.max(np.abs(cerr[in_m]))),
        "annulus_rms_circ_err_rad": float(np.sqrt(np.mean(cerr[m] ** 2))),
    }
    print("OPT", f, form_opt[f])

order = {
    "order_id_hint": "annular-plate-order-gsb_solo_247_6",
    "created_from": {"substrate_zip": str(INPUTS / "substrate-optic.zip"),
                     "capture_id": capture_id, "input_hash": cap.input_hash,
                     "specimen_id": cap.specimen_id, "revision": cap.revision,
                     "grid": cap.grid.public(), "turn_id": "normal-sense",
                     "recorded_phase_steps_rad": [fr.spec.phase_rad for fr in cap.exposures.values()
                                                  if fr.spec.role == "specimen"],
                     "empty_phase_steps_rad": [fr.spec.phase_rad for fr in cap.exposures.values()
                                                if fr.spec.role == "empty"],
                     "covered_frames": list(cap.dark),
                     "specimen_mask_sha256": opt_mask_hash},
    "card_constants": {"center_col_row": [R.CENTER_COL, R.CENTER_ROW],
                        "ring_inner_outer_cells": [17, 38], "stylus_radius_cells": R.RADIUS_CELLS,
                        "n_angles": R.N_ANGLES, "phase_period_nm": R.PHASE_PERIOD_NM,
                        "height_anchor_nm": R.HEIGHT_ANCHOR_NM,
                        "manufacturable_window_nm": [R.HEIGHT_MIN_NM, R.HEIGHT_MAX_NM],
                        "edge_limit_nm": R.EDGE_LIMIT_NM, "phase_tol_rad": R.PHASE_TOL_RAD,
                        "keyway_inclusive_cells": R.KEYWAY,
                        "concession_sector_deg": list(R.CONCESSION_SECTOR_DEG)},
    "winding_finding": {"chain_end_numbered_rad": float(psi[-1]),
                        "chain_winding_cycles": float(psi[-1] / R.TWO_PI),
                        "loop_integral_evidence": "cumulative principal edge increments along the "
                                                  "512-angle nearest-cell registration; net +1 cycle",
                        "substrate_phase_sigma_median_rad": float(np.nanmedian(phase.sigma))},
    "chosen_scheme": {
        "name": "alpha-optics-full-numbered-with-registered-keyway-seam",
        "primary_use": "Optical channel: full-ring integer-cycle-compatible numbered wavefront",
        "height_rule": "h_adopt(cell)=600 + 240*(phi_numbered)/2pi, single-valued per original cell; "
                       "cut/low branch at cut cell (99,48)",
        "height_range_nm": [round(min(adopt_height_by_cell.values()), 2),
                            round(max(adopt_height_by_cell.values()), 2)],
        "manufacturable": True,
        "registered_seam_edge": seam,
        "all_other_working_line_edges_max_abs_dh_nm": max(e["abs_dh_nm"] for e in non_seam),
        "concession_taken": False,
        "concession_note": "Scheme alpha meets 0.04 rad on every evidenced ring/annulus cell including "
                           "285-360; the 285-360 optical relaxation is not invoked. The stylus channel "
                           "concedes at the single registered E199 keyway seam (~one period step).",
    },
    "receipt_crosscheck_form_a": {
        "pairing": {"optic_revision": "ring-form-a", "profile_workpiece": fa_src["workpiece"],
                    "datum": fa_src["datum_id"], "pitch_mm": fa_src["pitch_mm"],
                    "rotation_deg": fa_src["registered_rotation_deg"],
                    "profile_clock_s": fa_src["clock_actual_s"]},
        "ruler_calibration": fa_cal,
        "design_vs_forma_annulus_residual_nm": {
            "mean": float(np.mean(dh_design_vs_fa)), "rms": float(np.sqrt(np.mean(dh_design_vs_fa ** 2))),
            "max_abs": float(np.max(np.abs(dh_design_vs_fa))), "n_cells": int(cmp_cells.sum())},
        "edge_audit_form_a_profile": fa_ediffs,
    },
    "all_forms_optical_annulus": form_opt,
    "artifacts": {"working_line_csv": str(ORDER_DIR / "adopted-height-working-line.csv"),
                  "annulus_csv": str(ORDER_DIR / "adopted-height-annulus.csv")},
}
(ORDER_DIR / "production-order.json").write_text(json.dumps(order, ensure_ascii=False, indent=1,
                                                           default=float), encoding="utf-8")
print("\nwrote", ORDER_DIR / "production-order.json")
