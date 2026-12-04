#!/usr/bin/env python3
"""Explore substrate ring: registration, native phase, winding, implied heights."""
import json
import sys

import numpy as np

sys.path.insert(0, "/workspace/audit/scripts")
import ringlib as R

SUB_ZIP = "/workspace/data/annular-phase-inputs/substrate-optic.zip"
OUT = "/workspace/audit/out"

capture, pair, planes = R.load_optical_phase(SUB_ZIP)
phase = planes.phase
mask, mask_hash = R.load_specimen_mask(capture)
print("capture:", capture.specimen_id, capture.revision, capture.grid.width, capture.grid.height)
print("specimen mask hash:", mask_hash, "mask pixels:", int(mask.sum()))
print("phase channel valid pixels (whole grid):", int(phase.valid.sum()), "of", phase.values.size)
print("phase sigma median:", float(np.nanmedian(phase.sigma)))

regs, theta, col, row = R.register_ring_cells()
edges = R.cyclic_edges(regs)
print("\nregistered cells:", len(regs), " edges:", len(edges))
disp = {}
for e in edges:
    disp[(e["dcol"], e["drow"])] = disp.get((e["dcol"], e["drow"]), 0) + 1
print("edge displacements:", disp)
print("closure edge:", {k: edges[-1][k] for k in ("from_col","from_row","to_col","to_row","dcol","drow","closure")})

# keyway membership of registered cells / edges
kw_cells = [r for r in regs if R.in_keyway(r["col"], r["row"])]
print("\nregistered cells inside keyway rect:", [(r["col"], r["row"], round(np.rad2deg(r["theta_mid"]),2), r["n_samples"]) for r in kw_cells])
kw_edges = [e for e in edges if R.in_keyway(e["from_col"], e["from_row"]) or R.in_keyway(e["to_col"], e["to_row"])]
print("edges touching keyway:", [(e["edge_index"], (e["from_col"],e["from_row"]), (e["to_col"],e["to_row"]), e["closure"]) for e in kw_edges])

# mask / phase at ring cells
ph = R.phase_at_cells(phase, regs)
missing_phase = [p for p in ph if p["phase_wrapped"] is None or not p["valid"]]
masked_cells = [r for r in regs if mask[r["row"], r["col"]] == 0]
print("\nring cells lacking valid native phase:", [(p["col"],p["row"],p["fit_flag"]) for p in missing_phase])
print("ring cells outside specimen original mask:", [(r["col"],r["row"]) for r in masked_cells])

pw = np.array([p["phase_wrapped"] if p["phase_wrapped"] is not None else np.nan for p in ph])
psi, cyc, erows, total = R.unwrap_ring(pw, edges, regs)
print("\nclosure-loop summed numbered increment (rad):", total, " = cycles:", total/(2*np.pi))
print("psi[0]=%.4f psi[-1]=%.4f cycle indices at ends: %d .. %d" % (psi[0], psi[-1], cyc[0], cyc[-1]))

# Per-edge detail around the circle: print every edge with angle and increments
print("\nidx theta_mid(deg) cell->cell        dW(rad)  k   dNum(rad)  hTrue(nm)")
h_true = R.phase_to_height_nm(psi)
for i, (r, e, p) in enumerate(zip(regs, erows, ph)):
    th = np.rad2deg(r["theta_mid"]) % 360
    dw = e["dphi_wrapped"]; dn = e["dphi_numbered"]; k = e["cycle_k"]
    hs = f"{h_true[i]:7.1f}" if np.isfinite(h_true[i]) else "    nan"
    print(f"{i:3d} {th:7.2f}  ({r['col']:3d},{r['row']:3d}) -> "
          f"({e['to_col']:3d},{e['to_row']:3d}) {'C' if e['closure'] else ' '} "
          f"{dw if dw is None else round(dw,4):>8} {k if k is not None else '-':>2} "
          f"{dn if dn is None else round(dn,4):>8}  h={hs} flag={p['fit_flag']}")

# Edge increment stats
dws = np.array([e["dphi_wrapped"] for e in erows if e["dphi_wrapped"] is not None])
dns = np.array([e["dphi_numbered"] for e in erows if e["dphi_numbered"] is not None])
print("\nwrapped edge diff: min %.4f max %.4f absmax %.4f" % (dws.min(), dws.max(), np.abs(dws).max()))
print("numbered edge increment: min %.4f max %.4f absmax %.4f" % (dns.min(), dns.max(), np.abs(dns).max()))
print("implied true height range along registration: %.1f .. %.1f nm (span %.1f)" %
      (np.nanmin(h_true), np.nanmax(h_true), np.nanmax(h_true)-np.nanmin(h_true)))

# circular closure residual: sum of wrapped diffs directly
sw = np.sum([ (pw[e['to_reg']]-pw[e['from_reg']] + np.pi) % (2*np.pi) - np.pi for e in edges
             if np.isfinite(pw[e['from_reg']]) and np.isfinite(pw[e['to_reg']])])
print("raw sum of wrapped directed edge diffs:", sw, " cycles:", sw/(2*np.pi))

# Save exploration JSON
dump = {
    "n_registered": len(regs), "n_edges": len(edges),
    "edge_displacements": {f"{k[0]},{k[1]}": v for k, v in disp.items()},
    "loop_total_rad": total, "loop_cycles": total/(2*np.pi),
    "raw_wrapped_sum_rad": float(sw),
    "h_true_range_nm": [float(np.nanmin(h_true)), float(np.nanmax(h_true))],
    "cells": [{"reg": i, "col": r["col"], "row": r["row"],
               "theta_deg": float(np.rad2deg(r["theta_mid"]) % 360),
               "n_samples": r["n_samples"], "in_keyway": R.in_keyway(r["col"], r["row"]),
               "phase_wrapped": (None if not np.isfinite(pw[i]) else float(pw[i])),
               "phase_numbered": (None if not np.isfinite(psi[i]) else float(psi[i])),
               "height_true_nm": (None if not np.isfinite(h_true[i]) else float(h_true[i])),
               "fit_flag": ph[i]["fit_flag"], "mask_present": int(mask[r["row"], r["col"]])}
              for i, r in enumerate(regs)],
    "edges": erows,
}
with open(OUT + "/substrate-ring-explore.json", "w", encoding="utf-8") as f:
    json.dump(dump, f, ensure_ascii=False, indent=1)
print("\nwrote", OUT + "/substrate-ring-explore.json")
