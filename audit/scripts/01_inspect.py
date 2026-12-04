#!/usr/bin/env python3
"""Inspect extracted annular input packets: manifests, PNG geometry, masks."""
import json
import glob
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
from PIL import Image
import numpy as np

ROOT = "/workspace/audit/extract"

for d in sorted(glob.glob(ROOT + "/*")):
    name = d.split("/")[-1]
    if name.endswith("optic"):
        cj = json.load(open(d + "/capture.json", encoding="utf-8"))
        print(name, "| title=", cj.get("title"), "| specimen=", cj.get("specimen_id"),
              "| rev=", cj.get("revision"), "| kind=", cj.get("kind"))
        print("   grid=", cj["grid"])
        im = Image.open(sorted(glob.glob(d + "/frames/specimen-1.png"))[0])
        mk = Image.open(sorted(glob.glob(d + "/masks/specimen-1.png"))[0])
        a = np.array(im)
        m = np.array(mk)
        print("   spec png", im.size, im.mode, a.dtype, "min/max", int(a.min()), int(a.max()),
              "| mask", mk.size, mk.mode, "uniq", np.unique(m)[:6].tolist(),
              "masksum", int((m > 0).sum()))
        # phase steps
        print("   specimen phases", [f["phase_rad"] for f in cj["frames"] if f["role"] == "specimen"])
    else:
        sj = json.load(open(d + "/source.json", encoding="utf-8"))
        h = Image.open(d + "/height.png")
        hm = Image.open(d + "/height-mask.png")
        ha = np.array(h)
        ma = np.array(hm)
        print(name, "| workpiece=", sj["workpiece"], "clock=", sj["clock_actual_s"],
              "rot=", sj.get("registered_rotation_deg"), "pitch=", sj.get("pitch_mm"),
              "datum=", sj.get("datum_id"))
        print("   height", h.size, h.mode, ha.dtype, "min/max", int(ha.min()), int(ha.max()),
              "| mask", hm.size, hm.mode, "uniq", np.unique(ma)[:6].tolist(),
              "masksum", int((ma > 0).sum()))
        print("   refs", sj["reference_sites_nm"])
