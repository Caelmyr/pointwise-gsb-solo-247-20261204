#!/usr/bin/env python3
"""Verify independent profilometer original bytes against each source.json
member_sha256, and verify the optic ZIP manifest digests via TalbotScatter
parse_capture (which raises on mismatch)."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, "/workspace/audit/scripts")
import ringlib as R  # noqa: E402

INPUTS = Path("/workspace/data/annular-phase-inputs")
EXTRACT = Path("/workspace/audit/extract")

ok = True
for f in list("abcdef"):
    zpath = INPUTS / f"ring-form-{f}-profilometer.zip"
    sj = json.loads((EXTRACT / f"ring-form-{f}-profilometer" / "source.json").read_text())
    with zipfile.ZipFile(zpath) as z:
        for member, want in sj["member_sha256"].items():
            got = hashlib.sha256(z.read(member)).hexdigest()
            match = got == want
            ok &= match
            print(f"profile {f} {member}: {'OK' if match else 'MISMATCH'} {got[:16]}")
    # optic package digest verification through the workbench parser
    cap = R.parse_capture((INPUTS / f"ring-form-{f}-optic.zip").read_bytes())
    print(f"optic {f}: parse+SHA verification OK, capture id cap-{cap.input_hash[:28]}")

sub = R.parse_capture((INPUTS / "substrate-optic.zip").read_bytes())
print("substrate capture id cap-" + sub.input_hash[:28])
print("ALL PROFILE HASHES OK:", ok)
sys.exit(0 if ok else 1)
