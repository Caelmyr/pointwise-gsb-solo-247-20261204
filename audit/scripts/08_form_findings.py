#!/usr/bin/env python3
"""Save per-form Adjacent phase slopes receipt findings for b..f with verdicts
drawn from the independent ring audit (return-audit.json)."""
import json
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:20650"
PKT = Path("/workspace/audit/out/order-packet")
ROI = [34, 10, 111, 87]

NOTES = {
"b": ("ring-form-b收件核验：光学对底物环域3624格最大圆差0.0021rad(≤.04)、绕数+1，各原格相位仍对；"
      "但独立触针本趟尺0.5nm/code、201边全证，除登记E199键槽−238外另有两条未授权实台阶："
      "E71(56,69)→(55,69)+241.5nm@θ128°、E117(49,34)→(49,33)−238nm@θ211°，"
      "均在东键槽外且>100nm，触针不能连续通过。按本单α判退（实测越限/错缝）；光学对不改机械越限。"),
"c": ("ring-form-c收件核验：光学仅在285–360让步扇内偏离底物（环域最大圆差3.14rad、绕数0，扇外≤.0018），"
      "即β机械连续方案（扇内平滑回落反坡），不符合本单α全环有号承诺；触针201边全证、无>100nm边"
      "（max8.5nm，E199仅−5.5），工作线机械连续。按当前α原单不接收；若改保机械用途可另开β换件单重算，"
      "当前回件不倒改原承诺。"),
"d": ("ring-form-d收件核验：光学同β方案（285–360扇内最大圆差3.14rad、绕数0，扇外≤.0019），不符α全环承诺；"
      "触针201边全证，键槽E199仅−6（无登记缝），另有两条未授权台阶："
      "E61(63,73)→(62,73)+241nm@θ112°、E80(50,64)→(50,63)−239nm@θ146°，>100nm错缝。判退。"),
"e": ("ring-form-e收件核验：光学对底物环域最大圆差0.0024rad、绕数+1，符合α；触针尺0.5nm/code，"
      "已证145边中仅登记E199键槽−238（同位同向），其余已证边≤限；但本趟height-mask在E67–E122连续"
      "56边（θ约127–230°，西南—西—西北弧）缺证，不能跨罩替代邻边。按规有必要原格被挡→待补触针原件后"
      "再完整证实，暂不接。"),
"f": ("ring-form-f收件核验：光学同β让步方案（285–360扇内最大圆差3.14rad、绕数0，扇外≤.0019），不符α；"
      "触针已证170边无>100nm（max9nm），但height-mask缺E56–E86连续31边（θ约100–154°南弧）。"
      "光学承诺不符且必要边缺证→待补/不接；如改β单可凭补件重新计算。"),
}
LABEL_TAIL = {
 "b": "（判退：键槽外未授权240nm台阶）",
 "c": "（β机械连续/让步扇：不符α本单）",
 "d": "（判退：两处错缝台阶）",
 "e": "（待补：西弧56边原罩缺证）",
 "f": "（待补/不符α：南弧31边缺证）",
}


def post(path, body):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def main():
    ids = json.loads((PKT / "workbench-ids.json").read_text(encoding="utf-8"))
    audit = json.loads(Path("/workspace/audit/out/return-audit.json").read_text(encoding="utf-8"))
    saved = {}
    for f in "bcdef":
        cid = ids["form_optic_capture_ids"][f]
        doc = post("/api/results", {"operation": "phase-gradient", "capture_id": cid,
                                    "options": {"turn_id": "normal-sense", "roi": ROI,
                                                "edge_limit": 1.8, "projection_angle": 0.0,
                                                "point": [99, 48]}})
        rid = doc["id"]
        label = f"收件核验·ring-form-{f}·Adjacent-phase-slopes{LABEL_TAIL[f]}"
        assert len(label) <= 95, (f, len(label))
        note = NOTES[f]
        assert len(note) <= 400, (f, len(note))
        out = post(f"/api/results/{rid}/save", {"label": label, "notes": note})
        h = doc["result"]["summary"]["horizontal"]
        v = doc["result"]["summary"]["vertical"]
        saved[f] = {"result_id": rid, "label": label, "saved_at": out.get("saved_at"),
                    "disagree_h": h["disagreeing_two_edges"], "disagree_v": v["disagreeing_two_edges"],
                    "note_len": len(note)}
        print(f"form {f}: {rid} saved | h-disagree={h['disagreeing_two_edges']} "
              f"v-disagree={v['disagreeing_two_edges']} | note {len(note)} chars")
    (PKT / "form-bf-findings.json").write_text(json.dumps(saved, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
    cat = json.loads(urllib.request.urlopen(BASE + "/api/library", timeout=60).read())
    print("\nTotal saved findings:", len(cat["saved"]))
    for s in cat["saved"]:
        print(" -", s["id"], s["operation"], "|", s["label"])


if __name__ == "__main__":
    main()
