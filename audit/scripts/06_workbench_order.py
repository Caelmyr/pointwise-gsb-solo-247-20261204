#!/usr/bin/env python3
"""Drive the real TalbotScatter workbench HTTP API to open the reopenable
production order on 'Adjacent phase slopes' and record the receipt findings.

Uses only stdlib urllib; talks to the local loopback server started separately.
"""
import json
import uuid
import urllib.request
import urllib.error
from pathlib import Path

BASE = "http://127.0.0.1:20650"
INPUTS = Path("/workspace/data/annular-phase-inputs")
PKT = Path("/workspace/audit/out/order-packet")
PKT.mkdir(parents=True, exist_ok=True)

ROI = [34, 10, 111, 87]  # native exclusive rectangle covering r17-38 annulus + keyway
ORDER_LABEL = "环形相位片制片单·底物Adjacent-phase-slopes·方案α"
ORDER_NOTES = (
    "原相移8步[0.07,.83,1.75,2.47,3.26,4.12,4.77,5.76]rad，空束+3覆盖帧+原罩SHA核验。"
    "r27线512角→201登记，闭环净+1周。采用单值实高h=600+240φ号/2π(nm)：工作线600.0–838.6、"
    "环域599.98–838.96，均在500–1150。登记唯一缝边E199(99,47)→(99,48)东键槽，有向−238.6nm"
    "(=240一周)；余199实边|Δh|≤2.03nm。承诺α：全环有号光相圆误差≤.04(实测≤.002)，"
    "触针除E199外≤100nm，不启用285–360光让步。核ring-form-a全证、对设计RMS.28nm→接收；"
    "b/d他边未授权台阶退，e遮弧待补，c/f属β方案不改本单。明细见order-packet。"
)
A_LABEL = "收件核验·ring-form-a光学返照·Adjacent-phase-slopes"
A_NOTES = (
    "同specimen annular-phase-plate、datum annular-datum-2、146x98/pitch0.125、同8相移；"
    "工件号ring-form-a与独立触针source配对。光学对底物环域3624原格最大圆相位误差0.0019rad"
    "(阈.04)，环绕数+1。触针用本趟量块600/840中位码1200/1680重建尺0.5nm/code；r27实际环线"
    "201边全证，仅本单登记E199(99,47→99,48)实降238nm=东键槽授权缝，余边≤2nm；轮廓对采用"
    "设计3624格RMS0.28/max1.11nm。完整证实本单α，判定接收此成件。"
)
REP_LABEL = "收件光学独立返照对比·substrate vs ring-form-a"
REP_NOTES = (
    "TalbotScatter Independent return：底物substrate(目标)为主、ring-form-a为独立返照，"
    "同网格/基准/方向/灵敏度/角色；ROI[34,10,111,87]，phase_limit_rad=.06。"
    "环域圆差最大约.002rad，远低于限；与环形专项审计及触针结论一致。"
)


def req(method, path, body=None, raw=None, ctype=None):
    url = BASE + path
    headers = {}
    data = None
    if raw is not None:
        data = raw
        headers["Content-Type"] = ctype or "application/octet-stream"
    elif body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    r = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(r, timeout=120) as resp:
            payload = resp.read()
            ctype_out = resp.headers.get("Content-Type", "")
            return resp.status, ctype_out, payload
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read()


def upload_zip(path):
    boundary = "----talbot" + uuid.uuid4().hex
    content = Path(path).read_bytes()
    fname = Path(path).name
    parts = []
    parts.append(f"--{boundary}\r\n".encode())
    parts.append(
        f'Content-Disposition: form-data; name="file"; filename="{fname}"\r\n'.encode("utf-8"))
    parts.append(b"Content-Type: application/zip\r\n\r\n")
    parts.append(content)
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    raw = b"".join(parts)
    status, ctype, payload = req("POST", "/api/captures", raw=raw,
                                 ctype=f"multipart/form-data; boundary={boundary}")
    if status != 200 and status != 201:
        raise RuntimeError(f"upload {fname} failed {status}: {payload[:500]!r}")
    doc = json.loads(payload)
    return doc["capture"]["id"], doc.get("new"), doc["capture"].get("revision")


def run_phase_gradient(cid, label_hint):
    body = {"operation": "phase-gradient", "capture_id": cid,
            "options": {"turn_id": "normal-sense", "roi": ROI,
                        "edge_limit": 1.8, "projection_angle": 0.0, "point": [99, 48]}}
    status, _, payload = req("POST", "/api/results", body=body)
    if status != 200:
        raise RuntimeError(f"run phase-gradient {label_hint} failed {status}: {payload[:800]!r}")
    doc = json.loads(payload)
    return doc


def save_result(rid, label, notes):
    status, _, payload = req("POST", f"/api/results/{rid}/save",
                             body={"label": label, "notes": notes})
    if status != 200:
        raise RuntimeError(f"save {rid} failed {status}: {payload[:800]!r}")
    return json.loads(payload)


def download(path, dest):
    status, ctype, payload = req("GET", path)
    if status != 200:
        raise RuntimeError(f"download {path} failed {status}: {payload[:300]!r}")
    Path(dest).write_bytes(payload)
    return len(payload)


def main():
    print("notes lengths:", len(ORDER_NOTES), len(A_NOTES), len(REP_NOTES),
          "label len:", len(ORDER_LABEL))
    assert len(ORDER_NOTES) <= 400, "order notes too long"
    assert len(A_NOTES) <= 400 and len(REP_NOTES) <= 400
    assert len(ORDER_LABEL) <= 95

    ids = {}
    # 1) substrate first — 开单
    sub_id, new, rev = upload_zip(INPUTS / "substrate-optic.zip")
    ids["substrate_capture_id"] = sub_id
    print("substrate capture:", sub_id, "new=", new, "rev=", rev)

    order_doc = run_phase_gradient(sub_id, "substrate")
    order_rid = order_doc["id"]
    ids["order_result_id"] = order_rid
    rep = order_doc["result"]["summary"]
    print("order result:", order_rid, "status=", order_doc["status"])
    print("  report keys:", sorted(rep.keys()))
    print("  horizontal:", {k: rep["horizontal"][k] for k in
                            ("native_pixels_two_adjacent_edges", "native_pixels_one_adjacent_edge",
                             "disagreeing_two_edges", "under_step_agreement")})
    print("  point:", rep["point"], "point_horizontal:", rep["point_horizontal"])
    (PKT / "order-phase-gradient-result.json").write_text(
        json.dumps(order_doc, ensure_ascii=False, indent=1), encoding="utf-8")

    saved_order = save_result(order_rid, ORDER_LABEL, ORDER_NOTES)
    print("saved order finding:", saved_order["id"], saved_order["status"],
          "saved_at=", saved_order.get("saved_at"))
    ids["order_saved_at"] = saved_order.get("saved_at")

    n1 = download(f"/api/results/{order_rid}/evidence.zip", PKT / "order-phase-gradient-evidence.zip")
    n2 = download(f"/api/results/{order_rid}/analysis.zip", PKT / "order-phase-gradient-analysis.zip")
    n3 = download(f"/api/results/{order_rid}/report.csv", PKT / "order-phase-gradient-report.csv")
    n4 = download(f"/api/results/{order_rid}/receipt.json", PKT / "order-receipt.json")
    print("downloaded evidence/analysis/report/receipt bytes:", n1, n2, n3, n4)

    # 2) import the six optical returns (same library; originals preserved)
    form_ids = {}
    for f in "abcdef":
        cid, new, rv = upload_zip(INPUTS / f"ring-form-{f}-optic.zip")
        form_ids[f] = cid
        print(f"form {f} optic capture:", cid, "new=", new, "rev=", rv)
    ids["form_optic_capture_ids"] = form_ids

    # 3) receipt finding for form-a on the same Adjacent phase slopes entry
    a_doc = run_phase_gradient(form_ids["a"], "form-a")
    a_rid = a_doc["id"]
    ids["form_a_result_id"] = a_rid
    a_rep = a_doc["result"]["summary"]
    print("form-a result:", a_rid,
          "horiz disagree:", a_rep["horizontal"]["disagreeing_two_edges"],
          "vert disagree:", a_rep["vertical"]["disagreeing_two_edges"])
    (PKT / "form-a-phase-gradient-result.json").write_text(
        json.dumps(a_doc, ensure_ascii=False, indent=1), encoding="utf-8")
    save_result(a_rid, A_LABEL, A_NOTES)
    download(f"/api/results/{a_rid}/evidence.zip", PKT / "form-a-phase-gradient-evidence.zip")
    download(f"/api/results/{a_rid}/report.csv", PKT / "form-a-phase-gradient-report.csv")
    print("saved form-a receipt finding:", a_rid)

    # 4) Independent return comparison substrate vs form-a
    body = {"operation": "repeat", "capture_id": sub_id, "repeat_capture_id": form_ids["a"],
            "options": {"turn_id": "normal-sense", "return_turn_id": "normal-sense", "roi": ROI}}
    status, _, payload = req("POST", "/api/results", body=body)
    if status != 200:
        raise RuntimeError(f"repeat failed {status}: {payload[:800]!r}")
    rep_doc = json.loads(payload)
    rep_rid = rep_doc["id"]
    ids["repeat_result_id"] = rep_rid
    ch = rep_doc["result"]["summary"]["channels"]["phase"]
    print("repeat result:", rep_rid, "phase above_limit:", ch["above_declared_limit"],
          "of", ch["common"] if "common" in ch else ch.get("supported_pixels"))
    (PKT / "repeat-substrate-forma-result.json").write_text(
        json.dumps(rep_doc, ensure_ascii=False, indent=1), encoding="utf-8")
    save_result(rep_rid, REP_LABEL, REP_NOTES)
    download(f"/api/results/{rep_rid}/evidence.zip", PKT / "repeat-substrate-forma-evidence.zip")
    print("saved repeat finding:", rep_rid)

    # 5) catalog snapshot
    status, _, payload = req("GET", "/api/library")
    catalog = json.loads(payload)
    (PKT / "library-catalog-after.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nSaved findings in library:")
    for s in catalog["saved"]:
        print(" -", s["id"], "|", s["operation"], "|", s["label"])
    print("Captures:", len(catalog["captures"]))
    (PKT / "workbench-ids.json").write_text(json.dumps(ids, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
    print("\nIDS:", json.dumps(ids, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
