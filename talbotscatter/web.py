"""Local HTTP application for the TalbotScatter imaging workbench."""

from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
import re

from flask import Flask, Response, jsonify, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge

from . import capture_sheet, display, exchange, intake, observations, operations, reporting, simulator, source_checks
from .native import InputError, MAX_ZIP, int_value, object_value, string_value
from .storage import Library, LibraryError, MissingRecord

STATIC = Path(__file__).resolve().parent.parent / "static"
CAPTURE_ID = re.compile(r"^cap-[a-f0-9]{28}$")
RESULT_ID = re.compile(r"^run-[a-f0-9]{28}$")
SCENES = {scene.revision:scene for scene in simulator.SCENES}


def _body():
    return object_value(request.get_json(silent=False),"Request body")


def _capture_id(value):
    if not isinstance(value,str) or not CAPTURE_ID.fullmatch(value):
        raise InputError("Choose a capture from the native library.")
    return value


def _result_id(value):
    if not isinstance(value,str) or not RESULT_ID.fullmatch(value):
        raise InputError("Choose a workbench result.")
    return value


def _req_file(limit):
    data = request.files.get("file")
    if data is None or not data.filename:
        raise InputError("Choose a native ZIP file to continue.")
    raw = data.stream.read(limit+1)
    if len(raw) > limit:
        raise InputError(f"The ZIP exceeds the {limit // (1024**2)} MiB limit.")
    return raw


def _arg_int(name, default=None):
    value = request.args.get(name,default)
    if value is None:
        raise InputError(f"Missing {name}.")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{name} must be a whole number.") from exc


def _arg_float(name):
    value = request.args.get(name)
    if value in (None,""):
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise InputError(f"{name} must be a number.") from exc


def _image(data):
    return Response(data,mimetype="image/png",headers={"Cache-Control":"no-store"})


def _download(payload, name, mime):
    return send_file(BytesIO(payload),mimetype=mime,as_attachment=True,download_name=name,
                     max_age=0)


def _physical_options(document):
    settings = document.get("options",{})
    values = object_value(settings,"Measurement options")
    if len(values) > 55:
        raise InputError("The measurement contains too many settings.")
    return values


def _result_payload(library, identity, catalog=False):
    metadata,analysis,_ = library.result(identity)
    payload = metadata | {"result":analysis.browser()}
    if catalog:
        payload["library"] = library.catalog()
    return jsonify(payload)


def _select_inputs(library, document, operation, options):
    chosen = _capture_id(document.get("capture_id"))
    ids = (chosen,)
    secondary = None
    if operation in operations.PAIR_OPERATIONS:
        secondary = _capture_id(document.get("repeat_capture_id"))
        ids += (secondary,)
    known = library.known_preview(operation,ids,options)
    if known:
        return ids,known,None,None
    first = library.capture(chosen)[1]
    second = library.capture(secondary)[1] if secondary else None
    return ids,None,first,second


@lru_cache(maxsize=1)
def launch_preview():
    from .native import parse_capture
    demo=parse_capture(simulator.capture_bytes("initial"))
    data = operations.measure("scatter", demo, {})
    return display.png_image(display.paint(data.layer("scatter")))


def create_app(data_path=None):
    app = Flask(__name__,static_folder=str(STATIC),static_url_path="/assets")
    app.json.sort_keys = False
    app.config.update(MAX_CONTENT_LENGTH=exchange.MAX_EXCHANGE+1024**2,
                      MAX_FORM_MEMORY_SIZE=384*1024,MAX_FORM_PARTS=8)
    library = Library(data_path or os.getenv("TALBOTSCATTER_DATA","data"))

    @app.after_request
    def keep_local_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob:; object-src 'none'; "
            "frame-ancestors 'none'; base-uri 'self'; style-src 'self'; script-src 'self'")
        return response

    @app.errorhandler(InputError)
    def bad_input(error):
        return jsonify(error=str(error)),400

    @app.errorhandler(MissingRecord)
    def absent_record(error):
        return jsonify(error=error.args[0]),404

    @app.errorhandler(LibraryError)
    def bad_library(error):
        return jsonify(error=str(error)),409

    @app.errorhandler(RequestEntityTooLarge)
    def oversized(_):
        return jsonify(error="The selected file exceeds this local service's upload limit."),413

    @app.get("/")
    def home():
        return app.send_static_file("index.html")

    @app.get("/health")
    def health():
        return jsonify(status=library.health_check(), app="TalbotScatter", engine=operations.ENGINE)

    @app.get("/api/library")
    def catalog():
        choices = [{"id":key}|value for key,value in operations.OPERATIONS.items()]
        return jsonify(library.catalog() | {"operations":choices,"source_checks":source_checks.public_choices(),
                       "demos":[{"id":scene.revision,"title":scene.label,"short_name":scene.short_name} for scene in SCENES.values()]})

    @app.get("/api/demo-preview.png")
    def demo_preview():
        return _image(launch_preview())

    @app.post("/api/captures/demo")
    def load_demo():
        selection = _body().get("revision","initial")
        if selection not in set(SCENES) | {"both"}:
            raise InputError("Choose an available teaching study.")
        chosen = ("initial","repeat") if selection == "both" else (selection,)
        loaded = [library.add_capture(simulator.capture_bytes(which))[0] for which in chosen]
        return jsonify({"captures":loaded,"library":library.catalog()})

    @app.post("/api/captures")
    def upload_capture():
        metadata, added = library.add_capture(_req_file(MAX_ZIP))
        return jsonify({"capture":metadata,"new":added}),201 if added else 200

    @app.get("/api/captures/<identity>")
    def capture_data(identity):
        return jsonify(library.capture_metadata(_capture_id(identity)))

    @app.get("/api/captures/<identity>/original.zip")
    def download_capture(identity):
        _,capture,data = library.capture(_capture_id(identity))
        return _download(data,f"{capture.specimen_id}-{capture.revision}-original.zip","application/zip")

    @app.get("/api/captures/<identity>/source-packet.zip")
    def export_independent_sources(identity):
        _,capture,_ = library.capture(_capture_id(identity))
        packet = intake.source_packet(capture)
        return _download(packet,f"{capture.specimen_id}-{capture.revision}-source-packet.zip","application/zip")

    @app.post("/api/intake/inspect")
    def inspect_sources():
        examined = intake.assemble(_req_file(MAX_ZIP))
        return jsonify(examined.public())

    @app.post("/api/intake/import")
    def import_sources():
        assembled = intake.assemble(_req_file(MAX_ZIP))
        meta,added = library.add_capture(assembled.native_bytes)
        return jsonify({"capture":meta,"new":added,"receipt":assembled.public()}),201 if added else 200

    @app.get("/api/captures/<identity>/frames/<frame_id>/<kind>")
    def frame_data(identity,frame_id,kind):
        _,capture,_ = library.capture(_capture_id(identity))
        frame = capture.frame(frame_id)
        if kind == "raw.png":
            return _download(frame.raw_png,f"{frame.spec.id}-native.png","image/png")
        if kind == "mask.png":
            return _download(frame.support_png,f"{frame.spec.id}-support.png","image/png")
        if kind == "preview.png":
            return _image(display.preview_original(capture,frame,mark_hidden=True))
        if kind == "support-preview.png":
            return _image(display.show_mask(frame))
        raise InputError("Choose an original preview, raw PNG or mask PNG.")

    @app.get("/api/captures/<identity>/contact-sheet.zip")
    def make_contact_sheet(identity):
        _,capture,_ = library.capture(_capture_id(identity))
        choices = request.args.getlist("frame") or None
        options = {"columns":_arg_int("columns",4),"frame_ids":choices}
        output = capture_sheet.export_sheet(capture,options)
        return _download(output,f"{capture.specimen_id}-{capture.revision}-contact-sheet.zip","application/zip")

    @app.get("/api/captures/<identity>/point")
    def capture_point(identity):
        _,capture,_ = library.capture(_capture_id(identity))
        col,row = _arg_int("column"),_arg_int("row")
        frame_ids = request.args.getlist("frame") or None
        return jsonify(observations.point_sources(capture,[col,row],frame_ids))

    @app.post("/api/results")
    def run_measurement():
        doc = _body()
        operation = string_value(doc.get("operation"),"Measurement operation",40)
        if operation not in operations.OPERATIONS:
            raise InputError("Choose a workbench measurement.")
        options = _physical_options(doc)
        ids,known,first,second = _select_inputs(library,doc,operation,options)
        if known:
            return _result_payload(library,known)
        result = operations.measure(operation,first,options,second)
        record = library.add_preview(result,ids)
        return _result_payload(library,record["id"])

    @app.get("/api/results/<identity>")
    def read_result(identity):
        return _result_payload(library,_result_id(identity))

    @app.post("/api/results/<identity>/save")
    def save_result(identity):
        doc = _body()
        library.save(_result_id(identity),doc.get("label"),doc.get("notes"))
        return _result_payload(library,identity,catalog=True)

    @app.get("/api/results/<identity>/layers/<layer>.png")
    def render_layer(identity,layer):
        _,analysis,_ = library.result(_result_id(identity))
        source = analysis.layer(layer)
        pixels = display.paint(source,_arg_float("low"),_arg_float("high"),request.args.get("palette"))
        return _image(display.png_image(pixels))

    @app.get("/api/results/<identity>/point")
    def inspect_result(identity):
        metadata,analysis,_ = library.result(_result_id(identity))
        _,capture,_ = library.capture(metadata["capture_id"])
        point = reporting.result_point(capture,analysis,[_arg_int("column"),_arg_int("row")])
        return jsonify(point)

    @app.get("/api/results/<identity>/receipt.json")
    def review_receipt(identity):
        metadata,analysis,data = library.result(_result_id(identity))
        return jsonify({"format":"talbotscatter-review-receipt/1","analysis_metadata":metadata,
                        "numerical_pack_bytes":len(data),"recipe":analysis.base_manifest(),
                        "layers":[layer.payload() for layer in analysis.layers]})

    @app.get("/api/results/<identity>/report.csv")
    def export_report(identity):
        _,analysis,_ = library.result(_result_id(identity))
        return _download(reporting.domain_csv(analysis),f"{analysis.operation}-report.csv","text/csv")

    @app.get("/api/results/<identity>/pixels/<layer>.csv")
    def export_pixels(identity,layer):
        data,analysis,_ = library.result(_result_id(identity))
        capture = library.capture(data["capture_id"])[1]
        selected = analysis.layer(layer)
        result = reporting.pixels_csv(capture,selected)
        return _download(result,f"{selected.identity}-native-grid.csv","text/csv")

    @app.get("/api/results/<identity>/analysis.zip")
    def export_result(identity):
        _,analysis,packet = library.result(_result_id(identity))
        return _download(packet,f"{analysis.operation}-analysis.zip","application/zip")

    @app.post("/api/results/<identity>/replay")
    def replay_result(identity):
        data,analysis,_ = library.result(_result_id(identity))
        first = library.capture(data["capture_id"])[1]
        related = data["repeat_capture_id"]
        second = library.capture(related)[1] if related else None
        res = operations.measure(analysis.operation,first,analysis.options,second)
        return jsonify(reporting.replay_check(analysis,res))

    @app.get("/api/results/<identity>/evidence.zip")
    def export_evidence(identity):
        metadata,analysis,packet = library.result(_result_id(identity))
        references = [metadata["capture_id"]]
        if metadata["repeat_capture_id"]:
            references.append(metadata["repeat_capture_id"])
        originals = tuple(library.capture(one)[2] for one in references)
        evidence = exchange.package(metadata,analysis,packet,originals)
        return _download(evidence,f"{analysis.operation}-evidence.zip","application/zip")

    @app.post("/api/exchange/inspect")
    def archive_inspection():
        archived = exchange.inspect_evidence(_req_file(exchange.MAX_EXCHANGE))
        return jsonify(archived.public())

    @app.post("/api/exchange/restore")
    def restore_evidence():
        archived = exchange.inspect_evidence(_req_file(exchange.MAX_EXCHANGE))
        saved,reused = library.restore(archived)
        return jsonify({"evidence":archived.public(),"saved":saved,"already_present":reused})

    return app


def main():
    app = create_app()
    host = os.getenv("TALBOTSCATTER_HOST","0.0.0.0")
    port = int(os.getenv("PORT","8080"))
    app.run(host=host,port=port,use_reloader=False,threaded=True)


if __name__ == "__main__":
    main()
