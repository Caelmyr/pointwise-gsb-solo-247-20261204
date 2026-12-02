"""Native coordinates, measured results and support flags in structured exports."""

from io import StringIO
import csv
import json
import re

import numpy as np

from .geometry import Box, physical_point
from .layers import explain
from .native import InputError, points

_MAX_CSV_PIXELS = 80_000


def _spreadsheet_cell(value):
    if value is None:
        return ""
    if isinstance(value,str):
        literal = value.lstrip()
        # Prevent imported labels and notes from being executed by spreadsheet
        # applications. Signed serialized numbers should remain numeric.
        if literal[:1] in {"=","@","+","-"}:
            if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?",literal):
                return "'"+value
    return value


def _write_row(writer, values):
    writer.writerow([_spreadsheet_cell(value) for value in values])


def csv_table(columns, records):
    target = StringIO(newline="")
    writer = csv.writer(target)
    _write_row(writer,columns)
    for row in records:
        _write_row(writer,row)
    return target.getvalue().encode("utf-8")


def _compact_number(number):
    return None if number is None else f"{number:.10g}"


def _scalar(value):
    if value is None or isinstance(value,(str,int,float,bool)):
        return value
    if isinstance(value,(list,dict)):
        return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"))
    return str(value)


def _key_rows(value, chain=()):
    if isinstance(value,dict):
        for name,element in value.items():
            yield from _key_rows(element,chain+(name,))
    elif not isinstance(value,list):
        yield ".".join(chain),_scalar(value)
    elif not any(isinstance(item,(dict,list)) for item in value):
        yield ".".join(chain),_scalar(value)


def domain_csv(analysis):
    """Keep the real original identifiers with each numeric or diagnostic table."""
    output=StringIO(newline="")
    writer=csv.writer(output)
    summary=analysis.summary
    _write_row(writer,["operation","column","value"])
    for name,value in _key_rows(summary):
        if name.split(".")[0]!="recipe":
            _write_row(writer,[analysis.operation,name,value])
    for group,data in summary.items():
        if not isinstance(data,list) or not data or not all(isinstance(item,dict) for item in data):
            continue
        columns=list(dict.fromkeys(column for row in data for column in row))
        writer.writerow([])
        _write_row(writer,[group,*columns])
        for row in data:
            _write_row(writer,[group,*(_scalar(row.get(key)) for key in columns)])
    return output.getvalue().encode("utf-8-sig")


def pixels_csv(capture, layer, region=None):
    box = Box.parse(region,capture.shape)
    if box.pixel_count > _MAX_CSV_PIXELS or layer.values.shape != capture.shape:
        raise InputError("The requested export exceeds the native layer grid.")
    rows = io_pixels(capture,layer,box)
    columns = ["column","row","x_mm","y_mm","value","unit","support_code","unavailable_reasons"]
    return csv_table(columns,rows)


def io_pixels(capture,layer,box):
    for row in range(box.top,box.bottom):
        for column in range(box.left,box.right):
            record = layer.point(column,row)
            world = physical_point(capture,column,row)
            yield [column,row,world["x_mm"],world["y_mm"],_compact_number(record["value"]),
                   record["unit"],record["flags"]," / ".join(record["reasons"])]


def result_point(capture, analysis, at):
    column,row = points(at,capture.shape,"Result pixel")
    values = {layer.identity:layer.point(column,row) for layer in analysis.layers}
    return physical_point(capture,column,row) | {"column":column,"row":row,"measurements":values}


def _checksum_pair(a,b):
    if a.identity != b.identity:
        return {"layer":a.identity,"pass":False,"difference":"layer identities disagree"}
    if a.values.shape != b.values.shape:
        return {"layer":a.identity,"pass":False,"difference":"image grids disagree"}
    if not np.array_equal(a.flags,b.flags):
        return {"layer":a.identity,"pass":False,"difference":"independent support flags disagree"}
    keep = a.valid
    if not np.allclose(a.values[keep],b.values[keep],rtol=0,atol=1e-12):
        return {"layer":a.identity,"pass":False,"difference":"valid result values disagree",
                "max_abs":float(np.max(np.abs(a.values[keep]-b.values[keep])))}
    return {"layer":a.identity,"pass":True,"compared_pixels":int(keep.sum()),
            "max_abs":float(np.max(np.abs(a.values[keep]-b.values[keep]))) if np.any(keep) else None}


def replay_check(frozen,current):
    same_id = (frozen.operation == current.operation and frozen.version == current.version
               and frozen.input_hashes == current.input_hashes and frozen.options == current.options)
    same_summary = frozen.summary == current.summary
    same_count = len(frozen.layers) == len(current.layers)
    layers = [_checksum_pair(prior,new) for prior,new in zip(frozen.layers,current.layers)] if same_count else []
    return {"ok":same_id and same_summary and same_count and all(row["pass"] for row in layers),
            "same_engine_recipe":same_id,"same_report":same_summary,
            "same_layer_count":same_count,"layers":layers}
