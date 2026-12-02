"""Region-wise review of retained physical scatter planes and phase turn support."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .channels import plane_review
from .fringe import signal_flags
from .geometry import Box
from .layers import Layer, Reason, finite_stats, mark
from .native import InputError, float_value, int_value, key_value, object_value, rows_value
from .tensor import model

DEFAULT_SCAN_HEADINGS = (0., 30., 60., 90., 120., 150.)


@dataclass(frozen=True)
class NamedRegion:
    name: str
    box: Box

    @classmethod
    def parse(cls, item, shape):
        row = object_value(item, "Named native region")
        identity = key_value(row.get("id"), "Region ID")
        if row.get("box") is None:
            raise InputError("Each named region needs explicit native bounds.")
        return cls(identity, Box.parse(row["box"], shape))

    def record(self):
        return {"id": self.name, "box": self.box.as_list(), "pixel_count": self.box.pixel_count}


def _initial_regions(shape):
    height, width = shape
    return [
        NamedRegion("whole-frame", Box(0, 0, width, height)),
        NamedRegion("native-left", Box(0, 0, max(1, width // 2), height)),
        NamedRegion("native-right", Box(max(1, width // 2), 0, width, height)),
    ]


def _regions(options, shape):
    data = options.get("regions")
    if data is None:
        roi = Box.parse(options.get("roi"), shape)
        if options.get("roi"):
            return [NamedRegion("marked-region", roi)]
        return _initial_regions(shape)
    definitions = rows_value(data, "Named native regions", 1, 12)
    regions = [NamedRegion.parse(item, shape) for item in definitions]
    if len({item.name for item in regions}) != len(regions):
        raise InputError("Named physical regions must have distinct IDs.")
    return regions


def named_coverage(selection, flags):
    counts = {}
    for reason in Reason:
        count = int(np.count_nonzero(selection & ((flags & int(reason)) != 0)))
        if count:
            counts[str(int(reason))] = count
    return counts


def _insert_world(table, capture, column, row):
    table["column"] = int(column)
    table["row"] = int(row)
    table["x_mm"] = float(capture.origin_mm[0] + capture.spacing_mm * column)
    table["y_mm"] = float(capture.origin_mm[1] + capture.spacing_mm * row)


def _worst_supported(capture, scores, good, absolute):
    if not np.any(good):
        return None
    rank = abs(scores) if absolute else scores
    flat = np.argmax(np.where(good, rank, -np.inf))
    row, column = np.unravel_index(flat, capture.shape)
    result = {"physical_value": float(scores[row, column])}
    _insert_world(result, capture, column, row)
    return result


def _area_totals(support, capture):
    pixels = int(support.sum())
    return {"pixels": pixels, "area_mm2": pixels * capture.spacing_mm ** 2}


def _axis_angles(values, strength, good):
    if not np.any(good):
        return {"principal_mean_deg": None, "directed_resultant": None}
    weighted = strength[good]
    phasors = np.exp(2j * np.deg2rad(values[good]))
    resultant = np.sum(phasors * weighted) / weighted.sum()
    if abs(resultant) < 1e-9:
        return {"principal_mean_deg": None, "directed_resultant": float(abs(resultant))}
    return {"principal_mean_deg": float((.5 * np.rad2deg(np.angle(resultant))) % 180.),
            "directed_resultant": float(abs(resultant))}


def _projected_stats(fitted, angles, good):
    records = []
    for angle in angles:
        prediction = fitted.prediction(angle)
        rows = finite_stats(prediction[good])
        records.append({"grating_angle_deg": angle, "projection": rows})
    return records


def _orientation_region(capture, fitted, region, strength, clear, settings, angles):
    inside = region.box.mask(capture.shape)
    tensor_valid = inside & (fitted.flags == 0)
    axis_valid = tensor_valid & clear
    eigen_gap = fitted.upper - fitted.lower
    response_classes = {
        "not_resolved": _area_totals(inside & ~tensor_valid, capture),
        "below_axis_limit": _area_totals(tensor_valid & ~axis_valid, capture),
        "axis_resolved": _area_totals(axis_valid, capture),
    }
    return region.record() | {
        "support_by_class": response_classes,
        "tensor_statistics": {
            "strong": finite_stats(fitted.upper[tensor_valid]),
            "weak": finite_stats(fitted.lower[tensor_valid]),
            "gap": finite_stats(eigen_gap[tensor_valid]),
        },
        "anisotropy_statistics": finite_stats(strength[axis_valid]),
        "circular_orientation": _axis_angles(fitted.axes_deg, strength, axis_valid),
        "projection_angles": _projected_stats(fitted, angles, tensor_valid),
        "position_of_most_anisotropy": _worst_supported(capture, strength, axis_valid, False),
        "axis_minimum_fraction": settings["minimum_fraction"],
        "axis_minimum_gap": settings["minimum_gap"],
    }


def orientation_review(study, options):
    capture = study.capture
    fitted = model(study, options)
    shape = capture.shape
    regions = _regions(options, shape)
    threshold = float_value(options.get("minimum_fraction", .18), "Minimum anisotropy fraction", .01, .98)
    gap = float_value(options.get("minimum_gap", .04), "Minimum directional attenuation gap", .002, .95)
    raw_angles = options.get("angles_deg", list(DEFAULT_SCAN_HEADINGS))
    raw_angles = rows_value(raw_angles, "Report direction preview", 1, 12)
    angles = [float_value(value, "Report direction (degrees)", 0, 179.999) for value in raw_angles]
    if len(set(angles)) != len(angles):
        raise InputError("Do not repeat projection directions in the orientation report.")
    strength = fitted.strength
    weakest, strongest = fitted.lower, fitted.upper
    reliable = (strength >= threshold) & (strongest - weakest >= gap) & (fitted.flags == 0)
    bounds = Box.parse(options.get("roi"), shape)
    area = bounds.mask(shape)
    region = np.zeros(shape, dtype=np.uint16)
    mark(region, ~area, Reason.OUTSIDE_REGION)
    tensor_flags = fitted.flags | region
    axis_flags = tensor_flags.copy()
    mark(axis_flags, ~reliable & (tensor_flags == 0), Reason.UNRESOLVED_SIGNAL)
    layers = (
        Layer.build("orientation", "Axis of stronger directional loss", "deg · axial", "phase",
                    fitted.axes_deg, axis_flags, (0, 180)),
        Layer.build("anisotropy", "Normalized contrast between principal directions", "fraction", "sequential",
                    strength, signal_flags(strength, tensor_flags), (0, 1)),
        Layer.build("eigen-gap", "Directional attenuation difference", "−ln ratio", "magnitude",
                    strongest - weakest, tensor_flags, (0, 1.2)),
        Layer.build("orientation-coverage", "Resolved, isotropic, or missing direction", "class", "zones",
                    (fitted.flags == 0).astype(np.uint8) + reliable.astype(np.uint8), region, (0, 2)),
    )
    settings = {"minimum_fraction": threshold, "minimum_gap": gap}
    table = [_orientation_region(capture, fitted, zone, strength, reliable, settings, angles) for zone in regions]
    sources = list(capture.dark)
    for turn in fitted.turns:
        sources.extend(turn.empty + turn.specimen)
    return layers, {
        "fit_turns": [turn.public() for turn in fitted.turns], "roi": bounds.as_list(),
        "area_measure": "The stated native pixel pitch supplies mm² for supported areas.",
        "axis_mean_method": "Anisotropy-weighted axial average using doubled physical angles.",
        "cut_levels": settings, "regions": table, "originals_used": sources,
    }


def _take_pixels(component, label):
    rows, columns = np.nonzero(component == label)
    return rows, columns


def _component_summary(capture, component, label, layer):
    rows, columns = _take_pixels(component, label)
    flat = rows * capture.grid.width + columns
    cell_area = capture.spacing_mm ** 2
    result = {
        "component": int(label),
        "bounds_exclusive_px": [int(columns.min()), int(rows.min()), int(columns.max() + 1), int(rows.max() + 1)],
        "pixels": len(flat), "area_mm2": len(flat) * cell_area,
        "value_statistics": finite_stats(layer.values[rows, columns]),
    }
    _insert_world(result, capture, int(np.rint(columns.mean())), int(np.rint(rows.mean())))
    return result


def _angle_selection(channel, absolute, threshold):
    if absolute:
        return abs(channel.values) >= threshold
    return channel.values >= threshold


def _find_regions(selection, count_floor):
    components, n = ndimage.label(selection)
    frequencies = np.bincount(components.ravel(), minlength=n + 1)
    frequencies[0] = 0
    accepted = frequencies >= count_floor
    cleared = np.where(accepted[components], components, 0)
    all_ids = np.flatnonzero(accepted)
    order = np.argsort(-frequencies[all_ids], kind="stable")
    return cleared, all_ids[order], int(np.sum(frequencies[~accepted]))


def _field_region(capture, layer, region, select, labels):
    inside = region.box.mask(capture.shape)
    observed = inside & layer.valid
    chosen = select & observed
    labels_in_region = np.unique(labels[chosen]).tolist()
    properties = {
        "observable": _area_totals(observed, capture), "above_threshold": _area_totals(chosen, capture),
        "reasons": named_coverage(inside, layer.flags), "component_ids": labels_in_region,
        "peak": _worst_supported(capture, layer.values, chosen, layer.identity == "phase"),
    }
    return region.record() | properties


def mapped_regions(study, options):
    capture = study.capture
    field = key_value(options.get("field", "scatter"), "Physical map to summarize")
    allowed = {"scatter", "phase", "transmission"}
    if field not in allowed:
        raise InputError("Select an optical channel with native-grid values.")
    threshold = float_value(options.get("level", .35), "Physical map threshold", .001, 3.1)
    min_pixels = int_value(options.get("component_min_pixels", 12), "Minimum component area (pixels)", 1, 1500)
    region_map, optical_receipt = plane_review(field, study, options)
    layer = region_map[0]
    valid = layer.valid
    selected = _angle_selection(layer, field == "phase", threshold) & valid
    labels, report_ids, below_minimum = _find_regions(selected, min_pixels)
    retained = labels != 0
    scans = _regions(options, capture.shape)
    frames = [_field_region(capture, layer, zone, retained, labels) for zone in scans]
    results = [_component_summary(capture, labels, label, layer) for label in report_ids[:80]]
    boundary = retained & ~ndimage.binary_erosion(retained)
    display = Layer.build("mapped-components", "Supported physical regions above threshold", "class", "zones",
                          np.where(retained, np.where(boundary, 2, 1), 0), layer.flags, (0, 2))
    extra = Layer.build("component-ordinal", "Native connected component number", "component", "sequential",
                        labels, layer.flags, (0, max(1, int(labels.max()))))
    report = {
        "optical_channel": optical_receipt, "level": threshold, "minimum_component_pixels": min_pixels,
        "component_connectivity": "4-neighbor; masked cells break continuity.",
        "marked_pixels": _area_totals(retained, capture), "discarded_small_component_pixels": below_minimum,
        "components_above_minimum": len(report_ids), "components": results, "regions": frames,
    }
    return (display, extra, layer), report
