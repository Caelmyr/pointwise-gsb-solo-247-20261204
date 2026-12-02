"""Independent empty-channel return, separated from all specimen measurements."""

from dataclasses import dataclass

import numpy as np

from .channels import Channel, divide
from .comparison import NativeDifference, _compatible_return, _repeat_pair
from .fringe import Study, signal_flags
from .geometry import Box, physical_point
from .layers import Layer, Reason, finite_stats, mark
from .native import float_value, int_value


@dataclass(frozen=True)
class Controls:
    level_adu: float
    visibility: float
    phase_rad: float
    tile_width: int

    @classmethod
    def from_options(cls, options):
        return cls(float_value(options.get("reference_mean_limit", .05), "Empty mean relative tolerance", .002, .5),
                   float_value(options.get("reference_visibility_limit", .025), "Empty visibility tolerance", .001, .3),
                   float_value(options.get("reference_phase_limit", .095), "Empty phase tolerance (rad)", .005, 1.5),
                   int_value(options.get("tile_size", 22), "Reference tile size (pixels)", 5, 100))

    def public(self):
        return {"mean_fraction": self.level_adu, "visibility_fraction": self.visibility,
                "phase_rad": self.phase_rad, "tile_size_px": self.tile_width}


@dataclass(frozen=True)
class Comparison:
    mean_ratio: NativeDifference
    contrast: NativeDifference
    phase: NativeDifference


def _empty_fit_matching(first, second, options):
    _compatible_return(first.capture, second.capture)
    a, b = _repeat_pair(first, second, options)
    return a.turn, a.empty_fit, b.turn, b.empty_fit


def _mean_change(a, b, area, outside):
    ratio = divide(b.mean, a.mean) - 1
    relative = ratio + 1
    uncertainty = np.hypot(divide(b.mean_sigma, a.mean), relative * divide(a.mean_sigma, a.mean))
    average_a = Channel(a.mean, a.mean_sigma, a.flags)
    average_b = Channel(b.mean, b.mean_sigma, b.flags)
    flags = signal_flags(ratio, a.flags | b.flags | outside)
    return NativeDifference(average_a, average_b, ratio, uncertainty, flags, area)


def _visibility_change(a, b, area, flags):
    contrast_a = Channel(a.visibility, a.vis_sigma, a.flags)
    contrast_b = Channel(b.visibility, b.vis_sigma, b.flags)
    return NativeDifference.read(contrast_a, contrast_b, area, flags)


def _phase_flags(first, study):
    flags = first.flags.copy()
    mark(flags, first.visibility < study.settings.small_visibility, Reason.UNRESOLVED_SIGNAL)
    return signal_flags(first.phase, flags)


def _phase_change(study, before, after, common, flags):
    first = Channel(before.phase, before.phase_sigma, _phase_flags(before, study))
    second = Channel(after.phase, after.phase_sigma, _phase_flags(after, study))
    raw = NativeDifference.read(first, second, common, flags, circular=True)
    covered = raw.common
    if not np.any(covered):
        return raw, None, None
    phase_vector = np.exp(1j * raw.difference[covered]).mean()
    offset = float(np.angle(phase_vector))
    aligned = (raw.difference - offset + np.pi) % (2 * np.pi) - np.pi
    amended = NativeDifference(first, second, aligned, raw.uncertainty, raw.flags, common)
    return amended, offset, float(abs(phase_vector))


def _render_output(capture, values, settings, area):
    units = {"mean_ratio": "fraction", "contrast": "fraction", "phase": "rad"}
    titles = {"mean_ratio": "Independent empty mean drift",
              "contrast": "Independent empty fringe visibility drift",
              "phase": "Independent empty phase pattern drift after global circular offset"}
    limits = {"mean_ratio": settings.level_adu, "contrast": settings.visibility, "phase": settings.phase_rad}
    result = []
    coverage = np.zeros(capture.shape, dtype=np.uint8)
    screens = np.zeros(capture.shape, dtype=np.uint8)
    for index, (key, limit) in enumerate(limits.items()):
        value = getattr(values, key)
        keep = value.common
        exceeded = value.attributable(limit)
        coverage |= (keep.astype(np.uint8) << index)
        screens |= (exceeded.astype(np.uint8) << index)
        result.append(Layer.build(f"empty-delta-{key.replace('_', '-')}", titles[key], units[key], "diverging",
                                  value.difference, value.flags, (-limit, limit)))
    outside = np.zeros(capture.shape, dtype=np.uint16)
    mark(outside, ~area, Reason.OUTSIDE_REGION)
    result.append(Layer.build("empty-common-tests", "Supported independent empty-channel comparisons",
                              "bit mask", "zones", coverage, outside, (0, 7)))
    result.append(Layer.build("empty-failed-tests", "Empty-channel differences above their individual limits",
                              "bit mask", "zones", screens, outside, (0, 7)))
    return tuple(result)


def _local_stats(change, bounds, threshold):
    rows, columns = bounds.slices()
    keep = change.common[rows, columns]
    selected = change.difference[rows, columns][keep]
    if not len(selected):
        return {"common": 0, "median": None, "outside": 0, "retained_fraction": 0}
    return {"common": int(keep.sum()), "median": float(np.median(selected)),
            "outside": int(np.count_nonzero(abs(selected) > threshold)),
            "retained_fraction": int(keep.sum()) / bounds.pixel_count}


def _tiles(capture, box, width, values, settings):
    pieces = []
    native = (("mean", values.mean_ratio, settings.level_adu),
              ("visibility", values.contrast, settings.visibility),
              ("phase", values.phase, settings.phase_rad))
    for y0 in range(box.top, box.bottom, width):
        for x0 in range(box.left, box.right, width):
            bounds = Box(x0, y0, min(x0 + width, box.right), min(y0 + width, box.bottom))
            tiles = {}
            for name, raster, cutoff in native:
                tiles[name] = _local_stats(raster, bounds, cutoff)
            severity = sum(value["outside"] for value in tiles.values())
            pieces.append((severity, {"native_bounds": bounds.as_list(),
                                     "start_mm": physical_point(capture, x0, y0),
                                     "screened_original_pixel_tests": severity,
                                     "measurements": tiles}))
    pieces.sort(key=lambda row: -row[0])
    return len(pieces), [item for _, item in pieces[:100]]


def _tables(values, settings):
    return {"mean_difference": values.mean_ratio.table(settings.level_adu),
            "visibility_difference": values.contrast.table(settings.visibility),
            "phase_pattern_difference": values.phase.table(settings.phase_rad)}


def stabilize_empty(primary, other, options):
    secondary = Study(other, options)
    a_turn, a, b_turn, b = _empty_fit_matching(primary, secondary, options)
    capture = primary.capture
    roi = Box.parse(options.get("roi"), capture.shape)
    area = roi.mask(capture.shape)
    flags = np.zeros(capture.shape, dtype=np.uint16)
    mark(flags, ~area, Reason.OUTSIDE_REGION)
    controls = Controls.from_options(options)
    mean = _mean_change(a, b, area, flags)
    visibility = _visibility_change(a, b, area, flags)
    phase, offset, coherence = _phase_change(primary, a, b, area, flags)
    change = Comparison(mean, visibility, phase)
    count, worst_tiles = _tiles(capture, roi, controls.tile_width, change, controls)
    checked = {"1": "difference of fitted means", "2": "difference of empty visibility",
               "4": "wrapped empty phase pattern after global circular offset"}
    report = {
        "roi": roi.as_list(), "fit": primary.settings.public(), "limits": controls.public(),
        "primary_empty_turn": a_turn.public(), "return_empty_turn": b_turn.public(),
        "global_empty_phase_shift_rad": offset, "global_empty_phase_coherence": coherence,
        "tile_count": count, "worst_native_tiles": worst_tiles, "comparison_bits": checked,
        "primary_empty_originals": [frame.spec.public() for frame in a.frames],
        "return_empty_originals": [frame.spec.public() for frame in b.frames],
        "originals_used": list(capture.dark + a_turn.empty),
        "return_originals_used": list(other.dark + b_turn.empty),
        "meaning": "Compare empty-channel references against each other before accepting any specimen comparison.",
    } | _tables(change, controls)
    return _render_output(capture, change, controls, area), report
