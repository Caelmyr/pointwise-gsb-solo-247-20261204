"""Preserve the measured complex ratio alongside its logarithmic display."""

from dataclasses import dataclass

import numpy as np

from .channels import optical_planes
from .fringe import signal_flags
from .geometry import Box, physical_point
from .layers import Layer, Reason, finite_stats, mark
from .native import float_value, points


@dataclass(frozen=True)
class Arc:
    turn: object
    amplitude: np.ndarray
    phasor: np.ndarray
    flags: np.ndarray

    @property
    def valid(self):
        return self.flags == 0

    @property
    def angle(self):
        return np.angle(self.phasor)


def measured_arc(study, pair):
    source = optical_planes(study, pair).relative_carrier
    return Arc(pair.turn, abs(source.values), source.values, signal_flags(source.values, source.flags))


def _reported_number(value):
    return float(value) if np.isfinite(value) else None


def _point(arc, column, row, capture):
    covered = arc.valid[row, column]
    value = arc.phasor[row, column]
    strength = arc.amplitude[row, column]
    world = physical_point(capture, column, row)
    return world | {
        "column": column, "row": row, "support_flag": int(arc.flags[row, column]),
        "real_ratio": _reported_number(value.real) if covered else None,
        "imaginary_ratio": _reported_number(value.imag) if covered else None,
        "amplitude": _reported_number(strength) if covered else None,
        "angle_rad": _reported_number(np.angle(value)) if covered else None,
    }


def _center_and_spread(arc, area, resolved):
    inside = arc.valid & area
    phasor = arc.phasor[inside]
    if len(phasor):
        center = phasor.mean()
        magnitude_weight = np.abs(phasor).sum()
        directional_balance = abs(phasor.sum()) / magnitude_weight if magnitude_weight else None
        average = {"real": float(center.real), "imaginary": float(center.imag),
                   "magnitude": float(abs(center)), "directional_balance": _reported_number(directional_balance)
                   if directional_balance is not None else None}
    else:
        average = None
    weak = inside & ~resolved
    return {
        "common_samples": int(inside.sum()), "resolved_carrier_pixels": int((resolved & inside).sum()),
        "below_carrier_floor_pixels": int(weak.sum()),
        "complex_average": average, "amplitude_statistics": finite_stats(arc.amplitude[inside]),
        "real_statistics": finite_stats(phasor.real), "imaginary_statistics": finite_stats(phasor.imag),
    }


def _layer_masks(arc, area, resolved):
    original = arc.flags.copy()
    mark(original, ~area, Reason.OUTSIDE_REGION)
    phase_flags = original.copy()
    mark(phase_flags, (original == 0) & ~resolved, Reason.UNRESOLVED_SIGNAL)
    return original, phase_flags


def visibility_review(study, options):
    capture = study.capture
    pair = study.pair(options.get("turn_id"))
    arc = measured_arc(study, pair)
    box = Box.parse(options.get("roi"), capture.shape)
    area = box.mask(capture.shape)
    floor = float_value(options.get("carrier_floor", .045), "Relative carrier resolution floor", .002, 1)
    resolved = arc.amplitude >= floor
    values, phase_flags = _layer_masks(arc, area, resolved)
    at = options.get("point", [capture.grid.width // 2, capture.grid.height // 2])
    col, row = points(at, capture.shape, "Carrier result pixel")
    layers = (
        Layer.build("relative-amplitude", "Measured relative carrier amplitude", "fraction",
                    "sequential", arc.amplitude, values, (0, 1.15)),
        Layer.build("real-visibility", "Real component of the complex ratio", "fraction",
                    "diverging", arc.phasor.real, values, (-1.15, 1.15)),
        Layer.build("imaginary-visibility", "Quadrature component of the complex ratio", "fraction",
                    "diverging", arc.phasor.imag, values, (-.85, .85)),
        Layer.build("resolved-carrier-angle", "Wrapped phase where the carrier is resolved", "rad",
                    "phase", arc.angle, phase_flags, (-np.pi, np.pi)),
    )
    report = _center_and_spread(arc, area, resolved) | {
        "turn": arc.turn.public(), "roi": box.as_list(), "threshold": floor, "fit": study.settings.public(),
        "point": _point(arc, col, row, capture), "originals_used": list(capture.dark + arc.turn.empty + arc.turn.specimen),
        "reference": "Ratio of separately fitted complex first harmonics after normalization by their respective means.",
        "physical_basis": "The sign is tied to the originally recorded phase coordinate of each image.",
    }
    return layers, report


def shared_carrier_statistics(study, pair, area):
    """Record whether a dark-field display relies on a barely measurable carrier."""
    arc = measured_arc(study, pair)
    cut = study.settings.small_visibility
    resolved = arc.amplitude >= cut
    matched = area & arc.valid
    return {"shared_ratio_pixels": int(matched.sum()),
            "resolved_ratio_pixels": int((matched & resolved).sum()),
            "weak_ratio_pixels": int((matched & ~resolved).sum()),
            "negative_real_ratio_pixels": int((matched & (arc.phasor.real < 0)).sum())}
