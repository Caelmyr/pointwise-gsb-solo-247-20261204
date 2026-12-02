"""Comparisons on declared registered grids, with independent sources and local masks."""

from dataclasses import dataclass

import numpy as np

from .channels import Channel, optical_planes, report_region
from .fringe import Study, signal_flags
from .layers import Layer, Reason, finite_stats, mark
from .native import InputError, float_value
from .tensor import _region
from .visibility_review import shared_carrier_statistics


@dataclass(frozen=True)
class DeltaRule:
    key: str
    options_name: str
    title: str
    unit: str
    default: float
    circular: bool = False


DELTA_RULES = (
    DeltaRule("transmission", "transmission_limit", "Normalized transmission", "fraction", .024),
    DeltaRule("phase", "phase_limit_rad", "Wrapped differential phase", "rad", .060, True),
    DeltaRule("scatter", "scatter_limit", "Relative visibility loss", "−ln ratio", .050),
)


@dataclass(frozen=True)
class NativeDifference:
    initial: Channel
    other: Channel
    difference: np.ndarray
    uncertainty: np.ndarray
    flags: np.ndarray
    region: np.ndarray

    @classmethod
    def read(cls, first, second, inside, outside, circular=False):
        delta = second.values - first.values
        if circular:
            delta = (delta + np.pi) % (2 * np.pi) - np.pi
        sigma = np.hypot(first.sigma, second.sigma)
        flags = first.flags | second.flags | outside
        return cls(first, second, delta, sigma, signal_flags(delta, flags), inside)

    @property
    def common(self):
        return self.flags == 0

    def attributable(self, threshold):
        return self.common & (np.abs(self.difference) > threshold)

    def support_comparison(self):
        a = self.initial.valid & self.region
        b = self.other.valid & self.region
        return {
            "first_only": int((a & ~b).sum()), "second_only": int((b & ~a).sum()),
            "both": int((a & b).sum()), "neither": int((self.region & ~a & ~b).sum()),
        }

    def table(self, threshold):
        smaller = self.common & (np.abs(self.difference) <= threshold)
        by_noise = self.common & np.isfinite(self.uncertainty) & (np.abs(self.difference) > 3 * self.uncertainty)
        return {
            "first": report_region(self.initial, self.region),
            "second": report_region(self.other, self.region),
            "support_comparison": self.support_comparison(),
            "difference_statistics": finite_stats(self.difference[self.common]),
            "absolute_difference_statistics": finite_stats(np.abs(self.difference[self.common])),
            "below_or_equal_to_declared_limit": int(smaller.sum()),
            "above_declared_limit": int(self.attributable(threshold).sum()),
            "exceeds_three_fit_noise_estimates": int(by_noise.sum()),
        }


def _same_direction(a, b):
    return abs((a - b + 90) % 180 - 90) < .001


def _compatible_return(a, b):
    if a.input_hash == b.input_hash or a.revision == b.revision:
        raise InputError("Choose a genuinely separate acquisition with a different revision.")
    if a.specimen_id != b.specimen_id:
        raise InputError("The two acquisitions must name the same registered specimen.")
    if a.grid != b.grid:
        raise InputError("A direct pixel return requires the same detector, datum, pitch and native grid.")
    if a.kind != b.kind:
        raise InputError("The acquisitions must use consistent recorded or synthetic provenance.")


def _repeat_pair(primary, secondary, options):
    marker = primary.capture.turn(options.get("turn_id"))
    options_id = options.get("return_turn_id")
    candidates = [turn for turn in secondary.capture.turns.values()
                  if _same_direction(turn.angle_deg, marker.angle_deg)
                  and abs(turn.sensitivity - marker.sensitivity) < .001
                  and turn.role == marker.role]
    if not candidates:
        raise InputError("The return contains no turn at the same direction, sensitivity and physical role.")
    other = candidates[0] if options_id is None else secondary.capture.turn(options_id)
    if other not in candidates:
        raise InputError("Choose a return turn matching physical direction, sensitivity and role.")
    return primary.pair(marker.id), secondary.pair(other.id)


def _sources(capture, pair):
    return list(capture.dark + pair.turn.empty + pair.turn.specimen)


def _delta_layers(difference, rule, limit):
    key = rule.key
    primary = Layer.build(f"delta-{key}", f"Return change · {rule.title}", rule.unit,
                          "diverging", difference.difference, difference.flags, (-limit, limit))
    exceeded = Layer.build(f"marked-{key}", f"Above limit · {rule.title}", "class",
                           "zones", difference.attributable(limit), difference.flags, (0, 1))
    return primary, exceeded


def _support_layer(difference, outside):
    a, b = difference.initial.valid, difference.other.valid
    indicated = a.astype(np.uint8) + b.astype(np.uint8) * 2
    return Layer.build("support-comparison", "Common and separate specimen support", "class",
                       "zones", indicated, outside, (0, 3))


def repeat_review(primary, returning, options):
    _compatible_return(primary.capture, returning)
    secondary = Study(returning, options)
    match_a, match_b = _repeat_pair(primary, secondary, options)
    original_a = optical_planes(primary, match_a)
    original_b = optical_planes(secondary, match_b)
    roi, inside, outside = _region(options, primary.capture.shape)
    out, summary = [], {}
    for rule in DELTA_RULES:
        limit = float_value(options.get(rule.options_name, rule.default),
                            f"{rule.title} return comparison limit", .001, 1.)
        baseline = getattr(original_a, rule.key)
        repeat = getattr(original_b, rule.key)
        data = NativeDifference.read(baseline, repeat, inside, outside, circular=rule.circular)
        summary[rule.key] = data.table(limit) | {"declared_limit": limit, "unit": rule.unit}
        out.extend(_delta_layers(data, rule, limit))
        if rule.key == "scatter":
            out.append(_support_layer(data, outside))
    report = {
        "roi": roi.as_list(), "fit": primary.settings.public(),
        "primary_turn": match_a.turn.public(), "return_turn": match_b.turn.public(),
        "common_native_datum": primary.capture.grid.public(), "channels": summary,
        "support_classes": {"0": "Neither", "1": "Primary only", "2": "Return only", "3": "Both"},
        "originals_used": _sources(primary.capture, match_a),
        "return_originals_used": _sources(returning, match_b),
    }
    return tuple(out), report


def _sensitivity_turns(study, options):
    first = study.capture.turn(options.get("turn_id"))
    compatible = [turn for turn in study.capture.turns.values()
                  if _same_direction(turn.angle_deg, first.angle_deg)
                  and abs(turn.sensitivity - first.sensitivity) > .001
                  and {turn.role, first.role} == {"fit", "sensitivity"}]
    if not compatible:
        raise InputError("The study has no second recorded sensitivity for the chosen physical direction.")
    alt = options.get("second_turn_id")
    second = compatible[0] if alt is None else study.capture.turn(alt)
    if second not in compatible:
        raise InputError("Choose a second recorded sensitivity at the same grating direction.")
    return tuple(sorted((first, second), key=lambda turn: turn.sensitivity))


def sensitivity_review(study, options):
    low, high = _sensitivity_turns(study, options)
    pair_low, pair_high = study.pair(low.id), study.pair(high.id)
    roi, inside, outside = _region(options, study.capture.shape)
    baseline = optical_planes(study, pair_low)
    comparison = optical_planes(study, pair_high)
    change = NativeDifference.read(baseline.scatter, comparison.scatter, inside, outside)
    threshold = float_value(options.get("limit", .1), "Visibility-loss sensitivity change threshold", .002, 1)
    slope = change.difference / (high.sensitivity - low.sensitivity)
    bright = NativeDifference.read(baseline.transmission, comparison.transmission, inside, outside)
    clouds = np.minimum(baseline.empty_visibility.values, comparison.empty_visibility.values)
    clouds_flags = baseline.empty_visibility.flags | comparison.empty_visibility.flags | outside
    layers = (
        Layer.build("sensitivity-contrast", "Measured change between recorded sensitivities", "−ln ratio",
                    "diverging", change.difference, change.flags, (-threshold, threshold)),
        Layer.build("sensitivity-secant", "Measured change per relative sensitivity interval", "−ln ratio / q",
                    "diverging", slope, change.flags, (-.9, .9)),
        Layer.build("sensitivity-transmission", "Transmission consistency between those turns", "fraction",
                    "diverging", bright.difference, bright.flags, (-.08, .08)),
        Layer.build("sensitivity-empty-floor", "Common empty-channel fringe visibility floor", "fraction",
                    "sequential", clouds, signal_flags(clouds, clouds_flags), (.02, .6)),
        _support_layer(change, outside),
    )
    report = change.table(threshold) | {
        "roi": roi.as_list(), "fit": study.settings.public(), "low_sensitivity_turn": low.public(),
        "high_sensitivity_turn": high.public(), "threshold": threshold,
        "common_direction_deg": low.angle_deg, "measured_sensitivity_interval": high.sensitivity - low.sensitivity,
        "transmission_comparison": bright.table(.03),
        "low_recorded_carrier": shared_carrier_statistics(study, pair_low, inside),
        "high_recorded_carrier": shared_carrier_statistics(study, pair_high, inside),
        "originals_used": list(study.capture.dark + low.empty + low.specimen + high.empty + high.specimen),
        "secant_definition": "Finite difference between the two recorded conditions. It does not extrapolate unrecorded turns.",
    }
    return layers, report


def _turn_of(capture, frame_id):
    return next((turn for turn in capture.turns.values() if frame_id in turn.empty + turn.specimen), None)


def _original_match(a, source, b, target):
    ca = _turn_of(a, source.spec.id)
    cb = _turn_of(b, target.spec.id)
    if ca is None or cb is None:
        if ca is not None or cb is not None:
            raise InputError("Compare covered originals only to separately covered originals.")
        return "covered"
    if source.spec.role != target.spec.role:
        raise InputError("The comparison originals must use the same physical role.")
    if (not _same_direction(ca.angle_deg, cb.angle_deg)
            or abs(ca.sensitivity - cb.sensitivity) > .001):
        raise InputError("Compare originals from matching directions and relative sensitivities.")
    return "illuminated"


def original_match(primary, secondary, options):
    _compatible_return(primary, secondary)
    first_default = primary.turn().empty[0]
    second_default = secondary.turn().empty[0]
    a = primary.frame(options.get("frame_id", first_default))
    b = secondary.frame(options.get("second_frame_id", second_default))
    role = _original_match(primary, a, secondary, b)
    roi, inside, outside = _region(options, primary.shape)
    valid = a.present & b.present & inside
    diff = b.raw.astype(float) - a.raw
    flags = outside.copy()
    mark(flags, ~(a.present & b.present), Reason.PARTNER_MISSING)
    limit = float_value(options.get("adudelta_limit", 640), "Native original difference scale", 1, 20000)
    layers = (
        Layer.build("original-delta", "Raw return counts minus primary counts", "ADU",
                    "diverging", diff, flags, (-limit, limit)),
        Layer.build("original-coverage", "Independent raw mask overlap", "class", "zones",
                    a.present.astype(np.uint8) + 2 * b.present.astype(np.uint8), outside, (0, 3)),
    )
    info = {"roi": roi.as_list(), "role": role, "primary": a.spec.public(), "return": b.spec.public(),
            "difference_statistics": finite_stats(diff[valid]), "common_raw_pixels": int(valid.sum()),
            "primary_only_pixels": int((inside & a.present & ~b.present).sum()),
            "return_only_pixels": int((inside & b.present & ~a.present).sum()),
            "note": "These are the uncalibrated detector counts at the individually recorded phase positions."}
    return layers, info
