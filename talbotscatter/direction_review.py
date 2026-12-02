"""Audit whether a fitted directional attenuation field changes under recorded repeats."""

from dataclasses import dataclass

import numpy as np

from .channels import optical_planes
from .layers import Layer, Reason, finite_stats, mark
from .native import InputError, float_value
from .tensor import _region, _turn_choices, model


@dataclass(frozen=True)
class DirectionTrial:
    omitted: object
    field: object
    prediction: np.ndarray
    observed: np.ndarray
    flags: np.ndarray

    @property
    def difference(self):
        return self.observed - self.prediction

    @property
    def valid(self):
        return self.flags == 0


def _omit_one(study, options, retained, excluded):
    uses = [turn.id for turn in retained if turn.id != excluded.id]
    tested = model(study, options | {"turn_ids": uses})
    held = optical_planes(study, study.pair(excluded.id)).scatter
    expected = tested.prediction(excluded.angle_deg)
    flags = held.flags | tested.flags
    return DirectionTrial(excluded, tested, expected, held.values, flags)


def _direction_difference(first, second):
    return (first - second + 90) % 180 - 90


def _raster_aggregates(trials, full, shape, fixed, angle_minimum):
    valid = np.stack([item.valid for item in trials])
    errors = np.stack([item.difference for item in trials])
    counts = valid.sum(axis=0)
    direction_shifts = np.stack([_direction_difference(item.field.axes_deg, full.axes_deg) for item in trials])
    angle_support = valid & (full.flags == 0) & fixed
    angle_support &= np.stack([item.field.strength > angle_minimum for item in trials])
    use_shifts = np.where(angle_support, abs(direction_shifts), -np.inf)
    max_shift = np.max(use_shifts, axis=0)
    angle_error = np.where(np.isfinite(max_shift), max_shift, np.nan)
    signed_error = np.where(valid, errors, 0)
    highest = np.argmax(np.where(valid, abs(errors), -np.inf), axis=0)
    signed = np.take_along_axis(signed_error, highest[None, ...], axis=0)[0]
    precision = np.divide(np.sum(np.square(signed_error), axis=0), counts,
                          out=np.full(shape, np.nan), where=counts > 0)
    return counts, angle_error, highest + 1, signed, np.sqrt(precision)


def _missing_reasons(item, area):
    flags = item.flags[area]
    return {str(int(bit)): int(np.count_nonzero(flags & int(bit))) for bit in Reason if np.any(flags & int(bit))}


def _trial_report(item, original, area, limit, angle_minimum):
    both = item.valid & area
    data = item.difference[both]
    common_axis = both & (original.flags == 0) & (item.field.strength > angle_minimum) & (original.strength > angle_minimum)
    axis_error = _direction_difference(item.field.axes_deg, original.axes_deg)
    return {"omitted_turn": item.omitted.public(), "trained_turns": [turn.public() for turn in item.field.turns],
            "retained_pixels": int(both.sum()), "held_signed_error": finite_stats(data),
            "held_absolute_error": finite_stats(np.abs(data)),
            "above_declared_difference": int(np.count_nonzero(np.abs(data) > limit)),
            "directional_axis_change_deg": finite_stats(abs(axis_error[common_axis])),
            "unavailable_reasons": _missing_reasons(item, area)}


def _review_layers(counts, rotation, highest, signed, rms, outside, limit, available):
    exceptions = outside.copy()
    mark(exceptions, counts == 0, Reason.PARTNER_MISSING)
    angular = outside.copy()
    mark(angular, ~np.isfinite(rotation), Reason.UNRESOLVED_SIGNAL)
    selected = outside.copy()
    mark(selected, counts == 0, Reason.PARTNER_MISSING)
    layers = (
        Layer.build("held-direction-error", "Largest held direction signed error", "−ln ratio",
                    "diverging", signed, exceptions, (-limit, limit)),
        Layer.build("held-direction-rms", "RMS error across held recorded directions", "−ln ratio",
                    "magnitude", rms, exceptions, (0, limit)),
        Layer.build("held-direction-turn", "Turn with largest supported held error", "ordinal",
                    "zones", highest, selected, (1, max(2, available))),
        Layer.build("held-direction-count", "Recorded directions independently compared", "turns",
                    "sequential", counts, outside, (0, available)),
        Layer.build("held-axis-rotation", "Largest principal axis change with one recorded turn held",
                    "deg · axial", "magnitude", rotation, angular, (0, 60)),
    )
    return layers


def direction_influence(study, options):
    capture = study.capture
    turns = _turn_choices(study, options)
    if len(turns) < 4:
        raise InputError("At least four recorded fitting turns are required for directional influence.")
    entire = model(study, options)
    phase_threshold = float_value(options.get("direction_limit", .07), "Held attenuation difference", .003, .8)
    axis_minimum = float_value(options.get("axis_minimum", .13), "Minimum resolvable principal anisotropy", .02, .95)
    trials, skipped = [], []
    for omitted in turns:
        try:
            trials.append(_omit_one(study, options, turns, omitted))
        except InputError as exc:
            skipped.append({"turn": omitted.id, "why": str(exc)})
    if not trials:
        raise InputError("No retained three-or-more-turn subset spans the directional model.")
    box, area, flags = _region(options, capture.shape)
    counts, rotation, highest, signed, residual = _raster_aggregates(
        trials, entire, capture.shape, entire.strength > axis_minimum, axis_minimum)
    outputs = _review_layers(counts, rotation, highest, signed, residual, flags, phase_threshold, len(trials))
    names = list(capture.dark)
    for one in turns:
        names.extend(one.specimen + one.empty)
    full_difference = (counts == len(trials)) & area
    supported_rotation = np.isfinite(rotation) & area
    report = {
        "roi": box.as_list(), "fit": study.settings.public(),
        "recorded_turns": [turn.public() for turn in turns], "skipped_subsets": skipped,
        "tested_turns": [_trial_report(item, entire, area, phase_threshold, axis_minimum) for item in trials],
        "support_counts": {str(i): int((area & (counts == i)).sum()) for i in range(len(trials) + 1)},
        "all_tested_directions_supported_pixels": int(full_difference.sum()),
        "directional_axis_supported_pixels": int(supported_rotation.sum()),
        "axis_minimum_anisotropy": axis_minimum, "held_difference_limit": phase_threshold,
        "originals_used": names,
    }
    return outputs, report
