"""Independent native phase folds diagnose non-sinusoidal controls and samples."""

from dataclasses import dataclass

import numpy as np

from .channels import divide
from .fringe import _by_step_support, phase_design, signal_flags, standardized_phasor
from .geometry import Box, physical_point
from .layers import Layer, Reason, finite_stats, mark
from .native import InputError, float_value, points

ORDER_TWO_MINIMUM = 6
FOLD_CONDITION_LIMIT = 45


def second_order_design(angles):
    return np.column_stack((phase_design(angles), np.cos(2 * angles), np.sin(2 * angles)))


@dataclass(frozen=True)
class NativeStack:
    frames: tuple
    angles: np.ndarray
    values: np.ndarray
    supported: np.ndarray

    @classmethod
    def recorded(cls, study, frame_ids):
        frames = tuple(study.capture.frame(key) for key in frame_ids)
        corrected = [study.detector.correct(frame) for frame in frames]
        return cls(frames, np.asarray([frame.spec.phase_rad for frame in frames]),
                   np.stack([item.values for item in corrected]), np.stack([item.valid for item in corrected]))

    @property
    def shape(self):
        return self.values.shape[1:]

    def record(self):
        return [frame.spec.public() for frame in self.frames]


@dataclass(frozen=True)
class HarmonicModel:
    coefficient: np.ndarray
    count: np.ndarray
    ratio: np.ndarray
    difference: np.ndarray
    first_fit: np.ndarray
    second_fit: np.ndarray
    condition: np.ndarray
    support: np.ndarray

    @property
    def baseline(self):
        return self.coefficient[0]

    @property
    def first_visibility(self):
        return divide(abs(standardized_phasor(self.coefficient)), self.baseline)


def _fit_second_order(stack):
    observations = stack.values.reshape(len(stack.frames), -1)
    full_design = second_order_design(stack.angles)
    size = observations.shape[1]
    coeffs = np.full((5, size), np.nan)
    rms_first = np.full(size, np.nan)
    rms_second = np.full(size, np.nan)
    cond = np.full(size, np.nan)
    for keep, cells in _by_step_support(stack.supported):
        if len(keep) < ORDER_TWO_MINIMUM:
            continue
        design = full_design[keep]
        condition = np.linalg.cond(design)
        cond[cells] = condition
        if condition > FOLD_CONDITION_LIMIT:
            continue
        original = observations[np.ix_(keep, cells)]
        two = np.linalg.pinv(design) @ original
        first = design[:, :3]
        one = np.linalg.pinv(first) @ original
        coeffs[:, cells] = two
        rms_first[cells] = np.sqrt(np.mean(np.square(first @ one - original), axis=0))
        rms_second[cells] = np.sqrt(np.mean(np.square(design @ two - original), axis=0))
    shape = stack.shape
    raster = coeffs.reshape((5,) + shape)
    mean = raster[0]
    harmonic_amplitude = np.hypot(raster[3], raster[4])
    second_ratio = divide(harmonic_amplitude, mean)
    first_error = divide(rms_first.reshape(shape), mean)
    second_error = divide(rms_second.reshape(shape), mean)
    return HarmonicModel(raster, stack.supported.sum(axis=0), second_ratio, first_error - second_error,
                         first_error, second_error, cond.reshape(shape), np.isfinite(second_ratio) & (mean > 0))


@dataclass(frozen=True)
class Fold:
    test_frames: tuple
    fit_frames: tuple
    fractional_error: np.ndarray
    valid: np.ndarray
    count: np.ndarray


def _holdout(stack, first_indices, test_indices):
    design = phase_design(stack.angles)
    fit_design = design[first_indices]
    shape = stack.shape
    if np.linalg.cond(fit_design) > FOLD_CONDITION_LIMIT:
        raise InputError("Neither interleaved phase subset spans a first-harmonic control.")
    trained = np.all(stack.supported[first_indices], axis=0)
    expected = np.linalg.pinv(fit_design) @ np.nan_to_num(stack.values[first_indices].reshape(len(first_indices), -1))
    mean = expected[0].reshape(shape)
    predicted = (design[test_indices] @ expected).reshape((len(test_indices),) + shape)
    available = stack.supported[test_indices] & trained
    count = available.sum(axis=0)
    errors = np.where(available, stack.values[test_indices] - predicted, 0)
    rms = np.sqrt(np.divide(np.sum(np.square(errors), axis=0), count,
                           out=np.full(shape, np.nan), where=count > 0))
    fractional = divide(rms, mean)
    valid = (mean > 0) & (count > 1) & np.isfinite(fractional)
    return Fold(tuple(stack.frames[i].spec.id for i in test_indices),
                tuple(stack.frames[i].spec.id for i in first_indices), fractional, valid, count)


def _two_folds(stack):
    if len(stack.frames) < 8:
        raise InputError("The phase fold audit needs at least eight separate frames in each physical series.")
    steps = np.argsort(stack.angles % (2 * np.pi))
    return (_holdout(stack, steps[::2], steps[1::2]),
            _holdout(stack, steps[1::2], steps[::2]))


def _roi_flags(capture, options):
    box = Box.parse(options.get("roi"), capture.shape)
    area = box.mask(capture.shape)
    flags = np.zeros(capture.shape, dtype=np.uint16)
    mark(flags, ~area, Reason.OUTSIDE_REGION)
    return box, area, flags


def _fits_report(model, mask):
    return {"first_harmonic_visibility": finite_stats(model.first_visibility[mask]),
            "second_harmonic_visibility": finite_stats(model.ratio[mask]),
            "relative_first_harmonic_rms": finite_stats(model.first_fit[mask]),
            "relative_second_harmonic_rms": finite_stats(model.second_fit[mask]),
            "improvement_inside_fitted_originals": finite_stats(model.difference[mask]),
            "native_condition_number": finite_stats(model.condition[mask]),
            "original_phase_count": finite_stats(model.count[mask])}


def _fold_report(folds, area, marker):
    rows = []
    for fold in folds:
        keep = fold.valid & area
        rough = keep & (fold.fractional_error >= marker)
        rows.append({"trained_on_frames": list(fold.fit_frames), "predicts_other_frames": list(fold.test_frames),
                     "independently_checked_pixels": int(keep.sum()),
                     "outside_limit_pixels": int(rough.sum()),
                     "relative_residual": finite_stats(fold.fractional_error[keep]),
                     "held_frame_count": finite_stats(fold.count[keep])})
    return rows


def _independent_layer(radius, label, confidence, flags, threshold):
    return Layer.build(radius, label, "fraction", "magnitude", confidence, flags, (0, threshold))


def _raster_sources(sample, empty, sample_folds, empty_folds, base, threshold):
    sample_fit_flags = base.copy()
    mark(sample_fit_flags, ~sample.support, Reason.POOR_PHASE_SPAN)
    empty_fit_flags = base.copy()
    mark(empty_fit_flags, ~empty.support, Reason.POOR_PHASE_SPAN)
    both_flags = sample_fit_flags | empty_fit_flags
    sample_cv = np.maximum(*(item.fractional_error for item in sample_folds))
    empty_cv = np.maximum(*(item.fractional_error for item in empty_folds))
    sample_cv_flags = signal_flags(sample_cv, base)
    empty_cv_flags = signal_flags(empty_cv, base)
    mark(sample_cv_flags, ~(sample_folds[0].valid & sample_folds[1].valid), Reason.INCOMPLETE_REPEAT)
    mark(empty_cv_flags, ~(empty_folds[0].valid & empty_folds[1].valid), Reason.INCOMPLETE_REPEAT)
    sample_extra = sample.ratio - empty.ratio
    cv_extra = sample_cv - empty_cv
    return (
        _independent_layer("specimen-second-harmonic", "Specimen second-harmonic visibility",
                           sample.ratio, sample_fit_flags, threshold),
        _independent_layer("empty-second-harmonic", "Empty second-harmonic visibility",
                           empty.ratio, empty_fit_flags, threshold),
        Layer.build("harmonic-difference", "Specimen minus empty second-harmonic visibility",
                    "fraction", "diverging", sample_extra, both_flags, (-threshold, threshold)),
        _independent_layer("held-specimen-fringe", "Independent specimen phase prediction error",
                           sample_cv, sample_cv_flags, threshold),
        _independent_layer("held-empty-fringe", "Independent empty phase prediction error",
                           empty_cv, empty_cv_flags, threshold),
        Layer.build("held-extra-error", "Specimen minus empty prediction error",
                    "fraction", "diverging", cv_extra, sample_cv_flags | empty_cv_flags, (-threshold, threshold)),
    )


def harmonic_audit(study, options):
    capture = study.capture
    turn = capture.turn(options.get("turn_id"))
    original = NativeStack.recorded(study, turn.specimen)
    reference = NativeStack.recorded(study, turn.empty)
    sample = _fit_second_order(original)
    empty = _fit_second_order(reference)
    sample_folds, empty_folds = _two_folds(original), _two_folds(reference)
    box, area, region = _roi_flags(capture, options)
    marker = float_value(options.get("harmonic_marker", .008), "Second-harmonic or held-error scale", .0005, .18)
    col, row = points(options.get("point", [capture.grid.width // 2, capture.grid.height // 2]), capture.shape)
    layers = _raster_sources(sample, empty, sample_folds, empty_folds, region, marker)
    sample_support = area & sample.support
    empty_support = area & empty.support
    report = {
        "turn": turn.public(), "roi": box.as_list(), "marker": marker,
        "sample": _fits_report(sample, sample_support), "empty": _fits_report(empty, empty_support),
        "sample_phase_folds": _fold_report(sample_folds, area, marker),
        "empty_phase_folds": _fold_report(empty_folds, area, marker),
        "sample_steps": original.record(), "empty_steps": reference.record(),
        "point": {"column": col, "row": row} | physical_point(capture, col, row),
        "point_values": {layer.identity: layer.point(col, row) for layer in layers},
        "originals_used": list(capture.dark + turn.specimen + turn.empty),
        "independent_check": "The second harmonic uses the full series. Interleaved held-out originals separately check the first harmonic.",
    }
    return layers, report
