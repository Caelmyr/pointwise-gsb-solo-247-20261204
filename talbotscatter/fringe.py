"""Fit the recorded nonuniform phase positions without spatially filling masks."""

from dataclasses import dataclass

import numpy as np

from .detector import Detector
from .geometry import Box, physical_point
from .layers import Layer, Reason, explain, finite_stats, mark
from .native import float_value, points

CONDITION_LIMIT = 35
MIN_RETAINED = 4
TWO_PI = 2.0 * np.pi


def phase_design(phase):
    return np.column_stack((np.ones(len(phase)), np.cos(phase), np.sin(phase)))


def standardized_phasor(beta):
    return beta[1] - 1j * beta[2]


@dataclass(frozen=True)
class FitOptions:
    minimum_steps: int
    max_residual: float
    small_visibility: float

    @classmethod
    def from_options(cls, options):
        from .native import int_value
        return cls(
            int_value(options.get("minimum_steps", 5), "Retained phase count", 4, 10),
            float_value(options.get("residual_limit", .018), "Relative fringe residual limit", .002, .2),
            float_value(options.get("visibility_floor", .025), "Resolved relative visibility floor", .002, .3),
        )

    def public(self):
        return {"minimum_steps": self.minimum_steps, "residual_limit": self.max_residual,
                "visibility_floor": self.small_visibility}


@dataclass(frozen=True)
class FringeFit:
    beta: np.ndarray
    amplitude: np.ndarray
    phase: np.ndarray
    visibility: np.ndarray
    rms: np.ndarray
    fractional_rms: np.ndarray
    count: np.ndarray
    condition: np.ndarray
    mean_sigma: np.ndarray
    vis_sigma: np.ndarray
    phase_sigma: np.ndarray
    flags: np.ndarray
    frames: tuple

    @property
    def mean(self):
        return self.beta[0]

    @property
    def phasor(self):
        return standardized_phasor(self.beta)

    @property
    def valid(self):
        return self.flags == 0


def _by_step_support(valid):
    count, height, width = valid.shape
    encoding = (np.uint16(1) << np.arange(count, dtype=np.uint16))[:, None, None]
    ids = np.sum(valid.astype(np.uint16) * encoding, axis=0).reshape(-1)
    ordered = np.argsort(ids, kind="stable")
    groups, starts = np.unique(ids[ordered], return_index=True)
    chunks = np.split(ordered, starts[1:])
    for group, cells in zip(groups, chunks):
        if len(cells):
            steps = np.flatnonzero((group >> np.arange(count, dtype=np.uint16)) & 1)
            yield steps, cells


def _coefficients(design, samples, sigma, available, options):
    steps, height, width = samples.shape
    size = height * width
    rows = samples.reshape(steps, size)
    variance = np.square(sigma.reshape(steps, size))
    beta = np.full((3, size), np.nan)
    rms = np.full(size, np.nan)
    condition = np.full(size, np.nan)
    covariance = np.full((3, 3, size), np.nan)
    for keep, pixels in _by_step_support(available):
        if len(keep) < max(options.minimum_steps, MIN_RETAINED):
            continue
        local = design[keep]
        cond = np.linalg.cond(local)
        condition[pixels] = cond
        if not np.isfinite(cond) or cond > CONDITION_LIMIT:
            continue
        inverse = np.linalg.pinv(local)
        inputs = rows[np.ix_(keep, pixels)]
        coefficients = inverse @ inputs
        residuals = inputs - local @ coefficients
        beta[:, pixels] = coefficients
        rms[pixels] = np.sqrt(np.mean(np.square(residuals), axis=0))
        read_variance = variance[np.ix_(keep, pixels)]
        model_variance = np.sum(np.square(residuals), axis=0) / max(1, len(keep) - 3)
        covariance[:, :, pixels] = np.einsum(
            "is,js,sp->ijp", inverse, inverse, np.maximum(read_variance, model_variance))
    shape = (height, width)
    return beta.reshape((3,) + shape), rms.reshape(shape), condition.reshape(shape), covariance.reshape((3, 3) + shape)


def _quotient(numerator, denominator):
    result = np.full_like(numerator, np.nan, dtype=float)
    return np.divide(numerator, denominator, out=result,
                     where=np.isfinite(denominator) & (np.abs(denominator) > 1e-10))


def _covariance_products(beta, amplitude, visibility, covariance):
    mean, cosine, sine = beta
    amplitude_squared = np.square(amplitude)
    gradients_v = np.stack((
        _quotient(-visibility, mean),
        _quotient(cosine, mean * amplitude),
        _quotient(sine, mean * amplitude),
    ))
    gradients_p = np.stack((
        np.zeros(mean.shape),
        _quotient(sine, amplitude_squared),
        _quotient(-cosine, amplitude_squared),
    ))
    variance_vis = np.einsum("ihw,ijhw,jhw->hw", gradients_v, covariance, gradients_v)
    variance_phase = np.einsum("ihw,ijhw,jhw->hw", gradients_p, covariance, gradients_p)
    return (np.sqrt(np.maximum(covariance[0, 0], 0)), np.sqrt(np.maximum(variance_vis, 0)),
            np.sqrt(np.maximum(variance_phase, 0)))


def fit(capture, detector, frame_ids, options):
    frames = tuple(capture.frame(key) for key in frame_ids)
    readings = [detector.correct(frame) for frame in frames]
    samples = np.stack([reading.values for reading in readings])
    available = np.stack([reading.valid for reading in readings])
    uncertainties = np.stack([np.hypot(reading.dark.sigma, capture.camera.noise_adu) for reading in readings])
    design = phase_design(np.asarray([frame.spec.phase_rad for frame in frames]))
    beta, rms, condition, covariance = _coefficients(design, samples, uncertainties, available, options)
    mean = beta[0]
    z = standardized_phasor(beta)
    amplitude = abs(z)
    phase = np.angle(z)
    visibility = _quotient(amplitude, mean)
    fractional_rms = _quotient(rms, mean)
    mean_sigma, vis_sigma, phase_sigma = _covariance_products(beta, amplitude, visibility, covariance)
    count = available.sum(axis=0)
    flags = np.zeros(capture.shape, dtype=np.uint16)
    mark(flags, count < options.minimum_steps, Reason.MISSING_FRAME)
    mark(flags, (count >= options.minimum_steps) & (~np.isfinite(condition) | (condition > CONDITION_LIMIT)),
         Reason.POOR_PHASE_SPAN)
    mark(flags, (flags == 0) & ((~np.isfinite(mean)) | (mean <= capture.camera.noise_adu)), Reason.LOW_EMPTY_SIGNAL)
    mark(flags, (flags == 0) & (fractional_rms > options.max_residual), Reason.HIGH_FIT_RESIDUAL)
    mark(flags, (flags == 0) & (visibility > 1.02), Reason.PHYSICAL_RANGE)
    return FringeFit(beta, amplitude, phase, visibility, rms, fractional_rms, count, condition,
                     mean_sigma, vis_sigma, phase_sigma, flags, frames)


@dataclass(frozen=True)
class FringePair:
    turn: object
    empty_fit: FringeFit
    sample_fit: FringeFit


class Study:
    def __init__(self, capture, options):
        self.capture = capture
        self.settings = FitOptions.from_options(options)
        self.detector = Detector(capture)
        self.pairs = {}

    def pair(self, turn_id=None):
        turn = self.capture.turn(turn_id)
        if turn.id not in self.pairs:
            self.pairs[turn.id] = FringePair(
                turn, fit(self.capture, self.detector, turn.empty, self.settings),
                fit(self.capture, self.detector, turn.specimen, self.settings),
            )
        return self.pairs[turn.id]


def signal_flags(data, flags):
    result = flags.copy()
    mark(result, ~np.isfinite(data), Reason.UNRESOLVED_SIGNAL)
    return result


def _plain(value):
    return float(value) if np.isfinite(value) else None


def _point_record(detector, result, column, row):
    coefficients = result.beta[:, row, column]
    rows = []
    for frame in result.frames:
        raw = frame.observation(column, row)
        phase = frame.spec.phase_rad
        rec = detector.point(frame, column, row)
        design = np.array((1, np.cos(phase), np.sin(phase)))
        predicted = _plain(design @ coefficients)
        residual = None
        if predicted is not None and rec["value_adu"] is not None:
            residual = rec["value_adu"] - predicted
        rec.update(raw, phase_rad=phase, seconds=frame.spec.seconds, predicted_adu=predicted,
                   residual_adu=residual, reasons=explain(rec["native_flags"]))
        rows.append(rec)
    reasons = explain(int(result.flags[row, column]))
    return {"mean_adu": _plain(result.mean[row, column]), "visibility": _plain(result.visibility[row, column]),
            "phase_rad": _plain(result.phase[row, column]), "residual_rms_adu": _plain(result.rms[row, column]),
            "retained_count": int(result.count[row, column]), "fit_reasons": reasons, "steps": rows}


def fit_trace(study, options):
    capture = study.capture
    width, height = capture.grid.width, capture.grid.height
    col, row = points(options.get("point", [width // 2, height // 2]), capture.shape)
    fringe = study.pair(options.get("turn_id"))
    roi = Box.parse(options.get("roi"), capture.shape)
    outside = np.zeros(capture.shape, dtype=np.uint16)
    mark(outside, ~roi.mask(capture.shape), Reason.OUTSIDE_REGION)
    empty, sample = fringe.empty_fit, fringe.sample_fit
    layers = (
        Layer.build("specimen-fit-error", "Specimen relative fit error", "fraction",
                    "magnitude", sample.fractional_rms, signal_flags(sample.fractional_rms, outside),
                    (0, study.settings.max_residual)),
        Layer.build("empty-fit-error", "Empty relative fit error", "fraction",
                    "magnitude", empty.fractional_rms, signal_flags(empty.fractional_rms, outside),
                    (0, study.settings.max_residual)),
        Layer.build("retained-sample", "Retained specimen phases", "frames", "sequential",
                    sample.count, outside, (0, len(sample.frames))),
    )
    report = {"turn": fringe.turn.public(), "fit": study.settings.public(), "roi": roi.as_list(),
              "point": {"column": col, "row": row} | physical_point(capture, col, row),
              "specimen": _point_record(study.detector, sample, col, row),
              "empty": _point_record(study.detector, empty, col, row),
              "empty_retained": finite_stats(empty.count[roi.slices()].astype(float).ravel()),
              "specimen_retained": finite_stats(sample.count[roi.slices()].astype(float).ravel()),
              "originals_used": list(capture.dark + fringe.turn.empty + fringe.turn.specimen)}
    return layers, report
