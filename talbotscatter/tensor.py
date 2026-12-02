"""Native-plane directional attenuation and separate angular validation."""

from dataclasses import dataclass

import numpy as np

from .channels import optical_planes
from .fringe import signal_flags
from .geometry import Box
from .layers import Layer, Reason, finite_stats, mark
from .native import InputError, float_value, rows_value

MAX_CONDITION = 25
MODEL_NEGATIVE_LIMIT = -.035
MIN_WEIGHT_SIGMA = .003
TENSOR_FIELDS = ("scatter_xx", "scatter_xy", "scatter_yy")


def design_row(angle):
    radians = np.deg2rad(angle)
    x, y = np.cos(radians), np.sin(radians)
    return np.stack((x * x, 2 * x * y, y * y), axis=-1)


@dataclass(frozen=True)
class Tensor:
    coefficients: np.ndarray
    flags: np.ndarray
    condition: np.ndarray
    support: np.ndarray
    model_error: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    axes_deg: np.ndarray
    turns: tuple

    def prediction(self, angle):
        return np.einsum("c,chw->hw", design_row(angle), self.coefficients)

    @property
    def strength(self):
        top = np.maximum(self.upper, 0.0)
        bottom = np.maximum(self.lower, 0.0)
        trace = top + bottom
        values = np.full(trace.shape, np.nan)
        return np.divide(top - bottom, trace, out=values, where=trace > .015)


def _turn_choices(study, options):
    capture = study.capture
    ids = options.get("turn_ids")
    if ids is None:
        defaults = [item for item in capture.turns.values() if item.role == "fit"]
        if not defaults:
            raise InputError("This study has no declared directional fitting turns.")
        reference = defaults[0].sensitivity
        return tuple(item for item in defaults if abs(item.sensitivity - reference) < .001)
    values = rows_value(ids, "Directional fit turns", 3, 10)
    turns = tuple(capture.turn(key) for key in values)
    if any(item.role != "fit" for item in turns):
        raise InputError("Use fit turns for the model. Independent angular witnesses stay outside it.")
    if len({turn.id for turn in turns}) != len(turns):
        raise InputError("Each directional original can enter the fit once.")
    return turns


def _check_plan(turns):
    if len(turns) < 3:
        raise InputError("Directional attenuation needs at least three independent fit turns.")
    if any(abs(turn.sensitivity - turns[0].sensitivity) > .001 for turn in turns):
        raise InputError("Fit physical directions at a consistent sensitivity.")
    design = design_row(np.array([turn.angle_deg for turn in turns]))
    if np.linalg.cond(design) > MAX_CONDITION:
        raise InputError("Recorded directions do not support the directional attenuation model.")
    return design


def _solve_local(design, values, sigma, valid):
    pixels, n = len(values), len(design)
    observed = np.where(valid, values, 0.0)
    weight = np.where(valid, 1 / np.maximum(sigma, MIN_WEIGHT_SIGMA), 0.0)
    scaled = weight[:, :, None] * design[None, :, :]
    _, singular, right = np.linalg.svd(scaled, full_matrices=False)
    reasonable = singular[:, -1] > 1e-9
    conditions = np.divide(singular[:, 0], singular[:, -1], out=np.full(pixels, np.inf), where=reasonable)
    okay = (conditions < MAX_CONDITION) & (np.count_nonzero(valid, axis=1) > 2)
    answer = np.full((pixels, 3), np.nan)
    errors = np.full(pixels, np.nan)
    if np.any(okay):
        normals_rhs = np.einsum("pfc,pf->pc", scaled[okay], weight[okay] * observed[okay])
        right = right[okay]
        rotated = np.einsum("pic,pc->pi", right, normals_rhs)
        answer[okay] = np.einsum("pic,pi->pc", right, rotated / np.square(singular[okay]))
        residuals = (answer[okay] @ design.T - observed[okay]) * valid[okay]
        errors[okay] = np.sqrt(np.sum(np.square(residuals), axis=1) / np.count_nonzero(valid[okay], axis=1))
    return answer, errors, conditions, okay


def model(study, options):
    turns = _turn_choices(study, options)
    design = _check_plan(turns)
    measurements = [optical_planes(study, study.pair(turn.id)).scatter for turn in turns]
    shape = study.capture.shape
    rows = np.stack([item.values.ravel() for item in measurements], axis=1)
    deviations = np.stack([item.sigma.ravel() for item in measurements], axis=1)
    support = np.stack([item.valid.ravel() & np.isfinite(item.sigma.ravel()) for item in measurements], axis=1)
    support_count = support.sum(axis=1).reshape(shape)
    coeffs, errors, condition, okay = _solve_local(design, rows, deviations, support)
    coefficients = coeffs.T.reshape((3,) + shape)
    xx, xy, yy = coefficients
    half_trace = (xx + yy) * .5
    radius = np.hypot((xx - yy) * .5, xy)
    lower = half_trace - radius
    upper = half_trace + radius
    axis = (np.rad2deg(np.arctan2(2 * xy, xx - yy)) * .5) % 180
    flags = np.zeros(shape, dtype=np.uint16)
    mark(flags, support_count < 3, Reason.PARTNER_MISSING)
    mark(flags, (support_count >= 3) & ~okay.reshape(shape), Reason.UNRESOLVED_SIGNAL)
    mark(flags, lower < MODEL_NEGATIVE_LIMIT, Reason.PHYSICAL_RANGE)
    return Tensor(coefficients, flags, condition.reshape(shape), support_count, errors.reshape(shape),
                  lower, upper, axis, turns)


def _region(options, shape):
    roi = Box.parse(options.get("roi"), shape)
    inside = roi.mask(shape)
    flags = np.zeros(shape, dtype=np.uint16)
    mark(flags, ~inside, Reason.OUTSIDE_REGION)
    return roi, inside, flags


def _data_report(study, tensor, box, retained):
    ids = list(study.capture.dark)
    for turn in tensor.turns:
        ids.extend(turn.empty + turn.specimen)
    return {
        "roi": box.as_list(), "fit": study.settings.public(),
        "fit_turns": [turn.public() for turn in tensor.turns],
        "originals_used": ids, "supported_pixels": int(retained.sum()),
        "maximum_condition_number": MAX_CONDITION,
        "near_zero_negative_eigenvalue_tolerance": MODEL_NEGATIVE_LIMIT,
        "formula": "d(θ) = cos²(θ)Qxx + 2 cos(θ)sin(θ)Qxy + sin²(θ)Qyy",
    }


def tensor_review(study, options):
    tensor = model(study, options)
    box, inside, region = _region(options, study.capture.shape)
    flags = tensor.flags | region
    limited = signal_flags(tensor.condition, region)
    layers = (
        Layer.build("scatter-xx", "Directional attenuation along native X", "−ln ratio", "magnitude",
                    tensor.coefficients[0], flags, (0, 1.25)),
        Layer.build("scatter-xy", "Signed directional cross coefficient", "−ln ratio", "diverging",
                    tensor.coefficients[1], flags, (-.5, .5)),
        Layer.build("scatter-yy", "Directional attenuation along native Y", "−ln ratio", "magnitude",
                    tensor.coefficients[2], flags, (0, 1.25)),
        Layer.build("direction-count", "Retained independent directions", "turns", "sequential",
                    tensor.support, region, (0, len(tensor.turns))),
        Layer.build("direction-conditioning", "Angular fit condition number", "ratio", "magnitude",
                    tensor.condition, limited, (1, MAX_CONDITION)),
        Layer.build("direction-fit-error", "RMS directional model error", "−ln ratio", "magnitude",
                    tensor.model_error, flags, (0, .08)),
    )
    report = _data_report(study, tensor, box, flags == 0)
    report["fit_error_statistics"] = finite_stats(tensor.model_error[(tensor.flags == 0) & inside])
    return layers, report


def angular_witness(study, options):
    tensor = model(study, options)
    capture = study.capture
    identity = options.get("witness_turn_id")
    candidates = [turn for turn in capture.turns.values()
                  if turn.role == "witness" and abs(turn.sensitivity - tensor.turns[0].sensitivity) < .001]
    if identity is None and not candidates:
        raise InputError("No independent angular turn is declared at the fitted sensitivity.")
    turn = candidates[0] if identity is None else capture.turn(identity)
    if turn not in candidates or turn in tensor.turns:
        raise InputError("Select an independent directional witness at the fitted sensitivity.")
    measured = optical_planes(study, study.pair(turn.id)).scatter
    prediction = tensor.prediction(turn.angle_deg)
    delta = measured.values - prediction
    box, inside, region = _region(options, capture.shape)
    flags = measured.flags | tensor.flags | region
    threshold = float_value(options.get("limit", .045), "Angular validation difference", .004, .5)
    exceeded = abs(delta) > threshold
    layers = (
        Layer.build("witness-difference", "Independent turn minus directional prediction", "−ln ratio",
                    "diverging", delta, flags, (-threshold, threshold)),
        Layer.build("withheld-measurement", "Measured attenuation from independent turn", "−ln ratio",
                    "magnitude", measured.values, measured.flags | region, (0, 1.1)),
        Layer.build("witness-prediction", "Prediction before independent turn", "−ln ratio",
                    "magnitude", prediction, tensor.flags | region, (0, 1.1)),
        Layer.build("outside-limit", "Independent directional difference exceeds limit", "class",
                    "zones", exceeded, flags, (0, 1)),
    )
    report = _data_report(study, tensor, box, flags == 0)
    report.update(witness_turn=turn.public(), witness_limit=threshold,
                  witness_error=finite_stats(delta[flags == 0]),
                  marked_pixels=int(np.count_nonzero(exceeded & (flags == 0))),
                  independently_measured_pixels=int(np.count_nonzero(measured.valid & inside)))
    report["originals_used"] += list(turn.empty + turn.specimen)
    return layers, report
