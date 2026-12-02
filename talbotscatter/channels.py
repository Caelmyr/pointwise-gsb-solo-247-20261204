"""Transmission, wrapped differential phase and attenuation of relative visibility."""

from dataclasses import dataclass

import numpy as np

from .fringe import signal_flags
from .geometry import Box, PixelLine
from .layers import Layer, Reason, finite_stats, mark
from .native import InputError


@dataclass(frozen=True)
class Channel:
    values: np.ndarray
    sigma: np.ndarray
    flags: np.ndarray

    @property
    def valid(self):
        return self.flags == 0


@dataclass(frozen=True)
class OpticalPlanes:
    transmission: Channel
    phase: Channel
    scatter: Channel
    relative_carrier: Channel
    empty_visibility: Channel


def divide(top, bottom):
    good = np.isfinite(bottom) & (np.abs(bottom) > 1e-10)
    shape = np.broadcast_shapes(top.shape, bottom.shape)
    return np.divide(top, bottom, out=np.full(shape, np.nan, dtype=np.result_type(top, bottom)),
                     where=good)


def _camera_ratio_flags(fringe_pair, camera):
    empty, specimen = fringe_pair.empty_fit, fringe_pair.sample_fit
    flags = empty.flags | specimen.flags
    mark(flags, ~empty.valid, Reason.MISSING_EMPTY)
    mark(flags, empty.valid & (empty.mean < camera.empty_min_adu), Reason.LOW_EMPTY_SIGNAL)
    return flags


def _transmission(early, sample, flags):
    values = divide(sample.mean, early.mean)
    propagated = np.hypot(divide(sample.mean_sigma, early.mean),
                          values * divide(early.mean_sigma, early.mean))
    valid = signal_flags(values, flags)
    mark(valid, (values <= 0) | (values > 1.08), Reason.PHYSICAL_RANGE)
    return Channel(values, propagated, valid)


def _relative_visibility(early, sample, flags, options):
    transfer = divide(divide(sample.phasor, sample.mean), divide(early.phasor, early.mean))
    gain = np.abs(transfer)
    sigma = np.hypot(divide(sample.vis_sigma, early.visibility),
                     gain * divide(early.vis_sigma, early.visibility))
    validity = signal_flags(gain, flags)
    empty_weak = early.visibility < max(options.small_visibility, .035)
    mark(validity, empty_weak, Reason.MISSING_EMPTY)
    return transfer, gain, sigma, validity


def optical_planes(study, pair):
    empty, specimen = pair.empty_fit, pair.sample_fit
    camera = study.capture.camera
    base = _camera_ratio_flags(pair, camera)
    transmission = _transmission(empty, specimen, base)
    transfer, gain, gain_sigma, gain_flags = _relative_visibility(empty, specimen, base, study.settings)
    phase = np.angle(transfer)
    phase_sigma = np.hypot(empty.phase_sigma, specimen.phase_sigma)
    phase_flags = signal_flags(phase, gain_flags)
    mark(phase_flags, specimen.visibility < study.settings.small_visibility, Reason.UNRESOLVED_SIGNAL)
    scatter_flags = gain_flags.copy()
    mark(scatter_flags, (gain < study.settings.small_visibility) | (gain <= 0), Reason.UNRESOLVED_SIGNAL)
    with np.errstate(divide="ignore", invalid="ignore"):
        scatter = -np.log(gain)
    uncertainty = divide(gain_sigma, gain)
    volume = Channel(scatter, uncertainty, signal_flags(scatter, scatter_flags))
    carrier = Channel(transfer, gain_sigma, gain_flags)
    empty_reference = Channel(empty.visibility, empty.vis_sigma, signal_flags(empty.visibility, empty.flags))
    return OpticalPlanes(transmission, Channel(phase, phase_sigma, phase_flags), volume, carrier, empty_reference)


@dataclass(frozen=True)
class PlaneDefinition:
    key: str
    label: str
    units: str
    palette: str
    bounds: tuple
    sigma_bounds: tuple
    summary_quantity: str


DEFINITIONS = {
    "transmission": PlaneDefinition("transmission", "Native normalized transmission", "fraction",
                                    "gray", (0, 1.05), (0, .025), "specimen mean / empty mean"),
    "phase": PlaneDefinition("phase", "Signed wrapped differential phase", "rad",
                             "phase", (-np.pi, np.pi), (0, .18), "arg(specimen first harmonic / empty first harmonic)"),
    "scatter": PlaneDefinition("scatter", "Attenuation of relative visibility", "−ln ratio",
                               "magnitude", (-.08, 1.45), (0, .05), "−ln(specimen visibility / empty visibility)"),
}


def report_region(channel, area):
    valid = channel.valid & area
    supported = channel.values[valid]
    central = finite_stats(supported)
    sigma = finite_stats(channel.sigma[valid & np.isfinite(channel.sigma)])
    return {
        "supported_pixels": int(valid.sum()), "total_pixels": int(area.sum()),
        "mean_error_estimate": sigma["mean"], "estimated_error_p95": sigma["p95"],
        "value_statistics": central,
    }


def report_circular(channel, area):
    values = channel.values[channel.valid & area]
    if not len(values):
        return {"mean_phase_rad": None, "resultant_length": None, "median_absolute_wrapped_rad": None}
    resultant = np.exp(1j * values).mean()
    return {"mean_phase_rad": float(np.angle(resultant)), "resultant_length": float(abs(resultant)),
            "median_absolute_wrapped_rad": float(np.median(abs(values)))}


def _profile(channel, capture, options):
    if "line_start" not in options and "line_end" not in options:
        return None
    line = PixelLine.from_options(options.get("line_start"), options.get("line_end"), capture.shape)
    records = []
    for (col, row), distance in zip(line.cells(), line.distances(capture.spacing_mm)):
        use = channel.valid[row, col]
        entry = {"column": col, "row": row, "distance_mm": distance,
                 "flags": int(channel.flags[row, col]), "value": None, "sigma": None}
        if use:
            entry["value"] = float(channel.values[row, col])
            uncertainty = channel.sigma[row, col]
            entry["sigma"] = float(uncertainty) if np.isfinite(uncertainty) else None
        records.append(entry)
    return records


def plane_review(kind, study, options):
    capture = study.capture
    pair = study.pair(options.get("turn_id"))
    all_grids = optical_planes(study, pair)
    channel = getattr(all_grids, kind)
    spec = DEFINITIONS[kind]
    box = Box.parse(options.get("roi"), capture.shape)
    area = box.mask(capture.shape)
    flags = channel.flags.copy()
    mark(flags, ~area, Reason.OUTSIDE_REGION)
    primary = Layer.build(spec.key, spec.label, spec.units, spec.palette, channel.values, flags, spec.bounds)
    uncertainty = Layer.build("uncertainty", "Approximate propagated local fit uncertainty", spec.units,
                              "sequential", channel.sigma, signal_flags(channel.sigma, flags), spec.sigma_bounds)
    layers = [primary, uncertainty]
    if kind == "scatter":
        ref = all_grids.empty_visibility
        ref_flags = ref.flags.copy()
        mark(ref_flags, ~area, Reason.OUTSIDE_REGION)
        layers.append(Layer.build("empty-visibility", "First-harmonic empty visibility", "fraction",
                                  "sequential", ref.values, ref_flags, (.05, .75)))
    report = report_region(channel, area) | {
        "quantity": spec.summary_quantity, "turn": pair.turn.public(), "roi": box.as_list(),
        "fit": study.settings.public(), "originals_used": list(capture.dark + pair.turn.empty + pair.turn.specimen),
        "profile": _profile(Channel(channel.values, channel.sigma, flags), capture, options),
        "uncertainty_note": "Local fit propagation uses measured residuals and read noise. It omits shared systematic errors.",
    }
    if kind == "phase":
        report["circular"] = report_circular(channel, area)
    return tuple(layers), report

