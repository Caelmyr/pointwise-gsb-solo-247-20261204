"""Measure cancellation across resolved neighboring detector pixels."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter

from .channels import divide
from .geometry import Box, physical_point
from .layers import Layer, Reason, finite_stats, mark
from .native import float_value, int_value, points
from .visibility_review import measured_arc


@dataclass(frozen=True)
class WindowResponse:
    tracked: np.ndarray
    coherent: np.ndarray
    cancellation: np.ndarray
    center: np.ndarray
    active: np.ndarray
    flags: np.ndarray
    tile_support: np.ndarray
    support_requirement: int
    width: int


def box_sum(inputs, width):
    # Uniform kernel is restricted to real native pixels and zero outside the ROI.
    return uniform_filter(inputs, size=width, mode="constant") * width ** 2


def _coherent_window(carrier, area, radius, requested_fraction, floor):
    width = 2 * radius + 1
    accepted = carrier.valid & area & (carrier.amplitude >= floor)
    n = np.rint(box_sum(accepted.astype(float), width)).astype(np.int32)
    real_sum = box_sum(np.where(accepted, carrier.phasor.real, 0.), width)
    imaginary_sum = box_sum(np.where(accepted, carrier.phasor.imag, 0.), width)
    amplitudes = box_sum(np.where(accepted, carrier.amplitude, 0.), width)
    center = real_sum + 1j * imaginary_sum
    scalar = divide(amplitudes, n)
    coherent = divide(np.abs(center), n)
    # Floating representation can yield a tiny excursion above the mathematical limit.
    loss = 1.0 - np.clip(divide(np.abs(center), amplitudes), 0., 1.)
    need = int(np.ceil(width ** 2 * requested_fraction))
    local_need = n >= need
    flags = carrier.flags.copy()
    mark(flags, ~area, Reason.OUTSIDE_REGION)
    mark(flags, (flags == 0) & ~accepted, Reason.UNRESOLVED_SIGNAL)
    mark(flags, (flags == 0) & ~local_need, Reason.PARTNER_MISSING)
    return WindowResponse(scalar, coherent, loss, center, accepted, flags, n,
                          need, width)


def _axis_report(response, selected):
    active = (response.flags == 0) & selected
    scalar = response.tracked[active]
    complex_mean = response.coherent[active]
    losses = response.cancellation[active]
    spread = np.angle(response.center[active])
    if len(spread):
        resultant = np.mean(np.exp(1j * spread))
        heading = float(np.angle(resultant))
        proportion = float(abs(resultant))
    else:
        heading = proportion = None
    return {
        "qualified_windows": int(active.sum()),
        "native_carrier_pixels_eligible": int((response.active & selected).sum()),
        "observed_window_population": finite_stats(response.tile_support[selected]),
        "mean_of_local_amplitudes": finite_stats(scalar),
        "amplitude_of_mean_local_phasor": finite_stats(complex_mean),
        "cancellation_fraction": finite_stats(losses),
        "circular_window_average_rad": heading,
        "circular_resultant_length": proportion,
    }


def _gratings(capture, point, window):
    col, row = point
    world = physical_point(capture, col, row)
    half = window.width // 2
    x0, y0 = max(0, col - half), max(0, row - half)
    x1, y1 = min(capture.grid.width, col + half + 1), min(capture.grid.height, row + half + 1)
    above = window.flags[row, col] == 0
    bounds = [x0, y0, x1, y1]
    return world | {"column": col, "row": row, "bounds_exclusive_px": bounds,
                    "eligible_native_pixels": int(window.tile_support[row, col]),
                    "support_code": int(window.flags[row, col]),
                    "mean_amplitude": float(window.tracked[row, col]) if above else None,
                    "coherent_average_amplitude": float(window.coherent[row, col]) if above else None,
                    "resolved_spatial_cancellation": float(window.cancellation[row, col]) if above else None,
                    "window_angle_rad": float(np.angle(window.center[row, col])) if above else None}


def _window_outputs(window, area, limit):
    overview = np.zeros(window.flags.shape, dtype=np.uint16)
    mark(overview, ~area, Reason.OUTSIDE_REGION)
    kept = window.flags == 0
    marks = kept & (window.cancellation >= limit)
    values = (
        Layer.build("native-coherence-loss", "Loss from combining measured neighboring phasors", "fraction",
                    "magnitude", window.cancellation, window.flags, (0, limit * 2)),
        Layer.build("native-window-coherent-amplitude", "Amplitude of averaged native phasors", "fraction",
                    "sequential", window.coherent, window.flags, (0, 1.1)),
        Layer.build("native-window-scalar-amplitude", "Average magnitude of retained native phasors", "fraction",
                    "sequential", window.tracked, window.flags, (0, 1.1)),
        Layer.build("native-window-observations", "Independent retained pixels in the native window", "pixels",
                    "sequential", window.tile_support, overview, (0, window.width ** 2)),
        Layer.build("native-coherence-screen", "Resolved spatial cancellation exceeds declared level", "class",
                    "zones", marks, window.flags, (0, 1)),
    )
    return values, marks


def resolved_coherence(study, options):
    capture = study.capture
    pair = study.pair(options.get("turn_id"))
    carrier = measured_arc(study, pair)
    roi = Box.parse(options.get("roi"), capture.shape)
    area = roi.mask(capture.shape)
    radius = int_value(options.get("window_radius", 3), "Native window radius", 1, 18)
    minimum = float_value(options.get("window_support", .8), "Minimum native support", .15, 1.0)
    limit = float_value(options.get("cancellation_limit", .045), "Spatial cancellation reporting level", .002, .4)
    floor = float_value(options.get("carrier_floor", .045), "Measured carrier floor", .002, .8)
    response = _coherent_window(carrier, area, radius, minimum, floor)
    outputs, marks = _window_outputs(response, area, limit)
    default = [capture.grid.width // 2, capture.grid.height // 2]
    point = points(options.get("point", default), capture.shape)
    result = {
        "roi": roi.as_list(), "turn": pair.turn.public(), "fit": study.settings.public(),
        "native_window_size_px": response.width, "native_window_size_mm": response.width * capture.spacing_mm,
        "minimum_supported_pixels": response.support_requirement, "carrier_floor": floor,
        "cancellation_level": limit, "excess_cancellation_pixels": int(marks.sum()),
        "point": _gratings(capture, point, response), "field": _axis_report(response, area),
        "originals_used": list(capture.dark + pair.turn.empty + pair.turn.specimen),
        "spatial_scope": "This combines already resolved neighboring detector pixels. It cannot attribute changes inside a pixel.",
    }
    return outputs, result
