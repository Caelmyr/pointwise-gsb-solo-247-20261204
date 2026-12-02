"""Native adjacent wrapped phase differences with disjoint edge witnesses."""

from dataclasses import dataclass

import numpy as np

from .channels import optical_planes
from .geometry import Box, physical_point
from .layers import Layer, Reason, finite_stats, mark
from .native import float_value, points


@dataclass(frozen=True)
class NativeStencil:
    leading: np.ndarray
    trailing: np.ndarray
    estimate: np.ndarray
    discrepancy: np.ndarray
    flags: np.ndarray
    edge_count: np.ndarray


def wrapped(rad):
    return (rad + np.pi) % (2 * np.pi) - np.pi


def _side_lists(data, mask, inside, axis, spacing):
    leading = np.full(data.shape, np.nan)
    trailing = np.full(data.shape, np.nan)
    front = [slice(None), slice(None)]
    back = [slice(None), slice(None)]
    front[axis] = slice(1, None)
    back[axis] = slice(None, -1)
    left, right = tuple(back), tuple(front)
    adjacent = mask[right] & mask[left] & inside[right] & inside[left]
    step = wrapped(data[right] - data[left]) / spacing
    selected = np.where(adjacent, step, np.nan)
    leading[left] = selected
    trailing[right] = selected
    return leading, trailing


def phase_stencil(channel, inside, axis, spacing, limit):
    leading, trailing = _side_lists(channel.values, channel.valid, inside, axis, spacing)
    f, b = np.isfinite(leading), np.isfinite(trailing)
    both = f & b
    edge_count = f.astype(np.uint8) + b.astype(np.uint8)
    total = np.where(f, leading, 0) + np.where(b, trailing, 0)
    estimate = np.divide(total, edge_count, out=np.full(channel.values.shape, np.nan), where=edge_count > 0)
    discrepancy = np.where(both, abs(leading - trailing), np.nan)
    flags = channel.flags.copy()
    mark(flags, ~inside, Reason.OUTSIDE_REGION)
    mark(flags, edge_count == 0, Reason.PARTNER_MISSING)
    mark(flags, both & (discrepancy > limit), Reason.INCONSISTENT_TURN)
    return NativeStencil(leading, trailing, estimate, discrepancy, flags, edge_count)


def _side_summary(stencil, region, limit):
    available = np.isfinite(stencil.discrepancy) & region
    return {"under_step_agreement": finite_stats(stencil.discrepancy[available]),
            "native_pixels_two_adjacent_edges": int((region & (stencil.edge_count == 2)).sum()),
            "native_pixels_one_adjacent_edge": int((region & (stencil.edge_count == 1)).sum()),
            "native_pixels_zero_adjacent_edges": int((region & (stencil.edge_count == 0)).sum()),
            "disagreeing_two_edges": int((available & (stencil.discrepancy > limit)).sum()),
            "available_derivative_magnitude": finite_stats(abs(stencil.estimate[stencil.flags == 0]))}


def _radians_or_none(value):
    return float(value) if np.isfinite(value) else None


def _one_point(data, col, row):
    px = row, col
    return {"left_or_upper": _radians_or_none(data.trailing[px]),
            "right_or_lower": _radians_or_none(data.leading[px]),
            "converged_slope": _radians_or_none(data.estimate[px]) if data.flags[px] == 0 else None,
            "slope_support_code": int(data.flags[px])}


def _render_gradients(first, second, capture, flags, angle, limit):
    spacing = capture.spacing_mm
    ceiling = min(np.pi / spacing, 4.0 * limit)
    merged = first.flags | second.flags
    direction = np.deg2rad(angle)
    projected = first.estimate * np.cos(direction) + second.estimate * np.sin(direction)
    norm = np.hypot(first.estimate, second.estimate)
    x_edge_flags, y_edge_flags = flags.copy(), flags.copy()
    mark(x_edge_flags, first.edge_count != 2, Reason.PARTNER_MISSING)
    mark(y_edge_flags, second.edge_count != 2, Reason.PARTNER_MISSING)
    return (
        Layer.build("native-horizontal-phase-slope", "Horizontal wrapped phase change rate", "rad/mm",
                    "diverging", first.estimate, first.flags, (-ceiling, ceiling)),
        Layer.build("native-vertical-phase-slope", "Vertical wrapped phase change rate", "rad/mm",
                    "diverging", second.estimate, second.flags, (-ceiling, ceiling)),
        Layer.build("projected-wrapped-slope", "Wrapped local gradient projected onto the grating axis", "rad/mm",
                    "diverging", projected, merged, (-ceiling, ceiling)),
        Layer.build("phase-gradient-magnitude", "Local phase gradient magnitude", "rad/mm",
                    "magnitude", norm, merged, (0, ceiling)),
        Layer.build("horizontal-edge-disagreement", "Difference between horizontal adjoining phase edges", "rad/mm",
                    "magnitude", first.discrepancy, x_edge_flags, (0, limit)),
        Layer.build("vertical-edge-disagreement", "Difference between vertical adjoining phase edges", "rad/mm",
                    "magnitude", second.discrepancy, y_edge_flags, (0, limit)),
        Layer.build("horizontal-edge-count", "Available horizontal adjacent edges", "edges",
                    "zones", first.edge_count, flags, (0, 2)),
        Layer.build("vertical-edge-count", "Available vertical adjacent edges", "edges",
                    "zones", second.edge_count, flags, (0, 2)),
    )


def phase_gradient_review(study, options):
    capture = study.capture
    pair = study.pair(options.get("turn_id"))
    channel = optical_planes(study, pair).phase
    region = Box.parse(options.get("roi"), capture.shape)
    inside = region.mask(capture.shape)
    limit = float_value(options.get("edge_limit", 1.8), "Neighbor slope agreement (rad/mm)", .01, 120.)
    angle = float_value(options.get("projection_angle", pair.turn.angle_deg), "Gradient projection direction", 0, 180)
    spacing = capture.spacing_mm
    horizontal = phase_stencil(channel, inside, 1, spacing, limit)
    vertical = phase_stencil(channel, inside, 0, spacing, limit)
    col, row = points(options.get("point", [capture.grid.width // 2, capture.grid.height // 2]), capture.shape)
    flags = np.zeros(capture.shape, dtype=np.uint16)
    mark(flags, ~inside, Reason.OUTSIDE_REGION)
    layers = _render_gradients(horizontal, vertical, capture, flags, angle, limit)
    both = horizontal.flags == 0
    both &= vertical.flags == 0
    report = {
        "roi": region.as_list(), "turn": pair.turn.public(), "fit": study.settings.public(),
        "maximum_adjacent_edge_difference": limit, "gradient_projection_deg": angle,
        "two_axis_supported_pixels": int(both.sum()),
        "horizontal": _side_summary(horizontal, inside, limit), "vertical": _side_summary(vertical, inside, limit),
        "point": {"column": col, "row": row} | physical_point(capture, col, row),
        "point_horizontal": _one_point(horizontal, col, row), "point_vertical": _one_point(vertical, col, row),
        "originals_used": list(capture.dark + pair.turn.empty + pair.turn.specimen),
        "edge_scope": "Neighbor phase differences follow the principal circular branch. They do not establish absolute phase order.",
    }
    return layers, report
