"""Pixel-centre coordinates, support masks and geometric sampling."""

import numpy as np
from scipy.ndimage import distance_transform_edt

from .values import InputError, point, sequence


def image_points(payload, shape, name, minimum=2, maximum=40):
    points = [point(item, name) for item in sequence(payload, name, minimum, maximum)]
    height, width = shape
    for x, y in points:
        if not (-0.5 <= x <= width - 0.5 and -0.5 <= y <= height - 0.5):
            raise InputError(f"{name} must lie within the image edges.")
    return np.asarray(points, dtype=np.float64)


def whole_frame(shape):
    height, width = shape
    return [[-0.5, -0.5], [width - 0.5, -0.5], [width - 0.5, height - 0.5], [-0.5, height - 0.5]]


def polygon_area(points):
    shifted = np.roll(points, -1, axis=0)
    return float(abs(np.sum(points[:, 0] * shifted[:, 1] - shifted[:, 0] * points[:, 1])) * 0.5)


def _on_segments(a, b, c):
    return np.all(np.minimum(a, b) - 1e-8 <= c) and np.all(c <= np.maximum(a, b) + 1e-8)


def _side(a, b, c):
    delta = b - a
    other = c - a
    cross = delta[0] * other[1] - delta[1] * other[0]
    if abs(cross) < 1e-8:
        return 0
    return 1 if cross > 0 else -1


def _intersects(a, b, c, d):
    s1, s2 = _side(a, b, c), _side(a, b, d)
    s3, s4 = _side(c, d, a), _side(c, d, b)
    if s1 * s2 < 0 and s3 * s4 < 0:
        return True
    return (
        (s1 == 0 and _on_segments(a, b, c))
        or (s2 == 0 and _on_segments(a, b, d))
        or (s3 == 0 and _on_segments(c, d, a))
        or (s4 == 0 and _on_segments(c, d, b))
    )


def polygon_vertices(payload, shape):
    points = image_points(payload, shape, "Polygon points", 3, 48)
    count = len(points)
    for i in range(count):
        a, b = points[i], points[(i + 1) % count]
        if np.linalg.norm(a - b) < 1e-8:
            raise InputError("Two consecutive polygon points coincide.")
        for j in range(i + 2, count):
            if i == 0 and j == count - 1:
                continue
            c, d = points[j], points[(j + 1) % count]
            if _intersects(a, b, c, d):
                raise InputError("The boundary crosses itself.")
    if polygon_area(points) < 0.25:
        raise InputError("The polygon is too small to measure.")
    return points


def polygon_mask(points, shape):
    height, width = shape
    xmin, ymin = np.maximum(np.ceil(points.min(axis=0)).astype(int), [0, 0])
    xmax, ymax = np.minimum(np.floor(points.max(axis=0)).astype(int), [width - 1, height - 1])
    mask = np.zeros(shape, dtype=bool)
    if xmin > xmax or ymin > ymax:
        return mask
    y, x = np.ogrid[ymin : ymax + 1, xmin : xmax + 1]
    within = np.zeros((len(y), x.shape[1]), dtype=bool)
    boundary = np.zeros_like(within)
    for start, end in zip(points, np.roll(points, -1, axis=0), strict=True):
        dx, dy = end - start
        x0, y0 = start
        cross = dx * (y - y0) - dy * (x - x0)
        margin = max(abs(dx), abs(dy)) * 1e-8
        boundary |= (
            (np.abs(cross) <= margin)
            & (x >= min(x0, end[0]))
            & (x <= max(x0, end[0]))
            & (y >= min(y0, end[1]))
            & (y <= max(y0, end[1]))
        )
        if abs(dy) > 1e-10:
            passes = (y0 > y) != (end[1] > y)
            x_edge = x0 + (y - y0) * dx / dy
            within ^= passes & (x < x_edge)
    mask[ymin : ymax + 1, xmin : xmax + 1] = within | boundary
    return mask


def read_polygon(payload, shape):
    boundary = polygon_vertices(payload if payload is not None else whole_frame(shape), shape)
    return boundary, polygon_mask(boundary, shape)


def distance_to_invalid(mask, sampling=1.0):
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    data = distance_transform_edt(padded, sampling=sampling)
    return data[1:-1, 1:-1]

