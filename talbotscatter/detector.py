"""Time-bracketed covered readings and native detector validity."""

from dataclasses import dataclass

import numpy as np

from .geometry import Box
from .layers import Layer, Reason, finite_stats, mark
from .native import InputError, float_value


def code_flags(frame, camera, *, illuminated):
    data = frame.raw
    flags = np.zeros(data.shape, dtype=np.uint16)
    mark(flags, ~frame.present, Reason.MISSING_FRAME)
    mark(flags, frame.present & (data <= camera.floor), Reason.CODE_AT_FLOOR)
    mark(flags, frame.present & (data >= camera.ceiling), Reason.CODE_AT_CEILING)
    if illuminated:
        screen = (data < camera.working_min) | (data > camera.working_max)
        mark(flags, (flags == 0) & screen, Reason.OUTSIDE_LINEAR)
    return flags


def _finite_or_none(value):
    return float(value) if np.isfinite(value) else None


@dataclass(frozen=True)
class DarkReading:
    value: np.ndarray
    sigma: np.ndarray
    supported: np.ndarray
    left: np.ndarray
    right: np.ndarray


@dataclass(frozen=True)
class FrameReading:
    values: np.ndarray
    flags: np.ndarray
    dark: DarkReading

    @property
    def valid(self):
        return self.flags == 0


class Detector:
    def __init__(self, capture):
        self.capture = capture
        self.covered = tuple(capture.frame(key) for key in capture.dark)
        self.times = np.asarray([frame.spec.seconds for frame in self.covered])
        self.values = np.stack([frame.raw for frame in self.covered]).astype(np.float64)
        flags = [code_flags(frame, capture.camera, illuminated=False) for frame in self.covered]
        self.sound = np.stack(flags) == 0

    def at(self, second):
        previous = self.times <= second
        following = self.times >= second
        indices = np.arange(len(self.times))[:, None, None]
        left = np.max(np.where(self.sound & previous[:, None, None], indices, -1), axis=0)
        right = np.min(np.where(self.sound & following[:, None, None], indices, len(self.times)), axis=0)
        known = (left >= 0) & (right < len(self.times))
        early = np.clip(left, 0, len(self.times) - 1)
        late = np.clip(right, 0, len(self.times) - 1)
        start = self.times[early]
        stop = self.times[late]
        weights = np.divide(second - start, stop - start, out=np.zeros(start.shape), where=stop > start)
        low = np.take_along_axis(self.values, early[None, ...], axis=0)[0]
        high = np.take_along_axis(self.values, late[None, ...], axis=0)[0]
        value = (1 - weights) * low + weights * high
        sigma = self.capture.camera.noise_adu * np.hypot(weights, 1 - weights)
        value[~known] = np.nan
        sigma[~known] = np.nan
        return DarkReading(value, sigma, known, left, right)

    def correct(self, frame):
        if frame.spec.role == "covered":
            raise InputError("Select an illuminated original to apply the covered reference.")
        flags = code_flags(frame, self.capture.camera, illuminated=True)
        baseline = self.at(frame.spec.seconds)
        mark(flags, ~baseline.supported, Reason.MISSING_DARK)
        corrected = frame.raw.astype(np.float64) - baseline.value
        corrected[flags != 0] = np.nan
        return FrameReading(corrected, flags, baseline)

    def point(self, frame, col, row):
        reading = self.correct(frame)
        dark = reading.dark
        covered = []
        if dark.supported[row, col]:
            left = int(dark.left[row, col])
            right = int(dark.right[row, col])
            covered = [self.covered[key].spec.id for key in dict.fromkeys((left, right))]
        return {
            "value_adu": _finite_or_none(reading.values[row, col]),
            "covered_adu": _finite_or_none(dark.value[row, col]),
            "covered_sigma_adu": _finite_or_none(dark.sigma[row, col]),
            "covered_sources": covered,
            "native_flags": int(reading.flags[row, col]),
        }


def _supported_region(shape, options):
    box = Box.parse(options.get("roi"), shape)
    inside = box.mask(shape)
    flags = np.zeros(shape, dtype=np.uint16)
    mark(flags, ~inside, Reason.OUTSIDE_REGION)
    return box, inside, flags


def _covered_summary(detector, box, inside):
    references = []
    for frame, available in zip(detector.covered, detector.sound):
        keep = available & inside
        raw = frame.raw[keep].astype(float)
        exceed = frame.present & ~available & inside
        columns = np.nonzero(keep)[1]
        rows = np.nonzero(keep)[0]
        bounds = None
        if rows.size:
            bounds = [int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1]
        references.append({
            "original_id": frame.spec.id, "original_clock_s": frame.spec.seconds,
            "independent_mask_pixels": int((frame.present & inside).sum()),
            "working_adc_pixels": int(keep.sum()), "clipped_adc_pixels": int(exceed.sum()),
            "native_bounds_exclusive_px": bounds, "native_raw_statistics_adu": finite_stats(raw),
            "roi_fraction": int(keep.sum()) / box.pixel_count,
        })
    return references


def detector_review(capture, options):
    detector = Detector(capture)
    default = next(iter(capture.turns.values())).empty[0]
    frame = capture.frame(options.get("frame_id", default))
    first = detector.covered[0]
    last = detector.covered[-1]
    drift = last.raw.astype(float) - first.raw
    box, inside, region = _supported_region(capture.shape, options)
    drift_flags = region.copy()
    mark(drift_flags, ~(detector.sound[0] & detector.sound[-1]), Reason.MISSING_DARK)
    corrected = detector.correct(frame)
    correction_flags = region | corrected.flags
    dark_flags = region.copy()
    mark(dark_flags, ~corrected.dark.supported, Reason.MISSING_DARK)
    count = detector.sound.sum(axis=0)
    threshold = float_value(options.get("drift_limit_adu", 60), "Covered drift screening level", 1, 5000)
    drift_detected = (drift_flags == 0) & (abs(drift) >= threshold)
    levels = max(float(capture.camera.working_max - capture.camera.working_min), 1)
    layers = (
        Layer.build("corrected", "Dark corrected detector signal", "ADU", "gray",
                    corrected.values, correction_flags, (0, levels)),
        Layer.build("covered-baseline", "Interpolated covered raster", "ADU", "sequential",
                    corrected.dark.value, dark_flags, (capture.code_min, capture.camera.working_min)),
        Layer.build("covered-drift", "Chronological covered drift", "ADU", "diverging",
                    drift, drift_flags, (-threshold, threshold)),
        Layer.build("covered-count", "Original covered readings", "frames", "zones",
                    count, region, (0, len(detector.covered))),
        Layer.build("drift-screen", "Exceeds covered drift level", "class", "zones",
                    drift_detected.astype(float), drift_flags, (0, 1)),
    )
    raw = frame.raw[frame.present & inside]
    contributing_pairs = []
    for first_index, early in enumerate(detector.covered):
        for second_index, late in enumerate(detector.covered):
            paired = ((corrected.dark.left == first_index) & (corrected.dark.right == second_index)
                      & corrected.dark.supported & inside)
            if np.any(paired):
                contributing_pairs.append({
                    "before": early.spec.id, "after": late.spec.id,
                    "seconds_before": early.spec.seconds, "seconds_after": late.spec.seconds,
                    "covered_native_pixels": int(paired.sum()),
                    "covered_baseline": finite_stats(corrected.dark.value[paired]),
                })
    report = {
        "frame": frame.spec.public(), "roi": box.as_list(), "camera": capture.camera.public(),
        "covered_start_frame": first.spec.public(), "covered_end_frame": last.spec.public(),
        "drift_limit_adu": threshold, "drift_marked_pixels": int(drift_detected.sum()),
        "bracket_supported_pixels": int((corrected.dark.supported & inside).sum()),
        "raw_count_statistics": finite_stats(raw.astype(float)),
        "covered_originals": _covered_summary(detector, box, inside),
        "actual_time_brackets": contributing_pairs,
        "originals_used": [item.spec.id for item in detector.covered] + [frame.spec.id],
    }
    return layers, report
