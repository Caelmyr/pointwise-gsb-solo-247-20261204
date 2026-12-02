"""Audit recorded phase span, independent from the fitted specimen values."""

from dataclasses import dataclass

import numpy as np

from .detector import Detector
from .fringe import CONDITION_LIMIT, _by_step_support, phase_design, signal_flags
from .geometry import Box
from .layers import Layer, Reason, finite_stats, mark
from .native import InputError, float_value, int_value


@dataclass(frozen=True)
class Sampling:
    frames: tuple
    span: np.ndarray
    largest_gap: np.ndarray
    condition: np.ndarray
    balanced: np.ndarray
    count: np.ndarray
    flags: np.ndarray
    signatures: tuple


def _gap_data(phase):
    values = np.sort(phase % (2 * np.pi))
    laps = np.diff(np.append(values, 2 * np.pi + values[0]))
    locator = np.argmax(laps)
    largest = float(laps[locator])
    return largest, float(values[locator]), float((values[locator] + largest) % (2 * np.pi))


def _source_support(detector, capture, ids):
    frames = tuple(capture.frame(key) for key in ids)
    reasons = np.stack([detector.correct(frame).flags for frame in frames])
    return frames, reasons == 0, reasons


def _mask_statistics(reasons, keep):
    result = []
    for frame in reasons:
        counts = {}
        for bit in Reason:
            clear = keep & ((frame & int(bit)) != 0)
            if np.any(clear):
                counts[str(int(bit))] = int(clear.sum())
        result.append(counts)
    return result


def _one_signature(keep, phases, threshold, condition_limit):
    n = len(keep)
    if n == 0:
        return None, None, None, None, False
    active = phases[keep]
    gap, start, end = _gap_data(active)
    if n < 3:
        return gap, start, end, None, False
    condition = float(np.linalg.cond(phase_design(active)))
    credible = bool(n >= 4 and condition <= condition_limit and gap <= threshold)
    if not np.isfinite(condition):
        condition = None
    return gap, start, end, condition, credible


def _accumulate(capture, detector, ids, area, maximum_gap, minimum_steps, condition_limit):
    frames, mask, frame_flags = _source_support(detector, capture, ids)
    phases = np.asarray([item.spec.phase_rad for item in frames])
    count = mask.sum(axis=0)
    shape = capture.shape
    size = count.size
    gap = np.full(size, np.nan)
    conditions = np.full(size, np.nan)
    approved = np.zeros(size, dtype=bool)
    tested = area.ravel()
    entries = []
    for keep, cells in _by_step_support(mask):
        widest, from_rad, to_rad, condition, credible = _one_signature(keep, phases, maximum_gap, condition_limit)
        rows = cells[tested[cells]]
        if len(rows) == 0:
            continue
        keys = [frames[index].spec.id for index in keep]
        if widest is not None:
            gap[cells] = widest
        if condition is not None:
            conditions[cells] = condition
        passed = credible and len(keep) >= minimum_steps
        approved[cells] = passed
        entries.append({
            "supporting_frames": keys, "native_pixels": len(rows),
            "largest_unsampled_gap_rad": widest, "gap_start_rad": from_rad, "gap_end_rad": to_rad,
            "phase_design_condition": condition, "passes_local_phase_span": passed,
        })
    flags = np.zeros(shape, dtype=np.uint16)
    mark(flags, ~area, Reason.OUTSIDE_REGION)
    mark(flags, count == 0, Reason.MISSING_FRAME)
    entries.sort(key=lambda row: -row["native_pixels"])
    gap = gap.reshape(shape)
    frame_summary = _mask_statistics(frame_flags, area)
    packet = Sampling(frames, 2 * np.pi - gap, gap, conditions.reshape(shape), approved.reshape(shape),
                      count, flags, tuple(entries))
    return packet, frame_summary


def _public_report(packet, area, masked):
    records = []
    for frame, flags in zip(packet.frames, masked):
        records.append(frame.spec.public() | {"excluded_detector_pixels_by_reason": flags,
                       "detector_mask_observations": int((frame.present & area).sum())})
    finite = np.isfinite(packet.largest_gap) & area
    fit = np.isfinite(packet.condition) & area
    return {
        "observed_phase_span": finite_stats(packet.span[finite]),
        "largest_unsampled_arc": finite_stats(packet.largest_gap[finite]),
        "phase_condition": finite_stats(packet.condition[fit]),
        "phase_geometry_supported_pixels": int((packet.balanced & area).sum()),
        "native_acquisition_pixels": int(area.sum()),
        "exposure_records": records,
        "native_mask_signatures": list(packet.signatures[:30]),
        "native_mask_signature_count": len(packet.signatures),
    }


def _layers(packet, prefix):
    frames = len(packet.frames)
    flags = packet.flags
    return (
        Layer.build(f"{prefix}-largest-arc", f"{prefix.capitalize()} largest unsampled phase arc",
                    "rad", "magnitude", packet.largest_gap, signal_flags(packet.largest_gap, flags), (0, 2 * np.pi)),
        Layer.build(f"{prefix}-span", f"{prefix.capitalize()} native phase span",
                    "rad", "sequential", packet.span, signal_flags(packet.span, flags), (0, 2 * np.pi)),
        Layer.build(f"{prefix}-design-quality", f"{prefix.capitalize()} local phase design condition",
                    "ratio", "magnitude", packet.condition, signal_flags(packet.condition, flags),
                    (1, CONDITION_LIMIT)),
        Layer.build(f"{prefix}-step-count", f"{prefix.capitalize()} available original phase steps",
                    "frames", "sequential", packet.count, flags & int(Reason.OUTSIDE_REGION), (0, frames)),
    )


def phase_sampling(capture, options):
    turn = capture.turn(options.get("turn_id"))
    box = Box.parse(options.get("roi"), capture.shape)
    area = box.mask(capture.shape)
    gap = float_value(options.get("maximum_phase_gap_rad", 2.5), "Maximum unsampled gap (rad)", .4, 5.8)
    count = int_value(options.get("minimum_steps", 5), "Minimum phase steps", 4, 12)
    limit = float_value(options.get("maximum_phase_condition", 24), "Local phase conditioning limit", 1.1, 35)
    detector = Detector(capture)
    standard, empty_flags = _accumulate(capture, detector, turn.empty, area, gap, count, limit)
    specimen, specimen_flags = _accumulate(capture, detector, turn.specimen, area, gap, count, limit)
    plan = standard.balanced.astype(np.uint8) + 2 * specimen.balanced.astype(np.uint8)
    region = np.zeros(capture.shape, dtype=np.uint16)
    mark(region, ~area, Reason.OUTSIDE_REGION)
    eligibility = Layer.build("phase-geometry-qualification", "Paired outlet coverage in phase domain", "class",
                              "zones", plan, region, (0, 3))
    receipts = {
        "turn": turn.public(), "roi": box.as_list(), "limits": {
            "maximum_phase_gap_rad": gap, "minimum_steps": count, "maximum_phase_condition": limit},
        "empty_phase_geometry": _public_report(standard, area, empty_flags),
        "specimen_phase_geometry": _public_report(specimen, area, specimen_flags),
        "joint_phase_geometry_supported_pixels": int((area & (plan == 3)).sum()),
        "geometry_classes": {"0": "Neither", "1": "Empty", "2": "Specimen", "3": "Both"},
        "qualification": "Coverage uses independently masked detector samples and the recorded phase locations.",
        "originals_used": list(capture.dark + turn.empty + turn.specimen),
    }
    return (eligibility,) + _layers(standard, "empty") + _layers(specimen, "specimen"), receipts
