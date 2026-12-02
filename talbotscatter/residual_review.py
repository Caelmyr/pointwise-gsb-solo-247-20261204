"""Locate repeatable phase-model errors by recorded original and physical pixel."""

from dataclasses import dataclass

import numpy as np

from .fringe import phase_design, signal_flags
from .geometry import Box
from .layers import Layer, Reason, explain, finite_stats, mark
from .native import InputError, float_value, int_value, rows_value

MIN_SECTOR_STEPS = 2


@dataclass(frozen=True)
class Residual:
    sample: object
    corrected: object
    predicted: np.ndarray
    difference: np.ndarray
    ratio: np.ndarray
    good: np.ndarray


def _residual(study, fit, frame, report_fit):
    corrected = study.detector.correct(frame)
    predicted = np.einsum("i,ihw->hw", phase_design([frame.spec.phase_rad])[0], fit.beta)
    difference = corrected.values - predicted
    if report_fit:
        use = corrected.valid & fit.valid
    else:
        use = corrected.valid & np.isfinite(fit.mean) & (fit.mean > 0)
    value = np.divide(difference, fit.mean, out=np.full(fit.mean.shape, np.nan), where=use)
    return Residual(frame.spec, corrected, predicted, difference, value, use)


def _sector_table(values, selectors, bins, region):
    locations = np.linspace(0, 2 * np.pi, bins + 1)
    records = []
    for position in range(bins):
        selected = [row for row, index in zip(values, selectors) if index == position]
        split = {"phase_start_rad": float(locations[position]),
                 "phase_end_rad": float(locations[position + 1]),
                 "frames": [record.sample.id for record in selected]}
        if len(selected) >= MIN_SECTOR_STEPS:
            original = [record.ratio[region & record.good] for record in selected]
            observed = np.concatenate(original)
            split["supported_observations"] = len(observed)
            split["fractional_residual"] = finite_stats(observed)
        else:
            split["supported_observations"] = sum(int((item.good & region).sum()) for item in selected)
            split["fractional_residual"] = None
        records.append(split)
    return records


def _receipt_row(residual, area, level):
    keep = residual.good & area
    codes = residual.corrected.flags[area]
    first = residual.sample.public()
    first["model_common_pixels"] = int(keep.sum())
    first["marked_pixels"] = int((keep & (abs(residual.ratio) >= level)).sum())
    first["fractional_residual"] = finite_stats(residual.ratio[keep])
    first["residual_adu"] = finite_stats(residual.difference[keep])
    first["missing_original_flags"] = {
        label: int(np.count_nonzero(codes & int(reason)))
        for reason in Reason if np.any(codes & int(reason))
        for label in explain(int(reason))
    }
    return first


def _stack_summary(evidence, shape):
    valid = np.stack([item.good for item in evidence])
    values = np.stack([item.ratio for item in evidence])
    good = np.where(valid, values, 0.0)
    count = np.count_nonzero(valid, axis=0)
    summed = np.sum(np.square(good), axis=0)
    rms = np.sqrt(np.divide(summed, count, out=np.full(shape, np.nan), where=count > 0))
    strongest = np.argmax(abs(good), axis=0)
    largest = np.take_along_axis(good, strongest[None, ...], axis=0)[0]
    return count, rms, largest, strongest + 1


def _report_rasters(capture, items, limit, region_flags):
    count, rms, largest, responsible = _stack_summary(items, capture.shape)
    no_common = region_flags.copy()
    mark(no_common, count == 0, Reason.PARTNER_MISSING)
    marked = (abs(largest) >= limit) & (count > 0)
    layers = (
        Layer.build("maximum-residual", "Largest signed residual in recorded phases", "fraction",
                    "diverging", largest, no_common, (-limit, limit)),
        Layer.build("residual-rms", "Native phase residual RMS", "fraction", "magnitude",
                    rms, signal_flags(rms, no_common), (0, limit)),
        Layer.build("residual-source", "Original phase frame with largest residual", "ordinal",
                    "zones", responsible, no_common, (1, max(2, len(items)))),
        Layer.build("retained-originals", "Available fitted phase originals", "frames", "sequential",
                    count, region_flags, (0, len(items))),
        Layer.build("residual-screen", "Above declared fractional residual", "class", "zones",
                    marked, no_common, (0, 1)),
    )
    return layers


def residual_review(study, options):
    capture = study.capture
    pair = study.pair(options.get("turn_id"))
    side = options.get("channel", "specimen")
    if side not in {"specimen", "empty"}:
        raise InputError("Use the specimen or empty recorded phase series.")
    selected = pair.sample_fit if side == "specimen" else pair.empty_fit
    roi = Box.parse(options.get("roi"), capture.shape)
    area = roi.mask(capture.shape)
    limit = float_value(options.get("residual_marker", .005), "Fractional residual marker", .0001, .3)
    sector_count = int_value(options.get("phase_sectors", 4), "Auditable phase sectors", 2, 8)
    filters = options.get("frame_ids")
    if filters is None:
        frames = selected.frames
    else:
        filters = rows_value(filters, "Original phase frames", 1, 12)
        frames = tuple(capture.frame(key) for key in filters)
        if len(set(filters)) != len(filters) or any(frame.spec.id not in {item.spec.id for item in selected.frames}
                                                     for frame in frames):
            raise InputError("Audit distinct phases from the selected recorded series.")
    originals = [_residual(study, selected, item, False) for item in frames]
    selected_phase = [int((item.spec.phase_rad % (2 * np.pi)) * sector_count / (2 * np.pi))
                      for item in frames]
    flags = np.zeros(capture.shape, dtype=np.uint16)
    mark(flags, ~area, Reason.OUTSIDE_REGION)
    layers = _report_rasters(capture, originals, limit, flags)
    acquired = list(capture.dark) + [frame.spec.id for frame in selected.frames]
    return layers, {
        "roi": roi.as_list(), "turn": pair.turn.public(), "optical_role": side,
        "fit_model": "Mean plus first harmonic at recorded phase positions",
        "residual_marker_fractional": limit, "fit_settings": study.settings.public(),
        "recorded_steps": [_receipt_row(item, area, limit) for item in originals],
        "phase_bins": _sector_table(originals, selected_phase, sector_count, area),
        "originals_used": acquired,
        "interpretation": "Residuals remain visible for evaluated fits that exceed the ordinary residual screen.",
    }
