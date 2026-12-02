"""Dispatch the image workbench measurements and bind output to their originals."""

from types import MappingProxyType

from . import (
    channels, coherence, comparison, detector, direction_review, empty_stability, fringe, harmonics, local_review,
    observations, phase_gradient, phase_sampling, residual_review, source_checks, tensor, visibility_review,
)
from .layers import Analysis
from .native import InputError, key_value, object_value

ENGINE = "talbotscatter-fringe/1.0"
OPERATIONS = MappingProxyType({
    "native-frame": {"title": "Original frame", "hint": "Read native counts, independent masks and detector codes.",
                     "controls": ["frame_id"]},
    "detector-check": {"title": "Detector reference", "hint": "Audit covered-reference drift and time-bracket correction.",
                       "controls": ["frame_id", "drift_limit_adu"]},
    "fringe-trace": {"title": "Fringe trace", "hint": "Inspect each retained phase at a native specimen pixel.",
                     "controls": ["turn_id", "point"]},
    "transmission": {"title": "Transmission", "hint": "Normalize the fitted specimen mean against the empty channel.",
                     "controls": ["turn_id"]},
    "phase": {"title": "Differential phase", "hint": "Read signed phase relative to the fitted empty-channel fringe.",
              "controls": ["turn_id"]},
    "scatter": {"title": "Dark-field attenuation", "hint": "Map the logarithmic loss of relative fringe visibility.",
                "controls": ["turn_id"]},
    "directional-tensor": {"title": "Directional tensor", "hint": "Fit attenuation across physical grating directions.",
                           "controls": ["turn_ids"]},
    "angular-witness": {"title": "Angular witness", "hint": "Compare a held-out grating turn to the fitted directional field.",
                        "controls": ["witness_turn_id", "limit"]},
    "sensitivity-series": {"title": "Sensitivity change", "hint": "Compare the same grating direction at two recorded sensitivities.",
                           "controls": ["turn_id", "second_turn_id", "limit"]},
    "repeat": {"title": "Independent return", "hint": "Compare same-datum acquisitions on common native pixels.",
               "controls": ["turn_id", "return_turn_id", "repeat_capture_id"]},
    "orientation": {"title": "Principal orientations", "hint": "Screen resolvable physical axes and compare them by native region.",
                    "controls": ["turn_ids", "minimum_fraction", "minimum_gap"]},
    "mapped-regions": {"title": "Optical regions", "hint": "Measure supported connected regions above a physical channel level.",
                       "controls": ["turn_id", "field", "level", "component_min_pixels"]},
    "complex-visibility": {"title": "Complex visibility", "hint": "Preserve the signs and resolve the fitted carrier before reporting phase.",
                           "controls": ["turn_id", "point", "carrier_floor"]},
    "phase-residuals": {"title": "Phase residual audit", "hint": "Locate phase model departures by original and detector pixel.",
                        "controls": ["turn_id", "channel", "residual_marker", "phase_sectors"]},
    "phase-sampling": {"title": "Recorded phase coverage", "hint": "Locate holes in the recorded phase arc after applying independent native masks.",
                       "controls": ["turn_id", "maximum_phase_gap_rad", "maximum_phase_condition"]},
    "phase-gradient": {"title": "Adjacent phase slopes", "hint": "Compare native neighbor phase steps and retain their signed gradient.",
                       "controls": ["turn_id", "point", "edge_limit", "projection_angle"]},
    "harmonic-audit": {"title": "Harmonic controls", "hint": "Measure second harmonic and predict interleaved independent phases.",
                       "controls": ["turn_id", "point", "harmonic_marker"]},
    "direction-influence": {"title": "Recorded direction influence", "hint": "Leave one recorded turn out and compare it with the remaining model.",
                             "controls": ["turn_ids", "direction_limit", "axis_minimum"]},
    "empty-stability": {"title": "Independent empty return", "hint": "Isolate illumination, reference visibility and residual phase changes.",
                        "controls": ["turn_id", "return_turn_id", "repeat_capture_id",
                                     "reference_mean_limit", "reference_visibility_limit", "reference_phase_limit"]},
    "native-coherence": {"title": "Resolved carrier coherence", "hint": "Compare phase cancellation across measured neighboring pixels.",
                         "controls": ["turn_id", "point", "window_radius", "window_support", "cancellation_limit"]},
    "source-coverage": {"title": "Native support overlap", "hint": "Measure co-observation on a set of original masks.",
                        "controls": ["frame_ids"]},
    "source-check": {"title": "Reference geometry", "hint": "Check the native reference for spatial response, shape and alignment.",
                     "controls": ["frame_id", "check_id"]},
    "original-return": {"title": "Original return pair", "hint": "Compare raw frames and their own masks before fitting.",
                        "controls": ["frame_id", "second_frame_id", "repeat_capture_id"]},
})
PAIR_OPERATIONS = frozenset({"repeat", "original-return", "empty-stability"})
FRINGE_WRAPPERS = {
    "fringe-trace": fringe.fit_trace,
    "directional-tensor": tensor.tensor_review,
    "angular-witness": tensor.angular_witness,
    "orientation": local_review.orientation_review,
    "mapped-regions": local_review.mapped_regions,
    "complex-visibility": visibility_review.visibility_review,
    "phase-residuals": residual_review.residual_review,
    "phase-gradient": phase_gradient.phase_gradient_review,
    "harmonic-audit": harmonics.harmonic_audit,
    "direction-influence": direction_review.direction_influence,
    "native-coherence": coherence.resolved_coherence,
    "sensitivity-series": comparison.sensitivity_review,
}


def _source_frame(capture, options):
    chosen = options.get("frame_id", capture.turn().empty[0])
    return observations.read_original(capture, capture.frame(chosen), options)


def _source_coverage(capture, options):
    frame_ids = options.get("frame_ids", list(capture.dark) + list(capture.turn().empty[:5]))
    return observations.capture_intersection(capture, frame_ids, options)


STANDALONE = {
    "native-frame": _source_frame,
    "detector-check": detector.detector_review,
    "phase-sampling": phase_sampling.phase_sampling,
    "source-coverage": _source_coverage,
    "source-check": source_checks.inspect_source,
}


def measure(operation, capture, settings, other=None):
    key_value(operation, "Workbench operation")
    if operation not in OPERATIONS:
        raise InputError("Choose an available TalbotScatter operation.")
    options = object_value(settings, "Measurement options")
    if (other is None) == (operation in PAIR_OPERATIONS):
        raise InputError("The measurement requires the declared number of independent acquisitions.")
    if operation in STANDALONE:
        layers, summary = STANDALONE[operation](capture, options)
    elif operation == "original-return":
        layers, summary = comparison.original_match(capture, other, options)
    else:
        study = fringe.Study(capture, options)
        if operation in channels.DEFINITIONS:
            layers, summary = channels.plane_review(operation, study, options)
        elif operation == "repeat":
            layers, summary = comparison.repeat_review(study, other, options)
        elif operation == "empty-stability":
            layers, summary = empty_stability.stabilize_empty(study, other, options)
        else:
            layers, summary = FRINGE_WRAPPERS[operation](study, options)
    inputs = (capture,) if other is None else (capture, other)
    report = {"acquisition_provenance": [item.kind for item in inputs],
              "native_grid": capture.grid.public()} | summary
    return Analysis(operation, ENGINE, tuple(item.input_hash for item in inputs), options, report, layers)
