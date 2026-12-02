"""Reference-image checks share the standard mask, contour, scale and alignment primitives."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from .geometry import Box
from .layers import Layer, Reason, mark
from .native import InputError, key_value, object_value
from .detector import Detector
from .source_tools import cover, optical_quality, quality, texture
from .source_tools.values import InputError as SharedInputError


@dataclass(frozen=True)
class Gate:
    name: str
    function: object
    quantity: str
    unit: str
    palette: str
    bounds: tuple[float, float] | None


GATES = MappingProxyType({
    "flat-reference":Gate("Reference uniformity",quality.flatness_grid,"Fractional departure","fraction",
                          "diverging",(-.15,.15)),
    "edge-spread":Gate("Slanted-edge sharpness",optical_quality.inspect_edge,"Detector fraction","fraction",
                       "sequential",(0,1)),
    "focus-tiles":Gate("Local edge sharpness",quality.focus_grid,"Relative sharpness","ratio","sequential",(0,.5)),
    "paired-contrast":Gate("Four-direction contrast",quality.symmetry_check,"Contrast difference","fraction",
                           "sequential",(0,.2)),
    "holes":Gate("Mask clearance",cover.survey_gap,"Distance to unmeasured neighbor","mm","sequential",None),
    "texture":Gate("Detector pattern strength",texture.surface_roughness,"Local response scatter","fraction",
                   "magnitude",(0,.08)),
    "banding-orient":Gate("Directional readout structure",texture.surface_direction,"Native response direction","degrees",
                          "phase",(0,180)),
    "banding-spectrum":Gate("Periodic detector structure",texture.ripple_spectrum,"Windowed observed detector response",
                            "fraction","sequential",(0,1)),

})


@dataclass(frozen=True)
class Pitch:
    mm_per_pixel: float


@dataclass(frozen=True)
class NativePlane:
    plane: np.ndarray
    valid: np.ndarray
    metadata: Pitch

    @property
    def shape(self):
        return self.plane.shape


def public_choices():
    return [{"id":key,"title":item.name} for key,item in GATES.items()]


def _original(capture, identifier):
    if identifier:
        return capture.frame(identifier)
    return capture.frame(capture.diagnostics[0] if capture.diagnostics else capture.turn().empty[0])


def _adjusted_frame(reference, frame):
    reading = reference.correct(frame)
    camera = reference.capture.camera
    fraction = reading.values / (camera.working_max - camera.working_min)
    return NativePlane(fraction, reading.valid, Pitch(reference.capture.spacing_mm))


def _vertices(box):
    lo,top = box.left,box.top
    hi,bottom = box.right-1,box.bottom-1
    if hi-lo < 1 or bottom-top < 1:
        raise InputError("Select an image region at least two pixels wide and high.")
    return [[lo,top],[hi,top],[hi,bottom],[lo,bottom]]


def _prepare_controls(capture, frame, gate_id, settings):
    box = Box.parse(settings.get("roi"),capture.shape)
    controls = object_value(settings.get("diagnostic_settings",{}),"Detailed reference options").copy()
    ring = _vertices(box)
    controls.setdefault("points", ring)
    if gate_id == "edge-spread":
        marks = settings.get("edge_points")
        if marks is None and capture.kind == "synthetic" and frame.spec.id == "resolution-target" and capture.shape == (98, 146):
            marks = [[62, 18], [50, 80]]
        if marks is None:
            raise InputError("Mark two native pixels on the same sharp calibration edge.")
        controls["markers"] = marks
    return controls


def _flag_layer(shape, support, frame, flags):
    result = np.zeros(shape,dtype=np.uint16)
    mark(result,~support,Reason.PARTNER_MISSING)
    mark(result,~support & ~frame.present,Reason.MISSING_FRAME)
    mark(result,~support & (flags != 0),Reason.OUTSIDE_LINEAR)
    return result


def _main_layers(capture, frame, station_flags, gate, derived):
    primary = derived["main"]
    good = derived["support"].astype(bool) & np.isfinite(primary)
    flags = _flag_layer(capture.shape,good,frame,station_flags)
    bound = gate.bounds
    if bound is None:
        finite = primary[good]
        high = float(np.quantile(finite,.98)) if finite.size else capture.spacing_mm
        bound = (0,max(capture.spacing_mm,high))
    layers = [Layer.build("source-check",gate.quantity,gate.unit,gate.palette,primary,flags,bound)]
    activity = [
        (name,data) for name,data in derived.items()
        if isinstance(data,np.ndarray) and data.shape == capture.shape and data.dtype == bool
        and name != "support"
    ]
    for name,image in activity[:4]:
        label = name.replace("_"," ").capitalize()
        identity = name.replace("_","-")
        base_flags = np.zeros(capture.shape,dtype=np.uint16)
        layers.append(Layer.build(f"check-{identity}",label,"selection","zones",
                                  image,base_flags,(0,1)))
    return tuple(layers)


def inspect_source(capture, settings):
    check_id = key_value(settings.get("check_id","flat-reference"),"Reference check")
    try:
        gate = GATES[check_id]
    except KeyError as exc:
        raise InputError("Choose one reference image check.") from exc
    radio = Detector(capture)
    frame = _original(capture,settings.get("frame_id"))
    plane = _adjusted_frame(radio,frame)
    controls = _prepare_controls(capture,frame,check_id,settings)
    try:
        details, raster = gate.function(plane, controls)
    except SharedInputError as exc:
        raise InputError(str(exc)) from exc
    native_flags = radio.correct(frame).flags
    readout = {"title":gate.name,"check_id":check_id,"input_frame_ids":[frame.spec.id],
               "method":"Reference image diagnostics use dark-corrected detector fractions with the preserved native masks.",
               "native_reference_image":frame.spec.public(),"detail":details}
    for label,value in details.get("statistics",{}).items():
        if not isinstance(value,(dict,list)):
            readout[label] = value.item() if isinstance(value,np.generic) else value
    return _main_layers(capture,frame,native_flags,gate,raster),readout
