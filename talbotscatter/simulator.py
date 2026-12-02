"""Numerical teaching exercises with separately generated detector PNGs and masks."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import erf

from .native import InputError, VERSION, compact_json, digest, png_native, zip_bytes

SHAPE = (98, 146)
NOMINAL_STEPS = np.array((.07, .83, 1.75, 2.47, 3.26, 4.12, 4.77, 5.76))


@dataclass(frozen=True)
class Scene:
    revision: str
    label: str
    short_name: str
    random_seed: int
    repeat: bool
    turns: tuple


@dataclass(frozen=True)
class Condition:
    identity: str
    title: str
    angle: float
    sensitivity: float
    role: str


TURN_LIST = (
    Condition("north-00", "Native x · 0°", 0, 1.0, "fit"),
    Condition("diagonal-45", "First diagonal · 45°", 45, 1.0, "fit"),
    Condition("north-90", "Native y · 90°", 90, 1.0, "fit"),
    Condition("diagonal-135", "Second diagonal · 135°", 135, 1.0, "fit"),
    Condition("witness-24", "Independent witness · 24°", 24, 1.0, "witness"),
    Condition("low-sensitivity", "Lower sensitivity · 0°", 0, .54, "sensitivity"),
)
SCENES = (
    Scene("initial", "Woven laminate · primary exposure", "Primary scan", 48191, False, TURN_LIST),
    Scene("repeat", "Woven laminate · independent return", "Independent return", 48202, True,
          (TURN_LIST[0], TURN_LIST[1], TURN_LIST[2], TURN_LIST[4])),
)


@dataclass(frozen=True)
class Specimen:
    transmission: np.ndarray
    differential_phase: np.ndarray
    weak: np.ndarray
    strong: np.ndarray
    axis_deg: np.ndarray
    correlation: np.ndarray


def _position():
    h, w = SHAPE
    row, col = np.indices(SHAPE)
    x = (col - (w - 1) * .5) / (w * .5)
    y = (row - (h - 1) * .5) / (h * .5)
    return row, col, x, y


def _ellipse(x, y, cx, cy, a, b, angle):
    angle = np.deg2rad(angle)
    cx = x - cx
    cy = y - cy
    xx = cx * np.cos(angle) + cy * np.sin(angle)
    yy = -cx * np.sin(angle) + cy * np.cos(angle)
    return (xx / a) ** 2 + (yy / b) ** 2 < 1


def specimen_planes(repeat):
    _, _, x, y = _position()
    plate = (abs(x) < .84) & (abs(y) < .78)
    bundle = _ellipse(x, y, -.34, -.13, .41, .19, -32)
    crossed = _ellipse(x, y, .33, .12, .39, .23, 33)
    left_weave = (np.cos(27 * x + 18 * y) > -.24) & bundle
    right_weave = (np.cos(24 * x - 13 * y) > -.53) & crossed
    inclusion = _ellipse(x, y, .03, .47, .22, .15, -5)
    ring = _ellipse(x, y, .45, -.41, .25, .19, 9) & ~_ellipse(x, y, .45, -.41, .19, .13, 9)
    mist = _ellipse(x, y, .13, -.03, .37, .30, 8)
    tension = _ellipse(x, y, -.58, .39, .22, .16, 0)
    trans = .965 - .125 * plate - .055 * bundle - .05 * crossed - .33 * inclusion - .065 * ring
    trans += .006 * np.cos(9 * x + y) * plate
    phase = (.21 * np.sin(3 * x + 2.5 * y) + .05 * np.cos(10 * x)) * plate
    phase += .37 * ring - .53 * inclusion + .13 * (left_weave != right_weave)
    phase += tension * (.85 + .75 * np.sin(3 * x - 5 * y))
    weak = .024 + .052 * plate + .075 * mist + .15 * ring + .20 * inclusion
    strong = weak + .345 * bundle + .45 * crossed + .37 * left_weave + .31 * right_weave
    anisotropy_dir = np.where(crossed, 112 + 7 * y, np.where(bundle, 28 + 8 * x, 5 + 31 * y))
    qlength = .66 + .87 * inclusion + .62 * ring + .44 * bundle + .28 * crossed
    if repeat:
        changed = _ellipse(x, y, .31, .14, .14, .14, -20)
        trans -= .032 * changed
        phase += .075 * changed
        strong += .10 * changed
    return Specimen(trans, phase, weak, strong, anisotropy_dir, qlength)


def _dark_values(second):
    row, col, x, y = _position()
    ridge = (row > 75) & (col < 36)
    return 938 + 21 * np.sin(4 * x) + 33 * y + second * (.105 + 1.25 * ridge)


def _envelopes(condition, scene, specimen):
    _, _, x, y = _position()
    orientation = condition.angle
    q = condition.sensitivity
    beam = 29_000 + 4460 * np.sin(2.6 * x - .25) + 1860 * np.cos(3.1 * y + .8 * x)
    beam += 260 * np.cos(x * 19)
    if scene.repeat:
        beam *= 1.018 + .008 * np.sin(3.8 * y)
    phase0 = .57 * x - .67 * y + .09 * np.cos(x * 21 - y * 13)
    phase0 += np.deg2rad(orientation) * .21 + .26 * scene.repeat
    ref_v = .325 + .041 * np.cos(x * 3.2 + y * 2.7)
    ref_v *= 1 - .12 * (q - 1)
    angle_delta = np.deg2rad(orientation - specimen.axis_deg)
    anis = specimen.weak + (specimen.strong - specimen.weak) * np.square(np.cos(angle_delta))
    # This bounded response gives a smooth relative scan, without calibrating physical size.
    relative_sensitivity = (-np.expm1(-q * specimen.correlation)) / (-np.expm1(-specimen.correlation))
    scatter = anis * relative_sensitivity
    if condition.role == "witness":
        local = _ellipse(x, y, -.58, .39, .22, .16, 0)
        scatter = scatter + local * (.117 + .042 * x)
    return beam, phase0, ref_v, scatter


def _support(condition, index, role, scene):
    row, col, x, y = _position()
    valid = np.ones(SHAPE, dtype=bool)
    valid[0] = False
    valid[-1] = False
    valid[:, 0] = False
    valid[:, -1] = False
    valid &= ~_ellipse(x, y, -.80, -.62, .05, .12, -10)
    if role == "covered":
        if index == 0:
            valid &= ~_ellipse(x, y, .72, -.61, .07, .18, 9)
        elif index == 2:
            valid &= ~_ellipse(x, y, .75, -.62, .08, .16, 6)
        return valid
    position = .64 if scene.repeat else .72
    if index in (0, 2, 5, 6):
        valid &= ~_ellipse(x, y, position, .51, .095, .155, 6)
    if role == "empty" and index % 3 == 0:
        valid &= ~_ellipse(x, y, -.56, -.27, .09, .06, -19)
    if role == "specimen" and index % 4 == 1:
        valid &= ~_ellipse(x, y, .54, -.53, .10, .08, 32)
    if condition.angle in (45, 135) and index in (3, 4, 5, 7):
        valid[(row > 66) & (row < 77) & (col > 13) & (col < 29)] = False
    return valid


def _intensity(condition, specimen, scene, rng, role, index, second, phase):
    beam, phase0, ref_v, scatter = _envelopes(condition, scene, specimen)
    phase_map = phase0.copy()
    amplitude = ref_v.copy()
    mean = beam.copy()
    if role == "specimen":
        mean *= specimen.transmission
        amplitude *= np.exp(-scatter)
        phase_map += condition.sensitivity * specimen.differential_phase
    shot = mean * (1 + amplitude * np.cos(phase + phase_map))
    shot += mean * .0010 * np.cos(2 * phase + phase_map * .7)
    values = _dark_values(second) + shot + rng.normal(0, 9.2, size=SHAPE)
    row, col, _, _ = _position()
    if index in (2, 4) and condition.angle == 0:
        values[(row > 64) & (row < 68) & (col > 114) & (col < 119)] = 65535
    return _digitize(values)


def _digitize(raster):
    return np.rint(raster).clip(0, 65535).astype(np.uint16)


class Recording:
    def __init__(self, scene):
        self.scene = scene
        self.specimen = specimen_planes(scene.repeat)
        self.random = np.random.default_rng(scene.random_seed)
        self.frames = []
        self.members = {}

    def record(self, identity, role, label, second, phase, raw, mask):
        original = png_native(raw)
        support = png_native(mask)
        self.members[f"frames/{identity}.png"] = original
        self.members[f"masks/{identity}.png"] = support
        name = {"id": identity, "label": label, "role": role, "phase_rad": phase, "seconds": second,
                "raw_sha256": digest(original), "support_sha256": digest(support)}
        self.frames.append(name)
        return identity

    def covered(self, latest):
        ids = []
        for index, second in enumerate((0., latest * .51, latest)):
            raw = _digitize(_dark_values(second) + self.random.normal(0, 4., size=SHAPE))
            mask = _support(None, index, "covered", self.scene)
            name = self.record(f"covered-{index + 1}", "covered", f"Covered reference {index + 1}",
                               second, None, raw, mask)
            ids.append(name)
        return ids

    def resolution_target(self):
        row, col, x, y = _position()
        second = 47.0
        offset = 65.5 - .194 * row
        apparent = (1 + erf((col - offset) / 1.18)) * .5
        count = 21340 + apparent * 11900
        periodic = (col > 86) & (row > 19) & (row < 82)
        count += 950 * np.cos(2 * np.pi * (col + .082 * row) / 9.9) * periodic
        count += (21 * row + 441 * np.cos(2 * x) + 136 * y)
        native = _digitize(count + _dark_values(second) + self.random.normal(0, 11., size=SHAPE))
        support = np.ones(SHAPE, dtype=bool)
        support[:2] = False
        support[-2:] = False
        support[:, :2] = False
        support[:, -2:] = False
        support[76:84, 98:109] = False
        return self.record("resolution-target", "diagnostic", "Detector resolution edge and strip target",
                           second, None, native, support)

    def turn(self, condition, sequence_number):
        result = {"id": condition.identity, "label": condition.title, "role": condition.role,
                  "angle_deg": float(condition.angle), "sensitivity": condition.sensitivity}
        for shift, role in enumerate(("empty", "specimen")):
            fitted_phases = NOMINAL_STEPS + .029 * self.random.normal(0, 1, len(NOMINAL_STEPS))
            fitted_phases += shift * .047 + sequence_number * .017
            records = []
            for index, phase in enumerate(fitted_phases):
                second = 3.0 + sequence_number * 24 + shift * 11 + index
                raw = _intensity(condition, self.specimen, self.scene, self.random, role, index, second, phase)
                mask = _support(condition, index, role, self.scene)
                identity = f"{condition.identity}-{role}-{index + 1}"
                title = f"{condition.title}, {role} phase {index + 1}"
                records.append(self.record(identity, role, title, second, float(phase), raw, mask))
            result[role] = records
        return result

    def finish(self):
        darks = self.covered(len(self.scene.turns) * 24.)
        diagnostics = [self.resolution_target()]
        turns = [self.turn(condition, index) for index, condition in enumerate(self.scene.turns)]
        document = {
            "format": VERSION, "title": self.scene.label, "kind": "synthetic",
            "specimen_id": "woven-laminate", "revision": self.scene.revision,
            "grid": {"width": SHAPE[1], "height": SHAPE[0], "pitch_mm": .125, "origin_mm": [0., 0.],
                     "detector_id": "teaching-detector", "datum_id": "weave-registration"},
            "camera": {"floor_adu": 0, "ceiling_adu": 65535, "linear_min_adu": 1250,
                       "linear_max_adu": 59000, "empty_min_adu": 850., "read_noise_adu": 6.0},
            "frames": self.frames, "dark": darks, "diagnostics": diagnostics, "turns": turns,
        }
        self.members["capture.json"] = compact_json(document)
        return zip_bytes(self.members)


@lru_cache(maxsize=2)
def capture_bytes(revision):
    scene = next((item for item in SCENES if item.revision == revision), None)
    if scene is None:
        raise InputError("Choose a recognized numerical teaching exposure.")
    return Recording(scene).finish()
