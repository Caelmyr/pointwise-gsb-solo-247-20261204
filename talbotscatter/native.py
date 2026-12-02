"""The native 16-bit image and independently encoded support-mask format."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
import re
from types import MappingProxyType
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo
from zlib import error as ZipDataError

import numpy as np
from PIL import Image, UnidentifiedImageError

VERSION = "talbotscatter-capture/1"
MAX_ZIP = 28 * 1024**2
MAX_EXPANDED = 44 * 1024**2
MAX_EXPOSURES = 128
MAX_PIXELS = 80_000
RAW_MODES = frozenset({"I", "I;16", "I;16B", "I;16L"})
KEY = re.compile(r"^[a-z][a-z0-9_-]{0,39}$")


class InputError(ValueError):
    """The caller can correct the input and try again."""


def object_value(value, label):
    if not isinstance(value, dict):
        raise InputError(f"{label} must be an object.")
    return value


def string_value(value, label, length=100):
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"{label} is required.")
    cleaned = value.strip()
    if len(cleaned) > length or any(ord(ch) < 32 for ch in cleaned):
        raise InputError(f"{label} contains unsupported characters or is too long.")
    return cleaned


def key_value(value, label):
    text = string_value(value, label, 40)
    if not KEY.fullmatch(text):
        raise InputError(f"{label} must use lowercase letters, numbers, hyphens or underscores.")
    return text


def float_value(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise InputError(f"{label} needs a numeric value.")
    if not minimum <= value <= maximum or not math.isfinite(value):
        raise InputError(f"{label} must be between {minimum} and {maximum}.")
    return float(value)


def int_value(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int):
        raise InputError(f"{label} needs a whole number.")
    if not minimum <= value <= maximum:
        raise InputError(f"{label} must be between {minimum} and {maximum}.")
    return value


def points(value, shape, label="Point"):
    if not isinstance(value, list) or len(value) != 2:
        raise InputError(f"{label} needs column and row coordinates.")
    height, width = shape
    return (int_value(value[0], f"{label} column", 0, width - 1),
            int_value(value[1], f"{label} row", 0, height - 1))


def boolean_value(value, label):
    if type(value) is not bool:
        raise InputError(f"{label} must be true or false.")
    return value


def digest(data):
    return sha256(data).hexdigest()


def compact_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _reject_constant(name):
    raise InputError(f"A metadata number may not use {name}.")


def _unique_keys(items):
    record = {}
    for name, value in items:
        if name in record:
            raise InputError(f"Metadata repeats the key {name}.")
        record[name] = value
    return record


def read_json(data):
    try:
        return json.loads(data, parse_constant=_reject_constant, object_pairs_hook=_unique_keys)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise InputError("Metadata must contain valid UTF-8 JSON.") from exc


def _read_image(data, *, mask, shape, label):
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise InputError(f"{label} must contain PNG bytes.")
    # IHDR records native precision even when Pillow decodes as a generic I image.
    if len(data) < 29 or data[12:16] != b"IHDR":
        raise InputError(f"{label} has an invalid PNG header.")
    expected_bit_depth = 8 if mask else 16
    if data[24] != expected_bit_depth or data[25] != 0:
        variant = "8-bit grayscale" if mask else "16-bit grayscale"
        raise InputError(f"{label} must use {variant}, without an alpha channel.")
    try:
        with Image.open(BytesIO(data), formats=["PNG"]) as image:
            if image.size != (shape[1], shape[0]):
                raise InputError(f"{label} dimensions disagree with the declared grid.")
            if (mask and image.mode != "L") or (not mask and image.mode not in RAW_MODES):
                raise InputError(f"{label} has an incompatible grayscale encoding.")
            array = np.asarray(image).copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise InputError(f"{label} could not be decoded.") from exc
    if mask:
        if np.any((array != 0) & (array != 255)):
            raise InputError(f"{label} must contain only 0 and 255.")
        result = array != 0
    else:
        result = array.astype(np.uint16, copy=False)
    result.flags.writeable = False
    return result


def png_native(array):
    buffer = BytesIO()
    if array.dtype == bool:
        array = array.astype(np.uint8) * 255
    image = Image.fromarray(array)
    image.save(buffer, format="PNG", optimize=False, compress_level=6)
    return buffer.getvalue()


def zip_bytes(files):
    output = BytesIO()
    with ZipFile(output, mode="w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path, payload in sorted(files.items()):
            member = ZipInfo(path, date_time=(2020, 1, 1, 0, 0, 0))
            member.compress_type = ZIP_DEFLATED
            member.external_attr = 0o100644 << 16
            archive.writestr(member, payload, compresslevel=6)
    return output.getvalue()



ROLES = frozenset({"covered", "empty", "specimen", "diagnostic"})
TURNS = frozenset({"fit", "witness", "sensitivity"})
MIN_STEPS = 5
MAX_STEPS = 12
MAX_SERIES = 12
ANGLE_LIMIT = 180.0


def check_hash(value, label):
    result = string_value(value, label, 64)
    if not re.fullmatch(r"[a-f0-9]{64}", result):
        raise InputError(f"{label} must be a lowercase SHA-256 digest.")
    return result


def rows_value(value, label, minimum, maximum):
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        raise InputError(f"{label} must contain {minimum} through {maximum} entries.")
    return value


@dataclass(frozen=True)
class Camera:
    floor: int
    ceiling: int
    working_min: int
    working_max: int
    empty_min_adu: float
    noise_adu: float

    @classmethod
    def parse(cls, document):
        raw = object_value(document, "Detector limits")
        low = int_value(raw.get("floor_adu"), "Detector floor", 0, 65530)
        high = int_value(raw.get("ceiling_adu"), "Detector ceiling", low + 4, 65535)
        safe_min = int_value(raw.get("linear_min_adu"), "Lower calibrated code", low + 1, high - 2)
        safe_max = int_value(raw.get("linear_max_adu"), "Upper calibrated code", safe_min + 1, high - 1)
        signal = float_value(raw.get("empty_min_adu"), "Minimum empty signal", 1, (high - low) / 2)
        noise = float_value(raw.get("read_noise_adu"), "Covered-frame noise", .05, max(1, signal))
        return cls(low, high, safe_min, safe_max, signal, noise)

    def public(self):
        return {
            "floor_adu": self.floor, "ceiling_adu": self.ceiling,
            "linear_min_adu": self.working_min, "linear_max_adu": self.working_max,
            "empty_min_adu": self.empty_min_adu, "read_noise_adu": self.noise_adu,
        }


@dataclass(frozen=True)
class Grid:
    width: int
    height: int
    pitch_mm: float
    origin: tuple
    detector: str
    datum: str

    @classmethod
    def parse(cls, document):
        raw = object_value(document, "Image grid")
        width = int_value(raw.get("width"), "Native width", 2, 384)
        height = int_value(raw.get("height"), "Native height", 2, 384)
        if width * height > MAX_PIXELS:
            raise InputError("The native detector grid exceeds 80,000 pixels.")
        pitch = float_value(raw.get("pitch_mm"), "Native pixel pitch (mm)", 1e-5, 100)
        origin = rows_value(raw.get("origin_mm"), "Detector datum coordinate", 2, 2)
        xy = tuple(float_value(value, "Coordinate (mm)", -1e5, 1e5) for value in origin)
        detector = key_value(raw.get("detector_id"), "Detector ID")
        datum = key_value(raw.get("datum_id"), "Registration datum")
        return cls(width, height, pitch, xy, detector, datum)

    @property
    def shape(self):
        return self.height, self.width

    def public(self):
        return {"width": self.width, "height": self.height, "pitch_mm": self.pitch_mm,
                "origin_mm": list(self.origin), "detector_id": self.detector, "datum_id": self.datum}


@dataclass(frozen=True)
class FrameSpec:
    id: str
    role: str
    label: str
    phase_rad: float | None
    seconds: float
    raw_hash: str
    support_hash: str

    @classmethod
    def parse(cls, document):
        row = object_value(document, "Frame metadata")
        identity = key_value(row.get("id"), "Frame ID")
        role = string_value(row.get("role"), "Frame role")
        if role not in ROLES:
            raise InputError(f"Frame {identity} has an unsupported optical role.")
        label = string_value(row.get("label"), "Frame name")
        phase = row.get("phase_rad")
        if role in {"empty", "specimen"}:
            phase = float_value(phase, "Recorded phase (rad)", -32 * math.pi, 32 * math.pi)
        elif phase is not None:
            raise InputError("Non-phase calibration originals do not have grating phase.")
        seconds = float_value(row.get("seconds"), "Capture clock (s)", 0, 86400)
        raw_hash = check_hash(row.get("raw_sha256"), "Original frame digest")
        support_hash = check_hash(row.get("support_sha256"), "Original mask digest")
        return cls(identity, role, label, phase, seconds, raw_hash, support_hash)

    @property
    def raw_path(self):
        return f"frames/{self.id}.png"

    @property
    def support_path(self):
        return f"masks/{self.id}.png"

    def public(self):
        return {"id": self.id, "role": self.role, "label": self.label, "phase_rad": self.phase_rad,
                "seconds": self.seconds, "raw_sha256": self.raw_hash, "support_sha256": self.support_hash}


@dataclass(frozen=True)
class Frame:
    spec: FrameSpec
    raw: np.ndarray
    present: np.ndarray
    raw_png: bytes
    support_png: bytes

    def observation(self, col, row):
        present = bool(self.present[row, col])
        return {"column": col, "row": row, "present": present,
                "adu": int(self.raw[row, col]) if present else None, "frame_id": self.spec.id}


@dataclass(frozen=True)
class Turn:
    id: str
    title: str
    role: str
    angle_deg: float
    sensitivity: float
    empty: tuple[str, ...]
    specimen: tuple[str, ...]

    @classmethod
    def parse(cls, document, frames):
        row = object_value(document, "Phase turn")
        name = key_value(row.get("id"), "Turn ID")
        title = string_value(row.get("label"), "Turn name")
        role = string_value(row.get("role"), "Turn role")
        if role not in TURNS:
            raise InputError(f"Select a supported turn role for {name}.")
        angle = float_value(row.get("angle_deg"), "Grating direction (deg)", 0, ANGLE_LIMIT)
        if angle == ANGLE_LIMIT:
            raise InputError("The physical grating direction is in [0°, 180°).")
        q = float_value(row.get("sensitivity"), "Relative sensitivity", .001, 20)
        empty = cls._series(row.get("empty"), frames, "empty", name)
        specimen = cls._series(row.get("specimen"), frames, "specimen", name)
        return cls(name, title, role, angle, q, empty, specimen)

    @staticmethod
    def _series(value, frames, role, turn_name):
        items = rows_value(value, f"{turn_name} {role} phase series", MIN_STEPS, MAX_STEPS)
        keys = tuple(key_value(item, f"{turn_name} phase original") for item in items)
        if len(set(keys)) != len(keys):
            raise InputError(f"Turn {turn_name} repeats a {role} phase original.")
        if any(key not in frames or frames[key].spec.role != role for key in keys):
            raise InputError(f"Turn {turn_name} references an original with a different optical role.")
        phases = np.asarray([frames[key].spec.phase_rad for key in keys])
        design = np.column_stack((np.ones(len(keys)), np.cos(phases), np.sin(phases)))
        if np.linalg.cond(design) > 40:
            raise InputError(f"Recorded {role} positions for {turn_name} do not span a phase turn.")
        clock = [frames[key].spec.seconds for key in keys]
        if any(second <= first for first, second in zip(clock, clock[1:])):
            raise InputError(f"Turn {turn_name} needs monotonic acquisition times for {role} originals.")
        return keys

    def public(self):
        return {"id": self.id, "label": self.title, "role": self.role, "angle_deg": self.angle_deg,
                "sensitivity": self.sensitivity, "empty": list(self.empty), "specimen": list(self.specimen)}


@dataclass(frozen=True)
class Capture:
    title: str
    specimen_id: str
    revision: str
    kind: str
    grid: Grid
    camera: Camera
    turns: dict
    exposures: dict
    dark: tuple[str, ...]
    diagnostics: tuple[str, ...]
    input_hash: str

    @property
    def shape(self):
        return self.grid.shape

    @property
    def origin_mm(self):
        return self.grid.origin

    @property
    def spacing_mm(self):
        return self.grid.pitch_mm

    @property
    def code_min(self):
        return self.camera.floor

    @property
    def code_max(self):
        return self.camera.ceiling

    def frame(self, identity):
        key_value(identity, "Frame ID")
        if identity not in self.exposures:
            raise InputError("Choose a native original from this study.")
        return self.exposures[identity]

    def turn(self, identity=None):
        if identity is None:
            return next(iter(self.turns.values()))
        key_value(identity, "Turn ID")
        if identity not in self.turns:
            raise InputError("Choose a phase turn from this study.")
        return self.turns[identity]

    def public(self):
        return {
            "title": self.title, "specimen_id": self.specimen_id, "revision": self.revision,
            "kind": self.kind, "grid": self.grid.public(), "camera": self.camera.public(),
            "dark": list(self.dark), "diagnostics": list(self.diagnostics), "turns": [turn.public() for turn in self.turns.values()],
            "frames": [frame.spec.public() for frame in self.exposures.values()],
            "sha256": self.input_hash,
        }

    def manifest(self):
        result = self.public()
        del result["sha256"]
        return {"format": VERSION} | result


def inspect_members(content, limit=MAX_ZIP):
    if not isinstance(content, bytes) or len(content) > limit:
        raise InputError("The native study exceeds its archive size limit.")
    try:
        with ZipFile(BytesIO(content)) as archive:
            members = archive.infolist()
            names = [member.filename for member in members]
            if len(names) > MAX_EXPOSURES * 2 + 4 or len(names) != len(set(names)):
                raise InputError("The study archive repeats a member or has too many members.")
            if sum(member.file_size for member in members) > MAX_EXPANDED:
                raise InputError("Expanded originals exceed the native archive size limit.")
            for member in members:
                if member.is_dir() or member.flag_bits & 1:
                    raise InputError("Native study members must be directly readable files.")
                file_type = (member.external_attr >> 16) & 0o170000
                if file_type not in (0, 0o100000):
                    raise InputError("Archive entries must be regular files.")
                if not re.fullmatch(r"[a-z0-9][a-z0-9_./-]{0,125}", member.filename):
                    raise InputError("Archive entry names must be simple relative paths.")
                if any(part in {"", ".", ".."} for part in member.filename.split("/")):
                    raise InputError("Archive entry paths cannot carry relative or empty components.")
            allowed = {"capture.json"}
            specs = _read_specs(archive)
            for spec in specs:
                allowed.update((spec.raw_path, spec.support_path))
            if set(names) != allowed:
                raise InputError("Archive paths must match the complete inventory in capture.json.")
            return {name: archive.read(name) for name in names}
    except (OSError, BadZipFile, ZipDataError, KeyError, NotImplementedError, RuntimeError) as exc:
        raise InputError("The native study is not a readable ZIP archive.") from exc


def _metadata(data):
    document = object_value(read_json(data), "Capture metadata")
    if document.get("format") != VERSION:
        raise InputError("This archive is not a TalbotScatter native capture.")
    return document


def _frame_specs(document):
    return [FrameSpec.parse(row) for row in rows_value(document.get("frames"), "Native frame inventory",
                                                       MIN_STEPS * 2 + 2, MAX_EXPOSURES)]


def _read_specs(archive):
    info = archive.getinfo("capture.json")
    if info.file_size > 256 * 1024:
        raise InputError("Native capture metadata exceeds its size limit.")
    return _frame_specs(_metadata(archive.read(info)))


def _load_frames(files, document, grid):
    records = {}
    for spec in _frame_specs(document):
        if spec.id in records:
            raise InputError(f"Frame identity {spec.id} is duplicated.")
        raw = files[spec.raw_path]
        mask = files[spec.support_path]
        if digest(raw) != spec.raw_hash or digest(mask) != spec.support_hash:
            raise InputError(f"Original or support mask bytes changed for {spec.id}.")
        raw_values = _read_image(raw, mask=False, shape=grid.shape, label=spec.id)
        present = _read_image(mask, mask=True, shape=grid.shape, label=f"{spec.id} support")
        records[spec.id] = Frame(spec, raw_values, present, raw, mask)
    return records


def _read_turns(raw, frames, darks):
    turns = {}
    used = set(darks)
    for metadata in rows_value(raw, "Phase turns", 1, MAX_SERIES):
        turn = Turn.parse(metadata, frames)
        if turn.id in turns:
            raise InputError(f"Turn identity {turn.id} is duplicated.")
        all_frames = set(turn.empty + turn.specimen)
        if used & all_frames:
            raise InputError(f"Turn {turn.id} reuses an original already declared at another condition.")
        turns[turn.id] = turn
        used.update(all_frames)
    if used != set(frames):
        raise InputError("Every native original must be assigned to a turn or the covered reference.")
    return turns


def _read_darks(raw, frames):
    darks = tuple(key_value(key, "Covered frame ID")
                  for key in rows_value(raw, "Covered reference frames", 2, 12))
    if len(set(darks)) != len(darks) or any(key not in frames for key in darks):
        raise InputError("Covered references must refer to distinct originals in this study.")
    if any(frames[key].spec.role != "covered" for key in darks):
        raise InputError("The covered-reference inventory contains an illuminated original.")
    seconds = [frames[key].spec.seconds for key in darks]
    if any(second <= first for first, second in zip(seconds, seconds[1:])):
        raise InputError("Covered references must be sorted by their acquisition times.")
    return darks


def _read_diagnostics(raw, frames):
    keys = tuple(key_value(key, "Detector diagnostic frame ID")
                 for key in rows_value(raw, "Detector diagnostic frames", 0, 16))
    if len(set(keys)) != len(keys):
        raise InputError("Use each physical detector diagnostic original once.")
    if any(key not in frames or frames[key].spec.role != "diagnostic" for key in keys):
        raise InputError("Detector diagnostics must reference distinct non-phase calibration originals.")
    return keys


def parse_capture(content):
    files = inspect_members(content)
    document = _metadata(files["capture.json"])
    title = string_value(document.get("title"), "Study title")
    specimen = key_value(document.get("specimen_id"), "Specimen ID")
    revision = key_value(document.get("revision"), "Acquisition ID")
    kind = string_value(document.get("kind"), "Study provenance")
    if kind not in {"synthetic", "observed"}:
        raise InputError("Study provenance must be synthetic or observed.")
    grid = Grid.parse(document.get("grid"))
    camera = Camera.parse(document.get("camera"))
    frames = _load_frames(files, document, grid)
    darks = _read_darks(document.get("dark"), frames)
    diagnostics = _read_diagnostics(document.get("diagnostics", []), frames)
    turns = _read_turns(document.get("turns"), frames, darks + diagnostics)
    return Capture(title, specimen, revision, kind, grid, camera, MappingProxyType(turns),
                   MappingProxyType(frames), darks, diagnostics, digest(content))
