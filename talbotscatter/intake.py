"""Assemble a native teaching bundle from independently supplied image files."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePosixPath
import re
from zipfile import BadZipFile, ZipFile
from zlib import error as ZipError

import numpy as np

from .native import (InputError, MAX_EXPANDED, MAX_EXPOSURES, MAX_ZIP, VERSION, compact_json,
                     digest, key_value, object_value, parse_capture, read_json, zip_bytes)

SPEC = "talbotscatter-source-packet/1"
ASSEMBLY_PATH = "setup.json"
FORMATS = re.compile(r"(?i)^[\w ./-]{1,180}\.png$")


def _positive_site(frame):
    return {"observed_pixels":int(np.count_nonzero(frame.present)),
            "grid_pixels":int(frame.present.size)}


def _path(value):
    if not isinstance(value,str) or not FORMATS.fullmatch(value) or "\\" in value:
        raise InputError("Name each original and each mask with a relative PNG path.")
    source = PurePosixPath(value)
    if not source.parts or source.is_absolute() or any(x in {"",".",".."} for x in value.split("/")):
        raise InputError("Native input paths must not escape the source packet.")
    return value


def _inventory(archive):
    files = archive.infolist()
    if len(files) > 2*MAX_EXPOSURES+1:
        raise InputError("The source packet contains too many image files.")
    if sum(item.file_size for item in files) > MAX_EXPANDED:
        raise InputError("The assembled source packet would exceed the decompression budget.")
    names = {entry.filename for entry in files}
    if len(names) != len(files):
        raise InputError("A source ZIP cannot repeat member paths.")
    if any(entry.is_dir() or entry.flag_bits & 1 for entry in files):
        raise InputError("Provide a ZIP of files with no encryption or directory entries.")
    if ASSEMBLY_PATH not in names or archive.getinfo(ASSEMBLY_PATH).file_size > 90_000:
        raise InputError("Place a concise setup.json in the root of the source ZIP.")
    return names


@dataclass(frozen=True)
class SourcePair:
    identity: str
    source_path: str
    mask_path: str
    declaration: dict

    @classmethod
    def read(cls,value):
        row = object_value(value,"Source declaration")
        identity = key_value(row.get("id"),"Native frame ID")
        raw = _path(row.get("original"))
        cover = _path(row.get("mask"))
        fields = {key:val for key,val in row.items() if key not in
                  {"original","mask","raw_sha256","support_sha256"}}
        if raw == cover:
            raise InputError(f"{identity} requires a separate original and mask file.")
        return cls(identity,raw,cover,fields)

    def declaration_with_checksums(self, original, mask):
        return self.declaration | {"raw_sha256":digest(original),"support_sha256":digest(mask)}

    def receipt(self, frame):
        return {"id":self.identity,"source_path":self.source_path,"mask_path":self.mask_path,
                "original_sha256":frame.spec.raw_hash,"mask_sha256":frame.spec.support_hash,
                "role":frame.spec.role,"phase_rad":frame.spec.phase_rad,"seconds":frame.spec.seconds} | _positive_site(frame)


def _read_setup(archive, names):
    source = object_value(read_json(archive.read(ASSEMBLY_PATH)),"Assembly setup")
    if source.get("format") != SPEC:
        raise InputError(f"Unknown setup format. Expected {SPEC}.")
    if not isinstance(source.get("frames"),list) or not 1 <= len(source["frames"]) <= MAX_EXPOSURES:
        raise InputError(f"Set up between 1 and {MAX_EXPOSURES} original and mask pairs.")
    pairs = tuple(SourcePair.read(packed) for packed in source["frames"])
    if len({one.identity for one in pairs}) != len(pairs):
        raise InputError("Assign each imported image a different frame ID.")
    originals = {item.source_path for item in pairs}
    masks = {item.mask_path for item in pairs}
    # A manifest may reference the same deliberately supplied bench mask for several
    # images. Raw files remain independent assets and cannot be cross-used as covers.
    if len(originals) != len(pairs) or (originals & masks):
        raise InputError("Use a separate acquired source image for every exposure.")
    if names != originals | masks | {ASSEMBLY_PATH}:
        raise InputError("Every source-pack member must match one declared original or support mask.")
    native = {key:value for key,value in source.items() if key not in {"format","frames","version"}}
    return native,pairs


def _make_native(archive, declaration, pairs):
    files = {}
    headers = []
    for pair in pairs:
        original = archive.read(pair.source_path)
        support = archive.read(pair.mask_path)
        headers.append(pair.declaration_with_checksums(original,support))
        files[f"frames/{pair.identity}.png"] = original
        files[f"masks/{pair.identity}.png"] = support
    files["capture.json"] = compact_json(declaration | {"format":VERSION,"frames":headers})
    native = zip_bytes(files)
    # The canonical parser checks dimensions, observed range, PNG modes and mask
    # values before anything can enter the persistent library.
    return native,parse_capture(native)


def _capabilities(capture):
    groups = {role: [] for role in ("fit", "witness", "sensitivity")}
    for turn in capture.turns.values():
        groups[turn.role].append(turn.id)
    return {"covered_references": list(capture.dark), "diagnostic_originals": list(capture.diagnostics), "turns_by_role": groups,
            "matching_datum": capture.grid.datum, "provenance": capture.kind,
            "note": "Each pixel's usable phase span is checked after reading the original masks."}


@dataclass(frozen=True)
class Assembled:
    native_bytes: bytes
    native: object
    input_sha256: str
    pairs: tuple[SourcePair, ...]

    def public(self):
        return {"assembled_sha256":self.native.input_hash,"source_packet_sha256":self.input_sha256,
                "capture":self.native.public(),"checks":_capabilities(self.native),
                "originals":[pair.receipt(self.native.frame(pair.identity)) for pair in self.pairs]}


def assemble(source_bytes):
    if not source_bytes or len(source_bytes) > MAX_ZIP:
        raise InputError("Choose a source ZIP of at most 28 MiB.")
    try:
        with ZipFile(BytesIO(source_bytes),mode="r") as archive:
            setup,pairs = _read_setup(archive,_inventory(archive))
            native,capture = _make_native(archive,setup,pairs)
    except (BadZipFile, OSError, EOFError, RuntimeError, NotImplementedError, ZipError) as exc:
        raise InputError("The selected source ZIP or one of its PNG entries could not be read.") from exc
    return Assembled(native,capture,digest(source_bytes),pairs)


def source_packet(capture):
    """Export individually named originals and independently encoded masks."""
    header = capture.manifest()
    members = {}
    declarations = []
    for frame in capture.exposures.values():
        item = frame.spec.public()
        keep = {"id", "label", "role", "phase_rad", "seconds"}
        record = {key: val for key, val in item.items() if key in keep}
        data = f"images/{frame.spec.id}.png"
        mask = f"coverage/{frame.spec.id}.png"
        members[data], members[mask] = frame.raw_png, frame.support_png
        declarations.append(record | {"original": data, "mask": mask})
    packed = header | {"format": SPEC, "frames": declarations}
    members[ASSEMBLY_PATH] = compact_json(packed)
    return zip_bytes(members)
