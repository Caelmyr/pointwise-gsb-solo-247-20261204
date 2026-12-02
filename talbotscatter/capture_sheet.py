"""Contact sheets and native acquisition manifests used when reviewing an original set."""

from dataclasses import dataclass
from collections import defaultdict
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .display import paint
from .geometry import Box
from .layers import Layer, Reason, finite_stats, mark
from .native import InputError, int_value, compact_json, digest, zip_bytes
from .reporting import csv_table


PALE = (205,218,235)
MUTED = (141,158,183)
INK = (17,21,34)
TILE = (25,31,49)
EDGE = (53,66,89)


@dataclass(frozen=True)
class ImageCard:
    frame: object
    selection: object
    base_flags: np.ndarray
    total: int
    supported: int
    minimum_code: int
    maximum_code: int

    @classmethod
    def original(cls, frame, capture, roi):
        selection = roi.mask(capture.shape)
        occupied = selection & frame.present
        flags = np.zeros(capture.shape,dtype=np.uint16)
        mark(flags,~selection,Reason.OUTSIDE_REGION)
        mark(flags,~frame.present,Reason.MISSING_FRAME)
        return cls(frame,selection,flags,roi.pixel_count,int(occupied.sum()),capture.code_min,capture.code_max)

    def record(self):
        spec = self.frame.spec
        values = self.frame.raw[self.base_flags == 0]
        report = {"id":spec.id,"title":spec.label,"role":spec.role,"phase_rad":spec.phase_rad,
                  "raw_sha256":spec.raw_hash,"support_sha256":spec.support_hash,"checked_pixels":self.total,
                  "observed_pixels":self.supported,"support_fraction":self.supported/self.total,
                  "floor_count":int(np.count_nonzero(values==self.minimum_code)),
                  "ceiling_count":int(np.count_nonzero(values==self.maximum_code)),
                  "detector_counts":finite_stats(values)}
        return report

    def image(self, crop):
        export = Layer.build("image-card","Retained detector pixels","ADU","gray",
                             self.frame.raw,self.base_flags,(self.minimum_code,self.maximum_code))
        region = crop.slices()
        return Image.fromarray(paint(export)[region])


def _columns_and_rows(count,columns):
    across = min(count,columns)
    down = (count+across-1)//across
    return across,down


def _available(capture,ids):
    if ids is None:
        selected = list(capture.exposures.values())[:24]
    else:
        if not isinstance(ids,list) or not 1 <= len(ids) <= 55:
            raise InputError("Choose one to fifty-five native images for a contact sheet.")
        selected = [capture.frame(key) for key in ids]
    if len({frame.spec.id for frame in selected}) != len(selected):
        raise InputError("Contact sheets should use each native image at most once.")
    return selected


def _text(canvas,position,text,color=PALE,font=None):
    text = str(text).encode("ascii",errors="replace").decode("ascii")
    canvas.text(position,text,fill=color,font=font)


def _card_footer(card):
    spec = card.frame.spec
    stem = f"{card.supported:,}/{card.total:,} px"
    if spec.phase_rad is not None:
        stem += f" | phase {spec.phase_rad:+.2f} rad"
    return stem


def _draw_sheet(capture, cards, crop, columns):
    width,height = crop.right-crop.left,crop.bottom-crop.top
    across,count = _columns_and_rows(len(cards),columns)
    tile_w,tile_h = 239, max(90,int(214*height/width))+58
    tile_h = min(246,tile_h)
    gap,padding,header = 11,14,60
    size = (padding*2+across*tile_w+(across-1)*gap, header+padding+count*tile_h+(count-1)*gap)
    if size[0]*size[1] > 5_000_000:
        raise InputError("Choose a wider contact sheet or fewer source images.")
    image = Image.new("RGB",size,INK)
    canvas = ImageDraw.Draw(image)
    title,regular = ImageFont.load_default(size=14),ImageFont.load_default(size=11)
    _text(canvas,(padding,18),capture.title,(223,242,241),title)
    x0,y0,x1,y1 = crop.as_list()
    line = f"{capture.kind} | ROI ({x0},{y0}) to ({x1},{y1}) exclusive | {capture.spacing_mm:g} mm/px"
    _text(canvas,(padding,36),line,MUTED,regular)
    for index,card in enumerate(cards):
        row,column = divmod(index,across)
        x,y = padding+column*(tile_w+gap),header+row*(tile_h+gap)
        canvas.rounded_rectangle((x,y,x+tile_w-1,y+tile_h-1),radius=5,
                                 fill=TILE,outline=EDGE,width=1)
        raster = card.image(crop)
        raster.thumbnail((tile_w-14,tile_h-57),resample=Image.Resampling.NEAREST)
        left,top = x+(tile_w-raster.width)//2,y+27+(tile_h-54-raster.height)//2
        image.paste(raster,(left,top))
        _text(canvas,(x+8,y+8),card.frame.spec.id,PALE,regular)
        _text(canvas,(x+8,y+tile_h-19),_card_footer(card),MUTED,regular)
    buffer = BytesIO()
    image.save(buffer,format="PNG",compress_level=6)
    return buffer.getvalue()


def _role_inventory(rows):
    groups = defaultdict(list)
    for item in rows:
        groups[item["role"]].append(item["id"])
    return dict(groups)


def _duplicate_pixels(rows):
    same = defaultdict(list)
    for item in rows:
        same[item["raw_sha256"]].append(item["id"])
    return [labels for labels in same.values() if len(labels)>1]


def _declared_turn_table(capture, frame_rows):
    included = {row["id"] for row in frame_rows}
    turns = []
    for turn in capture.turns.values():
        count = sum(tag in included for tag in turn.empty + turn.specimen)
        if count:
            turns.append(turn.public() | {"included_phase_frames": count})
    return turns


def _sheet_csv(rows):
    columns = ["id","role","phase_rad","checked_pixels","observed_pixels","support_fraction",
               "floor_count","ceiling_count","count_low","count_high","raw_sha256","support_sha256"]
    return csv_table(columns,([item[key] for key in columns[:8]]+
                              [item["detector_counts"]["minimum"],item["detector_counts"]["maximum"]]+
                              [item[key] for key in columns[10:]] for item in rows))


def assemble_sheet(capture,options):
    crop = Box.parse(options.get("roi"),capture.shape)
    column_count = int_value(options.get("columns",4),"Contact sheet columns",2,6)
    selected = _available(capture,options.get("frame_ids"))
    cards = tuple(ImageCard.original(frame,capture,crop) for frame in selected)
    image = _draw_sheet(capture,cards,crop,column_count)
    rows = [one.record() for one in cards]
    summary = {
        "format":"talbotscatter-contact-sheet/1","source":capture.kind,"capture_sha256":capture.input_hash,
        "region":crop.as_list(),"frame_count":len(cards),"roles":_role_inventory(rows),
        "identical_original_streams":_duplicate_pixels(rows),
        "physical_phase_turns":_declared_turn_table(capture,rows),"frames":rows,
        "image_sha256":digest(image),"calculation_note":"The views retain the independent masks, displayed on the same ADC window.",
    }
    return image,summary


def export_sheet(capture, options):
    image,records = assemble_sheet(capture,options)
    return zip_bytes({"contact-sheet.png":image,"originals.csv":_sheet_csv(records["frames"]),
                      "sheet.json":compact_json(records)})
