"""Review raw detector data and independent masks in their native image positions."""

import numpy as np
from scipy import ndimage as ndi

from .geometry import Box, physical_point
from .layers import Layer, Reason, finite_stats, mark
from .native import InputError, int_value, points


def _tile_record(frame, box, lo, hi):
    local = box.slices()
    support = frame.present[local]
    data = frame.raw[local]
    supported_values = data[support].astype(float)
    histogram = np.histogram(supported_values,bins=12,range=(lo,hi))
    return {"original_pixels":box.pixel_count,"observable_pixels":int(support.sum()),
            "missing_pixels":int((~support).sum()),
            "floor_pixels":int(np.count_nonzero(support & (data == lo))),
            "ceiling_pixels":int(np.count_nonzero(support & (data == hi))),
            "bounds_exclusive_px":box.as_list(),
            "raw_adu":finite_stats(supported_values),
            "histogram":{"counts":histogram[0].tolist(),"edges_adu":histogram[1].tolist()}}


def _covers(frame, region):
    shape = frame.present.shape
    inside = region.mask(shape)
    masked = ~frame.present & inside
    labels,count = ndi.label(masked)
    counts = np.bincount(labels.ravel())[1:]
    boxes = ndi.find_objects(labels)
    order = sorted(range(count),key=lambda index: (-counts[index],index))
    details = []
    for index in order[:60]:
        rows,columns = boxes[index]
        region_border = (rows.start == region.top or columns.start == region.left
                         or rows.stop == region.bottom or columns.stop == region.right)
        details.append({"pixels":int(counts[index]), "touches_review_edge":bool(region_border),
                        "bounds_exclusive_px":[columns.start,rows.start,columns.stop,rows.stop]})
    return {"components":int(count), "largest_components":details}


def read_original(capture, frame, options):
    region = Box.parse(options.get("roi"),capture.shape)
    low,hi = capture.code_min,capture.code_max
    flags = np.zeros(capture.shape,dtype=np.uint16)
    in_region = region.mask(capture.shape)
    mark(flags,~in_region,Reason.OUTSIDE_REGION)
    original_flags = flags.copy()
    mark(original_flags,~frame.present,Reason.MISSING_FRAME)
    raw = Layer.build("native","Native original count","ADU","gray",
                      frame.raw,original_flags,(low,hi))
    cover = Layer.build("cover","Independent native support","class","zones",
                        frame.present.astype(float),flags,(0,1))
    over = Layer.build("detector-codes","Floor and ceiling pixels","class","zones",
                       np.where(frame.raw == low,1,np.where(frame.raw == hi,2,0)),original_flags,(0,2))
    table = _tile_record(frame,region,low,hi)
    table.update(source=frame.spec.public(),mask_regions=_covers(frame,region),
                 legend={"0":"Other code","1":"Native floor","2":"Native ceiling"})
    return (raw,cover,over),table


def capture_intersection(capture, identifiers, options):
    """Return joint raw coverage without converting count or inferring support from it."""
    if not isinstance(identifiers,list) or not 1 <= len(identifiers) <= 10:
        raise InputError("Review between one and ten original exposure masks together.")
    selected = [capture.frame(item) for item in identifiers]
    if len({frame.spec.id for frame in selected}) != len(selected):
        raise InputError("The coverage review cannot include the same original twice.")
    box = Box.parse(options.get("roi"),capture.shape)
    region = box.mask(capture.shape)
    valid = np.stack([frame.present for frame in selected])
    counts = valid.sum(axis=0)
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,~region,Reason.OUTSIDE_REGION)
    coverage = Layer.build("cover-count","Independent observations per native pixel","exposures","sequential",
                           counts,flags,(0,len(selected)))
    missing_split = [int(np.count_nonzero(region & (counts == index))) for index in range(len(selected)+1)]
    by_shot = [[int(np.count_nonzero(region & a & b)) for b in valid] for a in valid]
    summary = {"region":box.as_list(),"frame_ids":[frame.spec.id for frame in selected],
               "counts_including_zero":missing_split,"pair_overlap_pixel_count":by_shot}
    return (coverage,),summary


def point_sources(capture, at, frame_ids=None):
    column,row = points(at,capture.shape,"Native detector point")
    if frame_ids is None:
        chosen = capture.exposures.values()
    else:
        if not isinstance(frame_ids,list) or len(frame_ids) > 55:
            raise InputError("Choose valid original frames to inspect.")
        chosen = [capture.frame(name) for name in frame_ids]
    return physical_point(capture,column,row) | {"column":column,"row":row,
        "raw_observations":[frame.observation(column,row) | {"role":frame.spec.role,"label":frame.spec.label}
                            for frame in chosen]}


