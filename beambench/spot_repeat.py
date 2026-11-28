"""Independent native detector evidence from an aligned repeat."""
import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import read_polygon
from .spots import outline_box, spot_floor
from .values import InputError, integer, mapping, rounded, sequence, value_range


ANCHOR_CONFIRMED = "Confirmed"
ANCHOR_UNCONFIRMED = "Unconfirmed"
ANCHOR_MISSING = "Missing evidence"


def confirm_anchor(frame, light, native, guide, threshold):
    """Read only the saved anchor pixel on the repeat and apply the saved light gate."""
    height, width = frame.shape
    anchor = guide.get("anchor_xy")
    if not isinstance(anchor, (list, tuple)) or len(anchor) != 2:
        raise InputError("The saved focal spot does not carry a valid anchor pixel.")
    col = integer(anchor[0], "Saved anchor column", 0, width - 1)
    row = integer(anchor[1], "Saved anchor row", 0, height - 1)
    anchor_plane = np.zeros(frame.shape, dtype=bool)
    anchor_plane[row, col] = True
    if not native[row, col]:
        status, measured = ANCHOR_MISSING, None
    else:
        measured = rounded(float(light[row, col]), 6)
        status = ANCHOR_CONFIRMED if measured >= threshold else ANCHOR_UNCONFIRMED
    return {
        "anchor_xy": [col, row], "anchor_status": status,
        "anchor_original_light": measured, "anchor_light_threshold": threshold,
    }, anchor_plane


def spot_selection(frame, params):
    raw = params.get("spot_finding")
    if raw is None:
        return read_polygon(params.get("points"), frame.shape)
    guide = mapping(raw, "Saved focal spot")
    height, width = frame.shape
    spacing = value_range(guide.get("scale_mm"), "Saved pixel spacing", .001, 10)
    if guide.get("grid") != [height, width] or abs(spacing/frame.metadata.mm_per_pixel-1) > .005:
        raise InputError("Open an aligned repeat at the saved detector dimensions and pixel spacing.")
    requested = np.zeros(frame.shape, dtype=bool)
    for run in sequence(guide.get("runs"), "Saved original runs", 1, height*width):
        y, x, right = sequence(run, "Saved original run", 3, 3)
        row = integer(y, "Saved row", 0, height-1)
        left = integer(x, "Saved first column", 0, width-1)
        end = integer(right, "Saved last column", left, width-1)
        requested[row, left:end+1] = True
    sy, sx = np.where(requested)
    corners = outline_box(sx.min(), sy.min(), sx.max(), sy.max())
    return np.asarray(corners, dtype=int), requested


def spot_repeat(frame, params):
    outline, requested = spot_selection(frame, params)
    light, native = luminance_from_frame(frame)
    measured = requested & native
    guide = params.get("spot_finding")
    threshold = spot_floor(guide if guide is not None else params)
    bright = measured & (light >= threshold)
    count, amount, found = int(requested.sum()), int(measured.sum()), int(bright.sum())
    anchor = None
    anchor_plane = np.zeros(frame.shape, dtype=bool)
    if guide is not None:
        anchor, anchor_plane = confirm_anchor(frame, light, native, guide, threshold)
    report = {
        "title": "Spot repeat check",
        "annotation": outline.tolist(),
        "statistics": {
            "expected_original_pixels": count, "observed_original_pixels": amount,
            "bright_original_pixels": found, "original_coverage": share(amount, count),
            "bright_fraction": share(found, amount),
        },
        "legend": "Reviews brightness throughout the actual saved footprint using measured repeat pixels.",
    }
    if anchor is not None:
        report["anchor_confirmation"] = anchor
        report["statistics"].update({
            "anchor_status": anchor["anchor_status"],
            "anchor_original_light": anchor["anchor_original_light"],
            "anchor_light_threshold": anchor["anchor_light_threshold"],
        })
        report["legend"] = (
            "Reviews the saved footprint with measured repeat pixels and reads only the saved anchor: "
            "confirmed at the saved light gate, unconfirmed when measured below it, missing evidence when the anchor pixel is unmeasured."
        )
    arrays = {"main": np.where(measured, light, np.nan), "support": measured,
              "selection": bright, "uncertain": requested & ~native}
    if anchor is not None:
        arrays["anchor"] = anchor_plane
    return report, arrays


def footprint(frame, params):
    outline, region = read_polygon(params.get("points"), frame.shape)
    light, native = luminance_from_frame(frame)
    measured = region & native
    bright = measured & (light >= spot_floor(params))
    scale = frame.metadata.mm_per_pixel
    return {
        "title": "Native spot footprint",
        "annotation": outline.tolist(),
        "statistics": {
            "measured_original_pixels": int(measured.sum()), "bright_original_pixels": int(bright.sum()),
            "bright_area_mm2": rounded(bright.sum()*scale**2, 6),
            "measured_area_mm2": rounded(measured.sum()*scale**2, 6),
            "original_coverage": share(measured.sum(), region.sum()),
        },
        "legend": "Computes area from real detector spacing inside the selected footprint.",
    }, {"main": np.where(measured, light, np.nan), "support": measured, "selection": bright, "uncertain": region & ~native}


def paired_visibility(first, second, params):
    if second.shape != first.shape or abs(second.metadata.mm_per_pixel/first.metadata.mm_per_pixel-1) > .005:
        raise InputError("Use detector captures already on the same pixel grid.")
    outline, region = read_polygon(params.get("points"), first.shape)
    first_light, first_native = luminance_from_frame(first)
    next_light, next_native = luminance_from_frame(second)
    joint = region & first_native & next_native
    cutoff = spot_floor(params)
    before = joint & (first_light >= cutoff)
    after = joint & (next_light >= cutoff)
    return {
        "title": "Paired native spot visibility",
        "annotation": outline.tolist(),
        "statistics": {
            "joint_original_pixels": int(joint.sum()), "bright_both": int((before & after).sum()),
            "bright_first_only": int((before & ~after).sum()), "bright_repeat_only": int((after & ~before).sum()),
        },
        "legend": "Highlights original positions that change bright status between two same-grid detector captures.",
    }, {"main": np.where(joint, next_light-first_light, np.nan), "support": joint, "selection": before ^ after, "uncertain": region & ~joint}


def background_reference(frame, params):
    outline, aperture = read_polygon(params.get("points"), frame.shape)
    light, native = luminance_from_frame(frame)
    measured = aperture & native
    ceiling = value_range(params.get("background_maximum", .23), "Dark background light ceiling", .01, .9)
    low = measured & (light <= ceiling)
    values = light[low]
    return {
        "title": "Beam background reference",
        "annotation": outline.tolist(),
        "statistics": {
            "measured_original_pixels": int(measured.sum()), "background_pixels": len(values),
            "background_median_light": rounded(np.median(values), 6) if len(values) else None,
            "background_upper_decile_light": rounded(np.quantile(values, .9), 6) if len(values) else None,
        },
        "legend": "Describes the original detector dark field within a measured reference window.",
    }, {"main": np.where(measured, light, np.nan), "support": measured, "selection": low}
