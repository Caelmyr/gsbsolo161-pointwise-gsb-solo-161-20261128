"""Original focal spots and intensity measurements on the detector grid."""
from itertools import product

import numpy as np
from scipy.ndimage import find_objects, label

from .colour import luminance_from_frame
from .cover import share
from .spatial import image_points, read_polygon
from .values import InputError, integer, member, rounded, value_range


SPOT_CHOICES = ("max_original_light", "lowest_clipped_light")
SPOT_CHOICE_LABELS = {
    "max_original_light": "Highest original total light",
    "lowest_clipped_light": "Lowest clipped light fraction",
}


def spot_floor(params):
    return value_range(params.get("bright_minimum", .24), "Minimum spot light", .02, .96)


def clipped_light_cap(params):
    return value_range(params.get("clipped_light_cap", .20), "Clipped light fraction limit", 0, 1)


def detector_clipped(frame):
    """The original 8-bit capture reached the channel ceiling."""
    return (frame.rgb == 255).any(axis=2) & frame.valid


def outline_box(left, top, right, bottom):
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def pixel_runs(x, y):
    """Encode the original footprint without filling holes between pixels."""
    cuts = np.flatnonzero((np.diff(y) != 0) | (np.diff(x) != 1)) + 1
    offsets = np.r_[0, cuts, len(x)]
    return [[int(y[a]), int(x[a]), int(x[b-1])] for a, b in zip(offsets[:-1], offsets[1:])]


def spot_geometry(index, x, y, shape, spacing):
    cx, cy = x.mean(), y.mean()
    closest = np.argmin((x-cx)**2 + (y-cy)**2)
    anchor = [int(x[closest]), int(y[closest])]
    return {
        "spot": index,
        "centroid_xy": [rounded(cx, 4), rounded(cy, 4)],
        "anchor_xy": anchor,
        "bounds_xyxy": [int(x.min()), int(y.min()), int(x.max()), int(y.max())],
        "runs": pixel_runs(x, y),
        "grid": list(shape),
        "scale_mm": spacing,
    }


def spot_ledger(frame, params):
    outline, region = read_polygon(params.get("points"), frame.shape)
    light, native = luminance_from_frame(frame)
    original = region & native
    cutoff = spot_floor(params)
    cap = clipped_light_cap(params)
    choice = member(params.get("spot_choice", "max_original_light"), SPOT_CHOICES, "Reference spot rule")
    ids, count = label(original & (light >= cutoff))
    minimum = integer(params.get("minimum_spot_pixels", 6), "Minimum original spot pixels", 1, 15000)
    candidate_counts = np.bincount(ids.ravel())
    clipped = detector_clipped(frame)
    entries = []
    for index, bounds in enumerate(find_objects(ids), start=1):
        if candidate_counts[index] < minimum:
            continue
        y, x = np.where(ids[bounds] == index)
        y += bounds[0].start
        x += bounds[1].start
        hit = clipped[y, x]
        saturated = int(hit.sum())
        numbers = light[y, x]
        total_light = float(numbers.sum(dtype=float))
        clipped_light = float(numbers[hit].sum(dtype=float))
        clipped_fraction = share(clipped_light, total_light)
        identity = spot_geometry(index, x, y, frame.shape, frame.metadata.mm_per_pixel)
        entries.append({
            **identity,
            "original_pixels": len(x),
            "original_integrated_light": rounded(total_light, 8),
            "peak_original_light": rounded(numbers.max(), 6),
            "clipped_pixels": saturated,
            "clipped_pixel_fraction": share(saturated, len(x)),
            "clipped_integrated_light": rounded(clipped_light, 8),
            "clipped_light_fraction": clipped_fraction,
            "clipped_light_within_limit": bool(clipped_fraction <= cap),
            "bright_minimum": cutoff,
        })
    visible = np.isin(ids, [row["spot"] for row in entries])
    eligible = [row for row in entries if row["clipped_light_within_limit"]]
    if choice == "max_original_light":
        guidance = max(eligible, key=lambda row: (row["original_integrated_light"], row["spot"]), default=None)
    else:
        guidance = min(
            eligible,
            key=lambda row: (row["clipped_light_fraction"], -row["original_integrated_light"], row["spot"]),
            default=None,
        )
    if guidance is None:
        reason = "No focal spot keeps its clipped light fraction at or below the limit; loosen the limit before saving a reference."
    else:
        reason = (
            f"{SPOT_CHOICE_LABELS[choice]} among the {len(eligible)} spot(s) whose clipped light fraction is at or below "
            f"{cap:g}; saved as the reference spot."
        )
    return {
        "title": "Focal spot ledger",
        "annotation": outline.tolist(),
        "statistics": {
            "observed_pixels": int(original.sum()), "bright_components": count,
            "reported_spots": len(entries), "largest_original_spot_pixels": max((row["original_pixels"] for row in entries), default=None),
            "clipped_light_cap": cap, "eligible_reference_spots": len(eligible),
        },
        "spots": entries,
        "selection": {"spot_choice": choice, "clipped_light_cap": cap,
                      "eligible_spots": len(eligible), "chosen_spot": guidance["spot"] if guidance else None},
        "decision": {"usable": guidance is not None, "reason": reason},
        "guidance": guidance,
        "legend": "Lists every measured focal spot. Reference candidates first need a clipped light fraction at or below the shared limit; the saved spot follows the selected rule.",
    }, {
        "main": np.where(original, light, np.nan), "support": original,
        "selection": visible, "spot_labels": ids, "clipping": visible & clipped,
    }


def detector_row(frame, params):
    height, width = frame.shape
    points = image_points(
        params.get("points") or [[0, height//2], [width-1, height//2]],
        frame.shape, "Original focus detector row", 2, 2,
    )
    points = np.clip(np.rint(points).astype(int), [0, 0], [width-1, height-1])
    left, right = sorted(points[:, 0])
    row = int(points[0, 1])
    if row != points[1, 1]:
        raise InputError("Mark two positions on the same original row.")
    light, native = luminance_from_frame(frame)
    clipped = detector_clipped(frame)
    measured = np.zeros(frame.shape, dtype=bool)
    measured[row, left:right+1] = native[row, left:right+1]
    bright = measured & (light >= spot_floor(params))
    columns = list(range(left, right+1))
    return {
        "title": "Original detector light profile",
        "annotation": [[int(left), row], [int(right), row]],
        "statistics": {
            "observed_original_pixels": int(measured.sum()), "bright_original_pixels": int(bright.sum()),
            "clipped_original_pixels": int((measured & clipped).sum()),
        },
        "profile": {
            "original_column": columns,
            "luminance": [rounded(light[row, x], 6) if native[row, x] else None for x in columns],
            "clipped": [bool(clipped[row, x]) if native[row, x] else None for x in columns],
        },
        "legend": "Reads original intensity and channel clipping along a single detector row.",
    }, {"main": np.where(measured, light, np.nan), "support": measured, "selection": bright, "path": measured}


def spot_cells(frame, params):
    outline, polygon = read_polygon(params.get("points"), frame.shape)
    light, native = luminance_from_frame(frame)
    observed = polygon & native
    bright = observed & (light >= spot_floor(params))
    clipped = polygon & detector_clipped(frame)
    step = integer(params.get("cell_px", 16), "Original detector cell size", 3, 100)
    cells = []
    for y, x in product(range(0, frame.shape[0], step), range(0, frame.shape[1], step)):
        block = np.s_[y:y+step, x:x+step]
        available = observed[block]
        if available.any():
            readings = light[block][available]
            cells.append({
                "original_left": x, "original_top": y,
                "measured_pixels": len(readings), "bright_original_pixels": int(bright[block].sum()),
                "clipped_original_pixels": int(clipped[block].sum()),
                "mean_original_light": rounded(readings.mean(), 6),
            })
    return {
        "title": "Detector grid brightness",
        "annotation": outline.tolist(),
        "statistics": {
            "measured_cells": len(cells), "observed_original_pixels": int(observed.sum()),
            "bright_original_pixels": int(bright.sum()), "bright_fraction": share(bright.sum(), observed.sum()),
        },
        "cells": cells,
        "legend": "Reads fixed original detector cells with their clipped and bright sample counts.",
    }, {"main": np.where(observed, light, np.nan), "support": observed, "selection": bright, "clipping": clipped}
