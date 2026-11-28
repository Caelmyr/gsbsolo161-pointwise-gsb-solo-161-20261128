"""Source-only detector rim, saturation, defects and beam widths."""
import numpy as np
from scipy.ndimage import binary_erosion, find_objects, label

from .colour import luminance_from_frame
from .cover import share, summaries
from .spatial import read_polygon
from .spots import detector_clipped, spot_floor
from .values import integer, rounded, value_range


def spot_widths(frame, params):
    outline, region = read_polygon(params.get("points"), frame.shape)
    light, native = luminance_from_frame(frame)
    measured = region & native
    bright = measured & (light >= spot_floor(params))
    labels, total = label(bright)
    minimum = integer(params.get("minimum_pixels", 6), "Minimum measured spot pixels", 1, 20000)
    found = summaries(labels, light, frame.metadata.mm_per_pixel, minimum, 70)
    kept = np.isin(labels, [row["patch"] for row in found])
    spacing = frame.metadata.mm_per_pixel
    bounds = find_objects(labels)
    for row in found:
        rows, columns = bounds[row["patch"]-1]
        row["original_width_px"] = columns.stop-columns.start
        row["original_height_px"] = rows.stop-rows.start
        row["width_mm"] = rounded(row["original_width_px"]*spacing, 5)
        row["height_mm"] = rounded(row["original_height_px"]*spacing, 5)
    return {
        "title": "Measured spot widths", "annotation": outline.tolist(),
        "statistics": {
            "original_pixels": int(measured.sum()), "bright_components": total,
            "reported_spots": len(found), "mapped_bright_area_mm2": rounded(kept.sum()*spacing**2, 6),
        },
        "widths": found,
        "legend": "Gives the original horizontal and vertical extent of every retained spot.",
    }, {"main": np.where(measured, light, np.nan), "support": measured, "selection": kept, "uncertain": region & ~native}


def saturation_plateau(frame, params):
    outline, region = read_polygon(params.get("points"), frame.shape)
    light, native = luminance_from_frame(frame)
    measured = region & native
    clipped = measured & detector_clipped(frame)
    minimum = integer(params.get("minimum_pixels", 3), "Minimum connected plateau pixels", 1, 20000)
    ids, total = label(clipped)
    plateaus = summaries(ids, light, frame.metadata.mm_per_pixel, minimum, 75)
    visible = np.isin(ids, [group["patch"] for group in plateaus])
    channels = {
        band: int((measured & (frame.rgb[:, :, index] == 255)).sum())
        for index, band in enumerate(("red", "green", "blue"))
    }
    return {
        "title": "Saturated original plateaus", "annotation": outline.tolist(),
        "statistics": {
            "observed_original_pixels": int(measured.sum()), "clipped_original_pixels": int(clipped.sum()),
            "connected_plateaus": total, "reported_plateaus": len(plateaus),
        },
        "clipped_channels": channels,
        "plateaus": plateaus,
        "legend": "Shows connected original areas that hit the detector's encoded ceiling in at least one channel.",
    }, {"main": np.where(measured, light, np.nan), "support": measured, "selection": visible, "clipping": clipped}


def detector_border(frame, params):
    outline, region = read_polygon(params.get("points"), frame.shape)
    rim = integer(params.get("rim_px", 3), "Original detector rim width", 1, 20)
    strip = region & ~binary_erosion(region, iterations=rim)
    light, native = luminance_from_frame(frame)
    measured = strip & native
    bright = measured & (light >= spot_floor(params))
    rows = []
    for y in np.flatnonzero(strip.any(axis=1)):
        requested = int(strip[y].sum())
        observed = int(measured[y].sum())
        bright_count = int(bright[y].sum())
        rows.append({"original_row": int(y), "expected_pixels": requested, "observed_pixels": observed,
                     "bright_pixels": bright_count, "measured_bright_share": share(bright_count, observed)})
    return {
        "title": "Original beam border", "annotation": outline.tolist(),
        "statistics": {
            "rim_observed_pixels": int(measured.sum()), "rim_bright_pixels": int(bright.sum()),
            "rim_expected_pixels": int(strip.sum()),
        },
        "rows": rows,
        "legend": "Checks whether bright measured pixels reach each original row of the selected detector rim.",
    }, {"main": np.where(measured, light, np.nan), "support": measured, "selection": bright, "uncertain": strip & ~native}


def shielded_hot_pixels(frame, params):
    outline, region = read_polygon(params.get("points"), frame.shape)
    light, native = luminance_from_frame(frame)
    measured = region & native
    floor = value_range(params.get("hot_minimum", .54), "Hot sample minimum light", .06, .99)
    hot = measured & (light >= floor)
    parts, number = label(hot)
    occurrences = np.bincount(parts.ravel())
    singles = hot & (occurrences[parts] == 1)
    adjacent = hot & ~singles
    rows, columns = np.where(singles)
    examples = [
        {"xy": [int(x), int(y)], "original_light": rounded(light[y, x], 6)}
        for y, x in zip(rows[:120], columns[:120])
    ]
    return {
        "title": "Shielded hot pixels", "annotation": outline.tolist(),
        "statistics": {
            "native_dark_field_pixels": int(measured.sum()), "hot_pixels": int(hot.sum()),
            "isolated_hot_pixels": len(rows), "connected_hot_groups": number-len(rows),
        },
        "isolated_examples": examples,
        "legend": "Separates isolated high readings from groups within a shielded detector capture.",
    }, {"main": np.where(measured, light, np.nan), "support": measured, "selection": singles, "clipping": adjacent}
