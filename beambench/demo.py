"""Synthetic microscope alignment snapshots with explicit original support."""
from datetime import datetime, timedelta, timezone

import numpy as np

from .frame import Frame, Scene


TRAINING_SOURCE = "beambench-bb7-spot-target-v2"
TRAINING_LABEL = "BB-7 · Synthetic optical spot targets"
WIDTH, HEIGHT = 466, 288
CENTERS = ((79, 112, 16, 16), (142, 115, 14, 18), (200, 109, 18, 13),
           (264, 110, 19, 15), (326, 116, 15, 15), (384, 111, 15, 18))

# Addressable 4 x 6 lamp matrix used by the equal-load calibration exercise.
ARRAY_ROWS = (64, 120, 176, 232)
ARRAY_COLS = (70, 132, 194, 256, 318, 380)
# Lamps whose original centre never reached the bright threshold (row, column).
ARRAY_DEAD = ((1, 2), (2, 4), (3, 0))
ARRAY_SPOT_RX = 7
ARRAY_SPOT_RY = 7
LIVE_STRENGTH = 170
DEAD_STRENGTH = 12
# Two marked receiving fibre ports, each inside a live lamp's bright component.
FIBRE_PORTS = ((135, 124), (259, 180))
# Repeat-capture faults planted for the spot repeat check.
REPEAT_WRONG_ON = ((2, 5),)     # lamp that must be off but lit on the repeat
REPEAT_MISSED = ((2, 2),)       # scheduled lamp (fibre 1 witness) that stayed dark
REPEAT_UNMEASURED = ((3, 4),)   # detector support gap at a scheduled lamp (fibre 2 witness)


def detector_image(index):
    y, x = np.indices((HEIGHT, WIDTH))
    light = np.zeros((HEIGHT, WIDTH), dtype=float) + 36.0
    plate = (x > 24) & (x < 442) & (y > 39) & (y < 250)
    light[plate] = 60.0
    for j, (cx, cy, rx, ry) in enumerate(CENTERS):
        r2 = ((x-cx)/rx)**2 + ((y-cy)/ry)**2
        strength = 200 + 16*(j % 3) - 12*(index == 1 and j == 2)
        light += strength*np.exp(-.80*r2)
        ring = (r2 > 1.35) & (r2 < 1.65)
        light[ring] += 9
        y2 = cy+86
        light += (143+7*j)*np.exp(-.82*(((x-cx)/rx)**2 + ((y-y2)/ry)**2))
    calibration = (x > 172) & (x < 300) & (y > 220) & (y < 237)
    light[calibration] += (x[calibration]-170)*.24
    light += np.random.default_rng(260+index).normal(0, 1.4, size=light.shape)
    rgb = np.stack([light*.993, light, light*.975+2.0], axis=-1)
    return np.rint(np.clip(rgb, 0, 255)).astype(np.uint8)


def _array_base(rng_seed):
    y, x = np.indices((HEIGHT, WIDTH))
    light = np.zeros((HEIGHT, WIDTH), dtype=float) + 36.0
    plate = (x > 24) & (x < 442) & (y > 39) & (y < 250)
    light[plate] = 60.0
    dead = set(ARRAY_DEAD)
    for r, cy in enumerate(ARRAY_ROWS):
        for c, cx in enumerate(ARRAY_COLS):
            strength = DEAD_STRENGTH if (r, c) in dead else LIVE_STRENGTH
            r2 = ((x-cx)/ARRAY_SPOT_RX)**2 + ((y-cy)/ARRAY_SPOT_RY)**2
            light += strength*np.exp(-.80*r2)
    light += np.random.default_rng(rng_seed).normal(0, 1.4, size=light.shape)
    return light


def array_all_on_image():
    light = _array_base(77)
    rgb = np.stack([light*.993, light, light*.975+2.0], axis=-1)
    return np.rint(np.clip(rgb, 0, 255)).astype(np.uint8)


def array_repeat_image(selected, faults=True):
    """Render only the scheduled lamps; repeat faults are applied separately."""
    y, x = np.indices((HEIGHT, WIDTH))
    light = np.zeros((HEIGHT, WIDTH), dtype=float) + 36.0
    plate = (x > 24) & (x < 442) & (y > 39) & (y < 250)
    light[plate] = 60.0
    for r, cy in enumerate(ARRAY_ROWS):
        for c, cx in enumerate(ARRAY_COLS):
            if not selected[r][c]:
                continue
            r2 = ((x-cx)/ARRAY_SPOT_RX)**2 + ((y-cy)/ARRAY_SPOT_RY)**2
            light += LIVE_STRENGTH*np.exp(-.80*r2)
    if faults:
        # Planted wrong-on lamp: an off-address lamp lights in the repeat anyway.
        for r, c in REPEAT_WRONG_ON:
            cy, cx = ARRAY_ROWS[r], ARRAY_COLS[c]
            r2 = ((x-cx)/ARRAY_SPOT_RX)**2 + ((y-cy)/ARRAY_SPOT_RY)**2
            light += LIVE_STRENGTH*np.exp(-.80*r2)
        # Planted missed lamp: remove its light even though it was scheduled.
        for r, c in REPEAT_MISSED:
            cy, cx = ARRAY_ROWS[r], ARRAY_COLS[c]
            r2 = ((x-cx)/ARRAY_SPOT_RX)**2 + ((y-cy)/ARRAY_SPOT_RY)**2
            light -= LIVE_STRENGTH*np.exp(-.80*r2)
    light += np.random.default_rng(91 if faults else 95).normal(0, 1.4, size=light.shape)
    rgb = np.stack([light*.993, light, light*.975+2.0], axis=-1)
    image = np.rint(np.clip(rgb, 0, 255)).astype(np.uint8)
    native = np.ones((HEIGHT, WIDTH), dtype=bool)
    if faults:
        # Native detector gap at a scheduled centre that therefore lacks evidence.
        for r, c in REPEAT_UNMEASURED:
            cy, cx = ARRAY_ROWS[r], ARRAY_COLS[c]
            native[cy-2:cy+3, cx-2:cx+3] = False
    return image, native


# The exercise lighting table: row loads 2,3,2,2 and column loads 2,1,2,2,1,1.
# This is the exact-load solution returned by the workbench solver on BB-7.
EXERCISE_SELECTION = (
    (1, 0, 1, 0, 0, 0),
    (1, 1, 0, 1, 0, 0),
    (0, 0, 1, 1, 0, 0),
    (0, 0, 0, 0, 1, 1),
)


def survey_frames():
    at = datetime(2026, 11, 24, 8, 40, tzinfo=timezone.utc)
    names = ["BB-7 · Original spot field", "BB-7 · Spot repeat", "BB-7 · Neutral reference", "BB-7 · Edge reference"]
    scenes = []
    for index, name in enumerate(names):
        native = np.ones((HEIGHT, WIDTH), dtype=bool)
        if index in (1, 3):
            native[110:121, 264:270] = False
        metadata = Scene.read({
            "name": name, "captured_at": (at+timedelta(minutes=4*index)).isoformat(),
            "orientation": "upright", "light_mode": "transmitted",
            "instrument": "Synthetic microscope detector target",
            "specimen_kind": "focus-target" if index == 0 else "repeat-target",
            "specimen_part": "spot-field", "mm_per_pixel": .02,
            "notes": "Procedural reference for original light, saturation and native detector support.",
        }, synthetic=True)
        scenes.append(Frame(detector_image(index), native, metadata))

    array_native = np.ones((HEIGHT, WIDTH), dtype=bool)
    all_on_meta = Scene.read({
        "name": "BB-7 · Array all-on field",
        "captured_at": (at+timedelta(minutes=20)).isoformat(),
        "orientation": "upright", "light_mode": "transmitted",
        "instrument": "Synthetic microscope detector target",
        "specimen_kind": "calibration-target", "specimen_part": "spot-field",
        "mm_per_pixel": .02,
        "notes": "All addressable lamps driven together; dead lamps fail the original bright threshold.",
    }, synthetic=True)
    scenes.append(Frame(array_all_on_image(), array_native, all_on_meta))

    repeat_image, repeat_native = array_repeat_image(EXERCISE_SELECTION)
    repeat_meta = Scene.read({
        "name": "BB-7 · Array lighting repeat",
        "captured_at": (at+timedelta(minutes=26)).isoformat(),
        "orientation": "upright", "light_mode": "transmitted",
        "instrument": "Synthetic microscope detector target",
        "specimen_kind": "repeat-target", "specimen_part": "spot-field",
        "mm_per_pixel": .02,
        "notes": "Single repeat exposure of the dispatched equal-load table with planted faults.",
    }, synthetic=True)
    scenes.append(Frame(repeat_image, repeat_native, repeat_meta))

    clean_image, clean_native = array_repeat_image(EXERCISE_SELECTION, faults=False)
    clean_meta = Scene.read({
        "name": "BB-7 · Array clean repeat",
        "captured_at": (at+timedelta(minutes=32)).isoformat(),
        "orientation": "upright", "light_mode": "transmitted",
        "instrument": "Synthetic microscope detector target",
        "specimen_kind": "repeat-target", "specimen_part": "spot-field",
        "mm_per_pixel": .02,
        "notes": "Fault-free repeat exposure of the dispatched equal-load table for full verification.",
    }, synthetic=True)
    scenes.append(Frame(clean_image, clean_native, clean_meta))
    return scenes
