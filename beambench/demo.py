"""Synthetic microscope alignment snapshots with explicit original support."""
from datetime import datetime, timedelta, timezone

import numpy as np

from .frame import Frame, Scene


TRAINING_SOURCE = "beambench-bb7-spot-target-v2"
TRAINING_LABEL = "BB-7 · Synthetic optical spot targets"
WIDTH, HEIGHT = 466, 288
CENTERS = ((79, 112, 16, 16), (142, 115, 14, 18), (200, 109, 18, 13),
           (264, 110, 19, 15), (326, 116, 15, 15), (384, 111, 15, 18))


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
    return scenes
