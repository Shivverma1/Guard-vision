"""Restricted-zone definitions and point-in-zone tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config


class Zone:
    def __init__(self, name: str, points: list[list[float]], color=(0, 0, 255)):
        self.name = name
        self.rel_points = points          # relative 0..1 coords
        self.color = tuple(int(c) for c in color)

    def polygon_px(self, width: int, height: int) -> np.ndarray:
        return np.array(
            [[int(x * width), int(y * height)] for x, y in self.rel_points],
            dtype=np.int32,
        )

    def contains(self, x: float, y: float, width: int, height: int) -> bool:
        import cv2

        poly = self.polygon_px(width, height)
        return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0


def load_zones(path: Path | None = None) -> list[Zone]:
    path = path or config.ZONES_FILE
    if path.exists():
        raw = json.loads(path.read_text())
    else:
        raw = config.DEFAULT_ZONES
    return [Zone(z["name"], z["points"], z.get("color", [0, 0, 255])) for z in raw]


def save_zones(zones: list[dict], path: Path | None = None) -> None:
    path = path or config.ZONES_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(zones, indent=2))
