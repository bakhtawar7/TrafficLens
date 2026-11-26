"""Bounded descriptive density visualizations for uploaded media."""
from __future__ import annotations

import cv2
import numpy as np


_MAX_EDGE = 640


def new_density_map(frame_shape: tuple[int, ...]) -> np.ndarray:
    height, width = frame_shape[:2]
    scale = min(1.0, _MAX_EDGE / max(height, width, 1))
    map_height = max(1, round(height * scale))
    map_width = max(1, round(width * scale))
    return np.zeros((map_height, map_width), dtype=np.float32)


def add_box_density(
    density: np.ndarray,
    frame_shape: tuple[int, ...],
    boxes,
) -> None:
    frame_height, frame_width = frame_shape[:2]
    map_height, map_width = density.shape
    scale_x = map_width / max(frame_width, 1)
    scale_y = map_height / max(frame_height, 1)
    for box in boxes:
        x0, y0, x1, y1 = (float(value) for value in box)
        cx = (x0 + x1) * 0.5 * scale_x
        cy = (y0 + y1) * 0.5 * scale_y
        sigma_x = max(abs(x1 - x0) * scale_x / 4.0, 1.0)
        sigma_y = max(abs(y1 - y0) * scale_y / 4.0, 1.0)
        left = max(0, int(cx - 3 * sigma_x))
        right = min(map_width, int(cx + 3 * sigma_x) + 1)
        top = max(0, int(cy - 3 * sigma_y))
        bottom = min(map_height, int(cy + 3 * sigma_y) + 1)
        if right <= left or bottom <= top:
            continue
        xs = np.arange(left, right, dtype=np.float32)
        ys = np.arange(top, bottom, dtype=np.float32)
        gx = np.exp(-((xs - cx) ** 2) / (2 * sigma_x**2))
        gy = np.exp(-((ys - cy) ** 2) / (2 * sigma_y**2))
        density[top:bottom, left:right] += np.outer(gy, gx)


def density_overlay(frame_bgr: np.ndarray, density: np.ndarray) -> np.ndarray:
    """Blend accumulated density onto a bounded-size BGR source frame."""
    height, width = density.shape
    source = cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_AREA)
    normalized = density
    peak = float(normalized.max(initial=0.0))
    if peak > 0:
        normalized = np.clip(normalized / peak * 255.0, 0, 255).astype(np.uint8)
    else:
        normalized = np.zeros((height, width), dtype=np.uint8)
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
    return cv2.addWeighted(source, 0.60, colored, 0.40, 0)


def density_from_boxes(frame_bgr: np.ndarray, boxes) -> np.ndarray:
    density = new_density_map(frame_bgr.shape)
    add_box_density(density, frame_bgr.shape, boxes)
    return density_overlay(frame_bgr, density)
