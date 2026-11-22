"""Shared class colors for rendered annotations and UI labels."""
from __future__ import annotations

CLASS_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "car": (79, 195, 247),
    "bus": (255, 138, 101),
    "truck": (186, 104, 200),
    "motorcycle": (129, 199, 132),
    "rickshaw": (245, 166, 35),
    "other": (144, 164, 174),
}
DEFAULT_COLOR_RGB = CLASS_COLORS_RGB["other"]


def class_color_rgb(class_name: str) -> tuple[int, int, int]:
    normalized = class_name.casefold().replace("_", " ").strip()
    if normalized == "loader rickshaw":
        normalized = "rickshaw"
    return CLASS_COLORS_RGB.get(normalized, DEFAULT_COLOR_RGB)


def class_color_bgr(class_name: str) -> tuple[int, int, int]:
    red, green, blue = class_color_rgb(class_name)
    return blue, green, red
