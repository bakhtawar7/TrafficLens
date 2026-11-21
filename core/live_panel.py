"""Pure helpers for the live traffic panel and video overlays."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import cv2
import numpy as np

from . import config

CATEGORY_ORDER = ("car", "bus", "truck", "motorcycle", "rickshaw", "other")
TRAFFIC_OTHER_CLASSES = frozenset({"other", "bicycle", "train", "boat", "airplane"})


def traffic_category(class_name: str, *, rickshaw_enabled: bool = False) -> str | None:
    """Map a supported detection label to a traffic panel category."""
    normalized = class_name.casefold().replace("_", " ").strip()
    if normalized in {"car", "bus", "truck", "motorcycle"}:
        return normalized
    if normalized in {"rickshaw", "loader rickshaw"}:
        return "rickshaw" if rickshaw_enabled else None
    if normalized in TRAFFIC_OTHER_CLASSES:
        return "other"
    return None


def empty_tally(*, rickshaw_enabled: bool = False) -> dict[str, dict[str, int]]:
    categories = CATEGORY_ORDER if rickshaw_enabled else tuple(
        name for name in CATEGORY_ORDER if name != "rickshaw"
    )
    return {name: {"inbound": 0, "outbound": 0, "total": 0} for name in categories}


def build_tally(
    crossings: Iterable[Mapping[str, object]],
    *,
    rickshaw_enabled: bool = False,
) -> dict[str, dict[str, int]]:
    """Count recorded crossings by category and direction."""
    tally = empty_tally(rickshaw_enabled=rickshaw_enabled)
    for crossing in crossings:
        category = traffic_category(
            str(crossing.get("class", "other")),
            rickshaw_enabled=rickshaw_enabled,
        )
        direction = str(crossing.get("direction", "")).casefold()
        if category not in tally or direction not in {"inbound", "outbound"}:
            continue
        tally[category][direction] += 1
        tally[category]["total"] += 1
    return tally


def feed_items(
    events: Sequence[Mapping[str, object]],
    *,
    category: str | None = None,
    limit: int = 50,
) -> list[Mapping[str, object]]:
    """Return newest-first crossing events, filtered and bounded."""
    if limit < 0:
        raise ValueError("feed limit must be non-negative")
    selected = [
        item for item in events
        if category is None or str(item.get("class", "")).casefold() == category.casefold()
    ]
    selected.sort(
        key=lambda item: (
            int(item.get("frame", 0)),
            int(item.get("event_order", 0)),
        ),
        reverse=True,
    )
    return selected[:limit]


def sharpest_crop(
    frame: np.ndarray,
    box: Sequence[float],
    current: tuple[float, np.ndarray] | None = None,
) -> tuple[float, np.ndarray] | None:
    """Choose the sharpest valid crop seen so far, scoring it by Laplacian variance."""
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = (int(round(float(value))) for value in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width, x1), min(height, y1)
    if x1 <= x0 or y1 <= y0:
        return current
    crop = frame[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if current is None or score > current[0]:
        return score, crop.copy()
    return current


def _bgr(class_name: str) -> tuple[int, int, int]:
    red, green, blue = config.CLASS_COLORS_RGB.get(
        class_name, config.DEFAULT_COLOR_RGB
    )
    return blue, green, red


def draw_tracking_overlay(
    frame: np.ndarray,
    tracks: Sequence[Mapping[str, object]],
    trails: Mapping[int, Sequence[tuple[int, int]]],
    line_start: tuple[int, int],
    line_end: tuple[int, int],
    inbound_label: str,
    outbound_label: str,
    *,
    frame_number: int,
    time_s: float,
    measured_fps: float,
    crossing_ids: set[int] | None = None,
) -> np.ndarray:
    """Draw class-colored boxes, track trails, directional line, and frame telemetry."""
    output = frame.copy()
    crossing_ids = crossing_ids or set()
    mid = (
        (line_start[0] + line_end[0]) // 2,
        (line_start[1] + line_end[1]) // 2,
    )
    cv2.line(output, line_start, line_end, (0, 194, 255), 2)
    cv2.arrowedLine(output, line_start, mid, (0, 194, 255), 2, tipLength=0.18)
    cv2.arrowedLine(output, line_end, mid, (0, 194, 255), 2, tipLength=0.18)
    cv2.putText(
        output, f"{inbound_label}  |  {outbound_label}",
        (max(4, mid[0] - 120), max(18, mid[1] - 10)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 194, 255), 1, cv2.LINE_AA,
    )

    for track in tracks:
        track_id = int(track["track_id"])
        class_name = str(track["class"])
        color = _bgr(class_name)
        points = list(trails.get(track_id, ()))
        if len(points) > 1:
            cv2.polylines(
                output, [np.asarray(points, dtype=np.int32)], False, color, 2,
                cv2.LINE_AA,
            )
        x0, y0, x1, y1 = (
            int(round(float(value))) for value in track["xyxy"]
        )
        crossed = track_id in crossing_ids
        cv2.rectangle(output, (x0, y0), (x1, y1), color, 4 if crossed else 2)
        label = f"{class_name} #{track_id} {float(track['confidence']):.2f}"
        cv2.putText(
            output, label, (x0, max(16, y0 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2 if crossed else 1,
            cv2.LINE_AA,
        )
        if crossed:
            cv2.circle(output, ((x0 + x1) // 2, (y0 + y1) // 2), 14, color, 3)

    readout = f"Frame {frame_number}  |  {time_s:.2f}s  |  {measured_fps:.1f} fps"
    cv2.rectangle(output, (8, 8), (min(output.shape[1] - 8, 350), 36), (14, 26, 43), -1)
    cv2.putText(
        output, readout, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
        (240, 244, 249), 1, cv2.LINE_AA,
    )
    return output


def traffic_panel_width(frame_width: int) -> int:
    return max(220, int(round(frame_width * 0.43)))


def compose_traffic_frame(
    frame: np.ndarray,
    tally: Mapping[str, Mapping[str, int]],
    *,
    vehicles_in_view: int,
    elapsed_s: float,
    feed: Sequence[Mapping[str, object]] = (),
) -> np.ndarray:
    """Append a rendered navy traffic panel to a BGR video frame."""
    height, width = frame.shape[:2]
    panel_width = traffic_panel_width(width)
    panel = np.full((height, panel_width, 3), (43, 38, 22), dtype=np.uint8)
    total_in = sum(int(values.get("inbound", 0)) for values in tally.values())
    total_out = sum(int(values.get("outbound", 0)) for values in tally.values())
    total = total_in + total_out
    cv2.putText(
        panel, "TRAFFIC", (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.68,
        (35, 166, 245), 2, cv2.LINE_AA,
    )
    cv2.putText(
        panel, f"Total crossings  {total}", (14, 54),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1, cv2.LINE_AA,
    )
    cv2.putText(
        panel, f"In view  {vehicles_in_view}   Elapsed  {elapsed_s:.1f}s",
        (14, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (205, 215, 225), 1,
        cv2.LINE_AA,
    )
    row_y = 103
    row_height = max(27, min(38, (height - 160) // max(len(tally), 1)))
    for category, values in tally.items():
        color = _bgr(category)
        cv2.rectangle(panel, (14, row_y - 10), (27, row_y + 3), color, -1)
        text = (
            f"{category.title():<11} {int(values.get('total', 0)):>3}   "
            f"I {int(values.get('inbound', 0))} / O {int(values.get('outbound', 0))}"
        )
        cv2.putText(
            panel, text, (35, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
            (238, 242, 247), 1, cv2.LINE_AA,
        )
        row_y += row_height

    feed_y = min(height - 12, row_y + 8)
    cv2.putText(
        panel, "LATEST CROSSINGS", (14, feed_y), cv2.FONT_HERSHEY_SIMPLEX,
        0.43, (35, 166, 245), 1, cv2.LINE_AA,
    )
    for index, event in enumerate(feed_items(feed, limit=4)):
        y = feed_y + 22 + index * 18
        if y >= height - 4:
            break
        text = (
            f"{event.get('class', 'other')}  {event.get('direction', '')}  "
            f"#{event.get('track_id', '?')}  {float(event.get('time_s', 0)):.1f}s"
        )
        cv2.putText(
            panel, text[:40], (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.34,
            (220, 228, 236), 1, cv2.LINE_AA,
        )

    composite = np.empty((height, width + panel_width, 3), dtype=np.uint8)
    composite[:, :width] = frame
    composite[:, width:] = panel
    return composite


def timeline_state(
    timeline: Sequence[Mapping[str, object]],
    events: Sequence[Mapping[str, object]],
    *,
    frame_number: int,
    category: str | None = None,
    limit: int = 50,
) -> tuple[Mapping[str, object] | None, list[Mapping[str, object]]]:
    """Return the latest saved panel state and feed at or before a frame."""
    state = next(
        (
            item for item in reversed(timeline)
            if int(item.get("frame", -1)) <= frame_number
        ),
        None,
    )
    eligible = [
        event for event in events
        if int(event.get("frame", -1)) <= frame_number
    ]
    return state, feed_items(eligible, category=category, limit=limit)


def detection_thumbnail(frame: np.ndarray, box: Sequence[float]) -> np.ndarray | None:
    selected = sharpest_crop(frame, box)
    return selected[1] if selected is not None else None
