"""Pure helpers for the live traffic panel and video overlays."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import cv2
import numpy as np

from .visuals import class_color_bgr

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


def latest_event(
    events: Sequence[Mapping[str, object]],
) -> Mapping[str, object] | None:
    """Return the newest crossing without coupling its plate data to another track."""
    items = feed_items(events, limit=1)
    return items[0] if items else None


def mask_plate_regions(
    frame: np.ndarray,
    tracks: Sequence[Mapping[str, object]],
    *,
    mask_plates: bool,
) -> np.ndarray:
    """Blur only detected plate regions for the current display frame."""
    output = frame.copy()
    if not mask_plates:
        return output
    height, width = output.shape[:2]
    for track in tracks:
        box = track.get("plate_xyxy")
        if not isinstance(box, (tuple, list)) or len(box) != 4:
            continue
        x0, y0, x1, y1 = (int(round(float(value))) for value in box)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(width, x1), min(height, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        crop = output[y0:y1, x0:x1]
        kernel = max(3, (min(crop.shape[:2]) // 3) | 1)
        output[y0:y1, x0:x1] = cv2.GaussianBlur(crop, (kernel, kernel), 0)
    return output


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
    return class_color_bgr(class_name)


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
    show_plate_boxes: bool = False,
    mask_plates: bool = False,
) -> np.ndarray:
    """Draw class-colored boxes, track trails, directional line, and frame telemetry."""
    output = mask_plate_regions(frame, tracks, mask_plates=mask_plates)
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
        plate_box = track.get("plate_xyxy")
        if show_plate_boxes and isinstance(plate_box, (tuple, list)) and len(plate_box) == 4:
            px0, py0, px1, py1 = (
                int(round(float(value))) for value in plate_box
            )
            cv2.rectangle(output, (px0, py0), (px1, py1), (255, 220, 40), 1)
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
    return max(220, int(round(frame_width * 0.47)))


def compose_traffic_frame(
    frame: np.ndarray,
    tally: Mapping[str, Mapping[str, int]],
    *,
    vehicles_in_view: int,
    elapsed_s: float,
    feed: Sequence[Mapping[str, object]] = (),
    plate_reading_enabled: bool = False,
    plates_read: int = 0,
    vehicles_crossed: int = 0,
    mask_plates: bool = False,
    burn_plates: bool = False,
) -> np.ndarray:
    """Append the compact navy live panel to a BGR video frame."""
    height, width = frame.shape[:2]
    panel_width = traffic_panel_width(width)
    panel = np.full((height, panel_width, 3), (43, 38, 22), dtype=np.uint8)
    margin = 14
    text_color = (238, 242, 247)
    muted = (205, 215, 225)

    def put(text: str, x: int, y: int, scale: float = 0.4,
            color: tuple[int, int, int] = text_color, thickness: int = 1) -> None:
        if 8 <= y < height - 2:
            cv2.putText(
                panel, text[:max(1, (panel_width - x - margin) // 8)],
                (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness,
                cv2.LINE_AA,
            )

    def paste(image: object, x: int, y: int, max_width: int, max_height: int) -> None:
        if not isinstance(image, np.ndarray) or image.size == 0:
            return
        available_h = min(max_height, height - y)
        available_w = min(max_width, panel_width - x)
        if available_h <= 0 or available_w <= 0:
            return
        ratio = min(available_w / image.shape[1], available_h / image.shape[0])
        target = (
            max(1, int(round(image.shape[1] * ratio))),
            max(1, int(round(image.shape[0] * ratio))),
        )
        resized = cv2.resize(image, target, interpolation=cv2.INTER_AREA)
        panel[y:y + target[1], x:x + target[0]] = resized

    total_in = sum(int(values.get("inbound", 0)) for values in tally.values())
    total_out = sum(int(values.get("outbound", 0)) for values in tally.values())
    total = total_in + total_out
    put("VEHICLES PASSED", margin, 24, 0.58, (35, 166, 245), 2)
    put(f"{total}   IN {total_in}   OUT {total_out}", margin, 54, 0.54, text_color, 2)
    put(f"In view {vehicles_in_view}  |  {elapsed_s:.1f}s", margin, 75, 0.36, muted)
    if plate_reading_enabled:
        put(f"Plates read {plates_read} / {vehicles_crossed}", margin, 95, 0.36, muted)
    row_y = 119 if plate_reading_enabled else 106
    put("COUNTS BY TYPE", margin, row_y, 0.42, (35, 166, 245), 1)
    row_y += 21
    row_height = max(15, min(24, (height - row_y - 160) // max(len(tally), 1)))
    for category, values in tally.items():
        color = _bgr(category)
        cv2.rectangle(panel, (margin, row_y - 9), (margin + 9, row_y), color, -1)
        put(
            f"{category.title():<11} {int(values.get('total', 0)):>3}  "
            f"I {int(values.get('inbound', 0))} / O {int(values.get('outbound', 0))}",
            margin + 16, row_y, 0.35,
        )
        row_y += row_height

    latest = latest_event(feed)
    latest_y = min(height - 110, row_y + 6)
    put("LATEST VEHICLE", margin, latest_y + 8, 0.42, (35, 166, 245), 1)
    if latest is not None:
        put(
            f"{str(latest.get('class', 'other')).title()}  "
            f"#{latest.get('track_id', '?')}  "
            f"{float(latest.get('time_s', 0)):.1f}s  "
            f"{str(latest.get('direction', '')).title()}",
            margin, latest_y + 28, 0.35,
        )
        paste(latest.get("thumbnail"), margin, latest_y + 36, 76, 48)
        plate_image = latest.get("plate_zoom_image")
        if burn_plates and mask_plates and isinstance(plate_image, np.ndarray):
            plate_image = cv2.GaussianBlur(plate_image, (9, 9), 0)
        paste(plate_image if burn_plates else None, margin + 84, latest_y + 36, 180, 48)
        plate_result = latest.get("plate")
        plate_status = str(getattr(plate_result, "status", latest.get("plate_status", "")))
        if plate_status == "read" and burn_plates:
            text = str(
                getattr(plate_result, "text", "") or latest.get("plate_text", "")
            )
            if mask_plates:
                from .plates import mask_plate

                text = mask_plate(text)
            put(text, margin, latest_y + 96, 0.55, text_color, 2)
        elif plate_reading_enabled:
            cause = str(getattr(plate_result, "cause", None) or latest.get("plate_cause") or "")
            put(
                "Reading" if plate_status == "reading"
                else f"Not legible · {cause.replace('_', ' ')}",
                margin, latest_y + 96, 0.36, muted,
            )

    recent_y = latest_y + 120
    put("RECENT CROSSINGS", margin, recent_y, 0.40, (35, 166, 245), 1)
    for index, event in enumerate(feed_items(feed, limit=9)[1:]):
        y = recent_y + 19 + index * 15
        if y >= height - 2:
            break
        plate_result = event.get("plate")
        status = str(getattr(plate_result, "status", event.get("plate_status", "")))
        text = f"#{event.get('track_id', '?')} {str(event.get('class', 'other'))[:5]} "
        text += f"{float(event.get('time_s', 0)):.1f}s"
        if status == "read" and burn_plates:
            plate_text = str(
                getattr(plate_result, "text", "") or event.get("plate_text", "")
            )
            if mask_plates:
                from .plates import mask_plate

                plate_text = mask_plate(plate_text)
            text += f"  {plate_text}"
        elif plate_reading_enabled:
            text += "  Reading" if status == "reading" else "  Not legible"
        put(text, margin, y, 0.31, muted)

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
