from __future__ import annotations

import cv2
import numpy as np

from core.live_panel import (
    build_tally,
    compose_traffic_frame,
    draw_tracking_overlay,
    feed_items,
    latest_event,
    mask_plate_regions,
    sharpest_crop,
    timeline_state,
    traffic_panel_width,
)


def test_tally_counts_classes_and_directions() -> None:
    crossings = [
        {"class": "car", "direction": "inbound"},
        {"class": "car", "direction": "outbound"},
        {"class": "rickshaw", "direction": "inbound"},
        {"class": "motorcycle", "direction": "sideways"},
        {"class": "other", "direction": "outbound"},
    ]

    tally = build_tally(crossings, rickshaw_enabled=True)

    assert tally["car"] == {"inbound": 1, "outbound": 1, "total": 2}
    assert tally["rickshaw"] == {"inbound": 1, "outbound": 0, "total": 1}
    assert tally["motorcycle"]["total"] == 0
    assert tally["other"]["outbound"] == 1


def test_feed_is_newest_first_filtered_and_limited() -> None:
    events = [
        {"frame": 3, "class": "car", "event_order": 0},
        {"frame": 5, "class": "bus", "event_order": 0},
        {"frame": 5, "class": "car", "event_order": 1},
        {"frame": 1, "class": "car", "event_order": 0},
    ]

    assert [item["frame"] for item in feed_items(events, limit=2)] == [5, 5]
    assert [item["frame"] for item in feed_items(events, category="car")] == [5, 3, 1]


def test_latest_crossing_is_not_replaced_by_a_delayed_older_plate_read() -> None:
    older = {"frame": 10, "event_order": 0, "track_id": 4, "plate_text": None}
    latest = {"frame": 12, "event_order": 0, "track_id": 9, "plate_text": "NEW123"}

    older["plate_text"] = "OLD456"

    assert latest_event([older, latest]) is latest
    assert latest_event([older, latest])["track_id"] == 9


def test_mask_plate_regions_changes_only_the_plate_box() -> None:
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    frame[20:40, 25:55] = np.indices((20, 30)).sum(axis=0)[:, :, None] % 2 * 255

    masked = mask_plate_regions(
        frame,
        [{"plate_xyxy": (25, 20, 55, 40)}],
        mask_plates=True,
    )

    assert not np.array_equal(masked[20:40, 25:55], frame[20:40, 25:55])
    assert np.array_equal(masked[:15], frame[:15])


def test_sharpest_crop_keeps_the_highest_laplacian_variance() -> None:
    checker = np.indices((48, 48)).sum(axis=0) % 2 * 255
    sharp_frame = np.repeat(checker[:, :, None], 3, axis=2).astype(np.uint8)
    blurred = cv2.GaussianBlur(sharp_frame, (11, 11), 0)

    selected = sharpest_crop(blurred, (0, 0, 48, 48))
    selected = sharpest_crop(sharp_frame, (0, 0, 48, 48), selected)

    assert selected is not None
    assert np.array_equal(selected[1], sharp_frame)


def test_overlay_draws_tracking_line_trail_and_crossing_highlight() -> None:
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    overlay = draw_tracking_overlay(
        frame,
        [{"track_id": 7, "class": "car", "confidence": 0.9, "xyxy": (20, 20, 60, 60)}],
        {7: [(25, 30), (35, 40)]},
        (0, 70),
        (159, 70),
        "Inbound",
        "Outbound",
        frame_number=12,
        time_s=1.2,
        measured_fps=9.8,
        crossing_ids={7},
    )

    assert overlay.shape == frame.shape
    assert not np.array_equal(overlay, frame)
    assert np.array_equal(frame, np.zeros_like(frame))


def test_composite_frame_appends_traffic_panel() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    tally = build_tally(
        [{"class": "car", "direction": "inbound"}],
    )

    composite = compose_traffic_frame(
        frame, tally, vehicles_in_view=2, elapsed_s=3.5,
    )

    assert composite.shape == (
        frame.shape[0],
        frame.shape[1] + traffic_panel_width(frame.shape[1]),
        frame.shape[2],
    )
    assert np.array_equal(composite[:, :frame.shape[1]], frame)


def test_composite_plate_text_is_absent_by_default_and_masked_when_burned(monkeypatch) -> None:
    labels = []
    original_put_text = cv2.putText

    def capture_text(image, text, *args, **kwargs):
        labels.append(text)
        return original_put_text(image, text, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", capture_text)
    frame = np.zeros((400, 320, 3), dtype=np.uint8)
    event = {
        "track_id": 8,
        "class": "car",
        "frame": 12,
        "event_order": 0,
        "plate_status": "read",
        "plate_text": "SYNTH42",
    }

    compose_traffic_frame(
        frame,
        {},
        vehicles_in_view=1,
        elapsed_s=1.0,
        feed=[event],
        plate_reading_enabled=True,
    )
    assert not any("SYNTH42" in label for label in labels)

    labels.clear()
    compose_traffic_frame(
        frame,
        {},
        vehicles_in_view=1,
        elapsed_s=1.0,
        feed=[event],
        plate_reading_enabled=True,
        burn_plates=True,
        mask_plates=True,
    )
    assert any("SY...42" in label for label in labels)
    assert not any("SYNTH42" in label for label in labels)


def test_composite_frame_labels_unresolved_plate_as_reading(monkeypatch) -> None:
    labels = []
    original_put_text = cv2.putText

    def capture_text(image, text, *args, **kwargs):
        labels.append(text)
        return original_put_text(image, text, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", capture_text)
    compose_traffic_frame(
        np.zeros((240, 320, 3), dtype=np.uint8),
        {},
        vehicles_in_view=1,
        elapsed_s=1.0,
        feed=[{
            "track_id": 7,
            "direction": "inbound",
            "plate_status": "reading",
            "plate_display": None,
        }],
        plate_reading_enabled=True,
    )

    assert any("reading" in label.casefold() for label in labels)


def test_timeline_replay_filters_feed_to_selected_frame() -> None:
    timeline = [
        {"frame": 4, "tally": {"car": 0}},
        {"frame": 8, "tally": {"car": 1}},
    ]
    events = [
        {"frame": 5, "class": "car", "event_order": 0},
        {"frame": 9, "class": "bus", "event_order": 0},
    ]

    state, feed = timeline_state(timeline, events, frame_number=7)

    assert state == timeline[0]
    assert [item["frame"] for item in feed] == [5]
