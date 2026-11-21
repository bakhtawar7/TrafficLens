from __future__ import annotations

import cv2
import numpy as np

from core.live_panel import (
    build_tally,
    compose_traffic_frame,
    draw_tracking_overlay,
    feed_items,
    sharpest_crop,
    timeline_state,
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

    assert composite.shape[0] == frame.shape[0]
    assert composite.shape[1] > frame.shape[1]
    assert np.array_equal(composite[:, :frame.shape[1]], frame)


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
