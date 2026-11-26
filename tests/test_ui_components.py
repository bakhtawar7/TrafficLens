from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import pytest

from app.ui import components


def test_class_count_card_uses_named_class_color_and_split(monkeypatch) -> None:
    markup: list[str] = []
    metrics: list[tuple[str, object]] = []
    captions: list[str] = []
    monkeypatch.setattr(components.st, "container", lambda **_: nullcontext())
    monkeypatch.setattr(
        components.st,
        "markdown",
        lambda value, **_: markup.append(value),
    )
    monkeypatch.setattr(
        components.st,
        "metric",
        lambda label, value, **_: metrics.append((label, value)),
    )
    monkeypatch.setattr(components.st, "caption", captions.append)

    components.class_count_card("rickshaw", 3, "In 2 · out 1")

    assert "tl-class-dot--rickshaw" in markup[0]
    assert "rickshaw" in markup[0]
    assert metrics == [("Rickshaw detections", 3)]
    assert captions == ["In 2 · out 1"]


def test_plate_crop_box_preserves_crop_and_display_width(monkeypatch) -> None:
    image = np.zeros((12, 40, 3), dtype=np.uint8)
    displayed: list[tuple[object, int]] = []
    captions: list[str] = []
    monkeypatch.setattr(components.st, "container", lambda **_: nullcontext())
    monkeypatch.setattr(
        components.st,
        "image",
        lambda value, *, width: displayed.append((value, width)),
    )
    monkeypatch.setattr(components.st, "caption", captions.append)

    components.plate_crop_box(image, "40 px · low resolution", width=260)

    assert displayed == [(image, 260)]
    assert captions == ["40 px · low resolution"]


def test_status_card_keeps_the_unavailable_state_visible(monkeypatch) -> None:
    markup: list[str] = []
    monkeypatch.setattr(components.st, "container", lambda **_: nullcontext())
    monkeypatch.setattr(
        components.st,
        "markdown",
        lambda value, **_: markup.append(value),
    )

    components.status_card("Needs review flag", "Not available")

    assert any("Needs review flag" in item for item in markup)
    assert any("Not available" in item for item in markup)


def test_plate_text_is_monospace_markup_without_interpreting_text(monkeypatch) -> None:
    markup: list[str] = []
    monkeypatch.setattr(
        components.st,
        "markdown",
        lambda value, **_: markup.append(value),
    )

    components.plate_text("<AB>")

    assert markup == ['<div class="tl-plate-text">&lt;AB&gt;</div>']


def test_range_bar_renders_synthetic_endpoints(monkeypatch) -> None:
    markup: list[str] = []
    monkeypatch.setattr(
        components.st,
        "markdown",
        lambda value, **_: markup.append(value),
    )

    components.range_bar(4, 9)

    assert "class=\"tl-range-track\"" in markup[0]
    assert "<span>4</span>" in markup[0]
    assert "<span>9</span>" in markup[0]


def test_empty_state_renders_one_line_guidance(monkeypatch) -> None:
    markup: list[str] = []
    monkeypatch.setattr(
        components.st,
        "markdown",
        lambda value, **_: markup.append(value),
    )

    components.empty_state("Upload a synthetic image")

    assert 'class="tl-empty-state"' in markup[0]
    assert "Upload a synthetic image" in markup[0]


def test_loading_state_uses_a_progress_indicator(monkeypatch) -> None:
    progress: list[tuple[float, str]] = []
    monkeypatch.setattr(
        components.st,
        "progress",
        lambda value, *, text: progress.append((value, text)),
    )

    components.loading_state("Processing synthetic input")

    assert progress == [(0.0, "Processing synthetic input")]


def test_fit_frame_preserves_shape_and_centres_dark_bars() -> None:
    frame = np.zeros((200, 100, 3), dtype=np.uint8)
    fitted, geometry = components.fit_frame(frame, "16:9")

    assert geometry["scale"] == 1.0
    assert geometry["x"] == (fitted.shape[1] - frame.shape[1]) // 2
    assert fitted.shape[1] / fitted.shape[0] == pytest.approx(16 / 9, rel=0.03)
    assert fitted.shape[0] == 200


def test_fit_frame_supports_wide_source_without_stretching() -> None:
    frame = np.zeros((100, 400, 3), dtype=np.uint8)
    fitted, geometry = components.fit_frame(frame, "4:3")

    assert geometry["scale"] == pytest.approx(1.0)
    assert fitted.shape[1] / fitted.shape[0] == pytest.approx(4 / 3, rel=0.03)


def test_panel_layout_returns_equal_stage_and_panel_height() -> None:
    stage, panel = components.panel_layout_height(1200, "16:9")
    assert stage == pytest.approx(675)
    assert panel == stage


def test_video_header_and_stage_markup_show_synthetic_state(monkeypatch) -> None:
    markup: list[str] = []
    monkeypatch.setattr(
        components.st,
        "markdown",
        lambda value, **_: markup.append(value),
    )

    for status in ("IDLE", "LIVE", "DONE"):
        components.video_header_strip(status, "synthetic.mp4", "2.50s")
    stage = components.video_stage_markup(
        "data:image/jpeg;base64,c3ludGhldGlj",
        "4:3",
        3,
    )

    assert all(status in item for status, item in zip(
        ("IDLE", "LIVE", "DONE"), markup, strict=True
    ))
    assert "synthetic.mp4" in markup[0]
    assert "LIVE TRAFFIC COUNTING" in markup[0]
    assert "TRACKING 3" in stage
    assert "tl-video-stage--43" in stage
    assert "data:image/jpeg;base64,c3ludGhldGlj" in stage


def test_video_type_and_system_helpers_render_class_and_current_metrics(monkeypatch) -> None:
    markup: list[str] = []
    monkeypatch.setattr(
        components.st,
        "markdown",
        lambda value, **_: markup.append(value),
    )
    monkeypatch.setattr(components.st, "container", lambda **_: nullcontext())

    components.video_type_row("car", 4)
    components.video_system_card("SYSTEM", "12.4", "8.2")

    assert "tl-class-dot--car" in markup[0]
    assert "Car" in markup[0] and ">4<" in markup[0]
    assert "FPS" in markup[2] and "12.4" in markup[2]
    assert "DETECTOR MS" in markup[2] and "8.2" in markup[2]
