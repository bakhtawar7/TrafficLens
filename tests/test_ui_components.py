from __future__ import annotations

from contextlib import nullcontext

import numpy as np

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
