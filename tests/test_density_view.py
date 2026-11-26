from __future__ import annotations

import numpy as np

from app.ui import density
from app.ui.image_tab import _build_html_report
from core.counting import build_count_result
from core.detector import Detection


def test_density_map_is_bounded_and_accumulates_boxes_across_frames():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    heat = density.new_density_map(frame.shape)
    assert max(heat.shape) <= 640

    box = (500, 300, 700, 500)
    density.add_box_density(heat, frame.shape, [box])
    first_total = float(heat.sum())
    density.add_box_density(heat, frame.shape, [box])
    assert float(heat.sum()) > first_total

    overlay = density.density_overlay(frame, heat)
    assert overlay.shape == (*heat.shape, 3)
    assert np.any(overlay != 0)


def test_html_run_summary_has_requested_provenance_without_private_or_evaluation_data():
    result = build_count_result(
        detections=[
            Detection(2, "car", 0.9, (1, 2, 20, 30)),
            Detection(7, "truck", 0.7, (30, 2, 50, 30)),
        ],
        selected_classes=["car", "truck"],
        confidence_threshold=0.25,
        model_name="YOLOv8n",
        image_width=64,
        image_height=48,
        inference_ms=12.5,
    )
    report = _build_html_report(
        "sample.png",
        "content-hash",
        "settings-hash",
        result,
        {
            "count_range_min": 2,
            "count_range_max": 3,
            "agreement_count": 0.5,
            "agreement_box": 0.75,
            "flag_status": "needs review",
        },
        True,
        "2026-01-01T00:00:00Z",
        results=[result],
        settings_hashes={
            "Default settings": "settings-hash",
            "Fine-tuned settings": "fine-hash",
        },
    )

    for expected in (
        "sample.png",
        "content-hash",
        "settings-hash",
        "fine-hash",
        "YOLOv8n",
        "Experimental",
        "2–3",
        "needs review",
        "2026-01-01T00:00:00Z",
        'href="#limitations"',
        "<th>car</th>",
        "<th>truck</th>",
        "<td>1</td>",
    ):
        assert expected in report
    for forbidden in ("accuracy", "1.62", "paired images", "plate_text", "SYNTH42"):
        assert forbidden.casefold() not in report.casefold()
