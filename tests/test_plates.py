from __future__ import annotations

import numpy as np
import pytest
import cv2

from core import config
from core.plates import (
    LOW_CONFIDENCE,
    NOT_DETECTED,
    TOO_SMALL,
    PlateDetection,
    PlateObservation,
    PlateOCR,
    PlateTracker,
    choose_plate,
    composite_plate_text,
    display_plate,
    export_crossing_rows,
    load_plate_formats,
    make_zoomed_plate_picture,
    mask_plate,
    matching_plate_format,
    observe_vehicle_crop,
    read_image_plates,
    sanitize_plate_event,
)


class StubPlateReader:
    def __init__(self, detections=(), predictions=()):
        self.detections = detections
        self.predictions = iter(predictions)
        self.detected_crops = []

    def find_plates(self, vehicle_crop):
        self.detected_crops.append(vehicle_crop.shape)
        return self.detections

    def read_text(self, plate_crop):
        return next(self.predictions)


def _observation(text, confidence, *, width=80, crop=None, cause=None):
    return PlateObservation(
        text=text,
        detector_confidence=confidence,
        ocr_confidence=confidence,
        plate_width_px=width,
        crop=crop,
        cause=cause,
    )


def test_plate_reader_protocol_adapter_with_stub() -> None:
    crop = np.zeros((40, 100, 3), dtype=np.uint8)
    reader = StubPlateReader(
        [PlateDetection((10, 5, 90, 30), 0.9)],
        [PlateOCR("SYNTH42", [0.8, 0.9])],
    )

    result = observe_vehicle_crop(reader, crop)

    assert result.text == "SYNTH42"
    assert result.detector_confidence == pytest.approx(0.9)
    assert result.ocr_confidence == pytest.approx(0.85)
    assert result.plate_width_px == 80
    assert result.cause is None
    assert reader.detected_crops == [crop.shape]


@pytest.mark.parametrize(
    ("detections", "predictions", "cause"),
    [
        ([], [], NOT_DETECTED),
        ([PlateDetection((5, 5, 45, 25), 0.9)], [], TOO_SMALL),
        (
            [PlateDetection((5, 5, 85, 25), 0.5)],
            [PlateOCR("SYNTH42", 0.8)],
            LOW_CONFIDENCE,
        ),
    ],
)
def test_unqualified_plate_readings_record_the_reason(
    detections, predictions, cause
) -> None:
    reader = StubPlateReader(detections, predictions)
    result = observe_vehicle_crop(
        reader, np.zeros((50, 100, 3), dtype=np.uint8)
    )
    assert result.text is None
    assert result.cause == cause


def test_weighted_vote_uses_only_qualified_recent_readings() -> None:
    readings = [
        _observation("OLD999", 1.0),
        _observation("SYNTH42", 0.8),
        _observation("SYNTH42", 0.8),
        _observation("OTHER11", 0.9, cause=LOW_CONFIDENCE),
        _observation("SYNTH24", 0.9),
    ]

    decision = choose_plate(
        readings,
        maximum_readings=4,
        minimum_combined_confidence=0.5,
    )

    assert decision.text == "SYNTH42"
    assert decision.cause is None
    assert decision.combined_confidence == pytest.approx(0.64)


def test_weighted_vote_breaks_equal_weights_by_most_recent_reading() -> None:
    decision = choose_plate(
        [_observation("SYNTH42", 0.8), _observation("SYNTH24", 0.8)]
    )
    assert decision.text == "SYNTH24"


def test_masking_handles_empty_and_short_strings_without_duplication() -> None:
    source = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 4
    for length in range(len(source) + 1):
        text = source[:length]
        masked = mask_plate(text)
        assert len(masked) == len(text)
        if length <= 4:
            assert masked == text
        else:
            assert masked == text[:2] + "." * (length - 4) + text[-2:]
    assert display_plate("SYNTH42", "Masked") == "SY...42"
    assert display_plate("SYNTH42", "Full") == "SYNTH42"


def test_plate_formats_are_empty_by_default_and_reject_invalid_entries(tmp_path) -> None:
    assert load_plate_formats() == ()

    invalid_regex = tmp_path / "invalid_regex.json"
    invalid_regex.write_text(
        '[{"name":"example","pattern":"["}]', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="invalid regular expression"):
        load_plate_formats(invalid_regex)

    invalid_shape = tmp_path / "invalid_shape.json"
    invalid_shape.write_text('{"format":"SYNTH"}', encoding="utf-8")
    with pytest.raises(ValueError, match="JSON list"):
        load_plate_formats(invalid_shape)


def test_expected_format_match_does_not_rewrite_recognized_text() -> None:
    import re

    formats = (("synthetic", re.compile(r"SYNTH[0-9]{2}")),)
    recognized = "SYNTH42"
    assert matching_plate_format(recognized, formats) == "synthetic"
    assert matching_plate_format("SYNTHXX", formats) is None
    assert recognized == "SYNTH42"


def test_plate_text_is_excluded_from_exports_and_masked_composite_by_default() -> None:
    event = {"plate_text": "SYNTH42", "plate_cause": None}
    fields, rows = export_crossing_rows(
        [{"track_id": 1, **event}],
        include_plate_text=False,
    )
    assert "plate_text" not in fields
    assert "SYNTH42" not in str(rows)
    assert composite_plate_text(event, burn_full=False) == "SY...42"


def test_plate_text_is_included_only_after_explicit_export_opt_in() -> None:
    fields, rows = export_crossing_rows(
        [{"track_id": 1, "plate_text": "SYNTH42"}],
        include_plate_text=True,
    )
    assert "plate_text" in fields
    assert rows[0]["plate_text"] == "SYNTH42"
    assert composite_plate_text({"plate_text": "SYNTH42"}, burn_full=True) == "SYNTH42"


def test_plate_defaults_are_pre_registered_and_conservative() -> None:
    assert config.PLATE_MIN_WIDTH_PX == 60
    assert config.PLATE_MIN_COMBINED_CONFIDENCE == pytest.approx(0.5)
    assert config.PLATE_MAX_READINGS_PER_TRACK == 8


def _tracker_frame() -> np.ndarray:
    return np.zeros((240, 320, 3), dtype=np.uint8)


def test_tracker_samples_only_in_band_and_at_configured_interval() -> None:
    reader = StubPlateReader(
        [PlateDetection((10, 10, 90, 30), 0.9)],
        [PlateOCR("SYNTH42", 0.9), PlateOCR("SYNTH42", 0.9)],
    )
    tracker = PlateTracker(
        reader, (0, 120), (319, 120), fps=10, approach_band_px=20,
        every_n_frames=3,
    )
    frame = _tracker_frame()
    vehicle = (10, 20, 210, 100)

    tracker.update(frame, 1, vehicle, 0)
    tracker.update(frame, 1, vehicle, 1)
    tracker.update(frame, 1, vehicle, 2)
    assert len(reader.detected_crops) == 1

    tracker.update(frame, 1, vehicle, 3)
    assert len(reader.detected_crops) == 1  # Confident read stops sampling.

    outside_reader = StubPlateReader()
    outside = PlateTracker(
        outside_reader, (0, 200), (319, 200), fps=10,
        approach_band_px=10,
    )
    outside.update(frame, 2, vehicle, 0)
    assert outside_reader.detected_crops == []


def test_tracker_samples_during_configured_post_crossing_window() -> None:
    reader = StubPlateReader(
        [PlateDetection((10, 10, 90, 30), 0.9)],
        [PlateOCR("SYNTH42", 0.9)],
    )
    tracker = PlateTracker(
        reader, (0, 200), (319, 200), fps=10,
        approach_band_px=1, post_crossing_window_s=1,
    )

    tracker.update(_tracker_frame(), 1, (10, 20, 210, 100), 0, crossed=True)
    assert len(reader.detected_crops) == 1

    no_plate_reader = StubPlateReader()
    tracker = PlateTracker(
        no_plate_reader, (0, 200), (319, 200), fps=10,
        approach_band_px=1, post_crossing_window_s=1,
    )
    tracker.update(_tracker_frame(), 1, (10, 20, 210, 100), 0, crossed=True)
    tracker.update(_tracker_frame(), 1, (10, 20, 210, 100), 10)
    tracker.update(_tracker_frame(), 1, (10, 20, 210, 100), 11)
    assert len(no_plate_reader.detected_crops) == 2
    tracker.update(_tracker_frame(), 1, (10, 20, 210, 100), 12)
    assert len(no_plate_reader.detected_crops) == 2


def test_tracker_keeps_track_results_isolated_and_reports_each_failure_cause() -> None:
    frame = _tracker_frame()
    reader = StubPlateReader(
        [PlateDetection((10, 10, 90, 30), 0.9)],
        [PlateOCR("FIRST42", 0.9), PlateOCR("SECOND42", 0.9)],
    )
    tracker = PlateTracker(
        reader, (0, 120), (319, 120), fps=10, approach_band_px=20,
        every_n_frames=1,
    )
    vehicle = (10, 20, 210, 100)
    assert tracker.update(frame, 11, vehicle, 0).text == "FIRST42"
    assert tracker.update(frame, 22, vehicle, 0).text == "SECOND42"
    assert tracker.result(11).text == "FIRST42"
    assert tracker.result(22).text == "SECOND42"

    cases = (
        (StubPlateReader(), (10, 20, 30, 50), TOO_SMALL),
        (StubPlateReader(), vehicle, NOT_DETECTED),
        (
            StubPlateReader(
                [PlateDetection((10, 10, 90, 30), 0.4)],
                [PlateOCR("WEAK42", 0.4)],
            ),
            vehicle,
            LOW_CONFIDENCE,
        ),
    )
    for track_id, (case_reader, box, cause) in enumerate(cases, start=30):
        case_tracker = PlateTracker(
            case_reader, (0, 120), (319, 120), fps=10,
            approach_band_px=200, every_n_frames=1,
        )
        case_tracker.update(frame, track_id, box, 0)
        assert case_tracker.finalize_track(track_id).cause == cause


def test_zoomed_plate_picture_preserves_aspect_and_handles_tiny_crop() -> None:
    frame = np.arange(100 * 200 * 3, dtype=np.uint8).reshape((100, 200, 3))
    box = (40, 30, 100, 50)
    zoomed = make_zoomed_plate_picture(frame, box)
    assert zoomed.image is not None
    assert zoomed.image.shape[1] == config.PLATE_ZOOM_WIDTH_PX
    assert zoomed.image.shape[0] == round(24 * 260 / 68)
    assert not zoomed.low_resolution

    crop = frame[28:52, 36:104]
    expected = cv2.resize(
        crop, (260, round(crop.shape[0] * 260 / crop.shape[1])),
        interpolation=cv2.INTER_CUBIC,
    )
    np.testing.assert_array_equal(zoomed.image, expected)

    small = make_zoomed_plate_picture(frame, (40, 30, 70, 50))
    assert small.image is not None
    assert small.low_resolution
    missing = make_zoomed_plate_picture(frame, (250, 150, 260, 160))
    assert missing.image is None
    assert missing.placeholder == "Plate crop unavailable."


def test_tracker_clear_drops_results_and_event_sanitizer_gates_plate_data() -> None:
    frame = _tracker_frame()
    reader = StubPlateReader(
        [PlateDetection((10, 10, 90, 30), 0.9)],
        [PlateOCR("SYNTH42", 0.9)],
    )
    tracker = PlateTracker(
        reader, (0, 120), (319, 120), fps=10, approach_band_px=20,
        every_n_frames=1,
    )
    result = tracker.update(frame, 1, (10, 20, 210, 100), 0)
    event = {
        "track_id": 1,
        "plate": result,
        "plate_text": result.text,
        "plate_crop": result.chosen_crop,
        "plate_display": "SY...42",
    }

    default_export = sanitize_plate_event(event)
    assert "plate" not in default_export
    assert "plate_text" not in default_export
    assert "plate_crop" not in default_export
    assert "plate_display" not in default_export
    explicit_export = sanitize_plate_event(event, include_plate_text=True)
    assert explicit_export["plate"]["text"] == "SYNTH42"
    assert "plate_crop" not in explicit_export

    tracker.finalize_track(1)
    tracker.clear()
    assert tracker.finalize_track(1).cause == NOT_DETECTED


def test_image_plate_helper_uses_detection_geometry_and_respects_disabled_mode() -> None:
    from core.detector import Detection

    image = _tracker_frame()
    detection = Detection(2, "car", 0.9, (10, 20, 210, 100))
    reader = StubPlateReader(
        [PlateDetection((10, 5, 90, 25), 0.9)],
        [PlateOCR("SYNTH42", 0.9)],
    )

    results = read_image_plates(image, [detection], reader, enabled=True)
    assert len(results) == 1
    assert results[0].track_id == 0
    assert results[0].text == "SYNTH42"
    assert results[0].chosen_reading.plate_box_in_frame == (20, 25, 100, 45)
    assert read_image_plates(image, [detection], reader, enabled=False) == ()
