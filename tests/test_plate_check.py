from __future__ import annotations

import cv2
import numpy as np

from core.plates import PlateDetection, PlateOCR
from scripts.check_plates import CATEGORIES, evaluate_plate_crops


class SyntheticPlateReader:
    def find_plates(self, vehicle_crop):
        kind = int(vehicle_crop[0, 0, 0])
        if kind == 0:
            return ()
        width = 40 if kind == 1 else 70
        return (PlateDetection((5, 5, 5 + width, 25), 0.9),)

    def read_text(self, plate_crop):
        kind = int(plate_crop[0, 0, 0])
        if kind == 2:
            return PlateOCR("", 0.0)
        if kind == 3:
            return PlateOCR("SYNTH24", 0.9)
        return PlateOCR("SYNTH42", 0.9)


def test_plate_check_groups_and_reports_synthetic_opencv_crops(tmp_path) -> None:
    image_paths = []
    labels = {}
    for index, kind in enumerate(range(5)):
        image = np.zeros((40, 100, 3), dtype=np.uint8)
        image[0, 0] = (kind, 0, 0)
        image[5, 5] = (kind, 0, 0)
        cv2.putText(
            image,
            "SYNTH42",
            (5, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        path = tmp_path / f"synthetic_{index}.png"
        assert cv2.imwrite(str(path), image)
        image_paths.append(path)
        labels[path.name] = "SYNTH42"

    report = evaluate_plate_crops(
        image_paths,
        labels,
        SyntheticPlateReader(),
        footage_type="synthetic OpenCV drawings",
    )

    assert report["label"] == "pilot, n=5, footage type: synthetic OpenCV drawings"
    assert report["n"] == 5
    assert report["plates_read"] == 2
    assert [report["groups"][category]["count"] for category in CATEGORIES] == [
        1, 2, 1, 1
    ]
    assert report["groups"][CATEGORIES[0]]["median_plate_width_px"] is None
    assert report["groups"][CATEGORIES[1]]["median_plate_width_px"] == 55
    assert report["legible_misread_character_error_rate"] == 2 / 7
    assert "SYNTH42" not in str(report)
