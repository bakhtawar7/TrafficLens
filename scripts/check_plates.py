"""Summarize a permissioned local plate-reading pilot from user-supplied crops."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from numbers import Real
from typing import Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import config
from core.plates import (
    PlateReader,
    create_default_plate_reader,
)

CATEGORIES = (
    "plates present but not detected",
    "detected but not legible",
    "legible but misread",
    "read exactly right",
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for row, left_char in enumerate(left, start=1):
        current = [row]
        for column, right_char in enumerate(right, start=1):
            current.append(min(
                current[-1] + 1,
                previous[column] + 1,
                previous[column - 1] + (left_char != right_char),
            ))
        previous = current
    return previous[-1]


def evaluate_plate_crops(
    image_paths: Sequence[Path],
    true_text_by_name: dict[str, str],
    reader: PlateReader,
    *,
    footage_type: str = "unspecified",
) -> dict[str, object]:
    """Evaluate crop images without retaining OCR text or pixels in the report."""
    group_counts = {category: 0 for category in CATEGORIES}
    group_widths: dict[str, list[int]] = {
        category: [] for category in CATEGORIES
    }
    misread_edits = 0
    misread_characters = 0
    read_count = 0

    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode plate crop: {image_path.name}")
        if image_path.name not in true_text_by_name:
            raise ValueError(f"No true-text CSV row for {image_path.name}")

        detections = reader.find_plates(image)
        if not detections:
            group_counts[CATEGORIES[0]] += 1
            continue
        detection = max(
            detections,
            key=lambda item: (
                max(0.0, item.box[2] - item.box[0])
                * max(0.0, item.box[3] - item.box[1]),
                item.confidence,
            ),
        )
        x0, y0, x1, y1 = (
            int(round(float(value))) for value in detection.box
        )
        height, width = image.shape[:2]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(width, x1), min(height, y1)
        plate_width = max(0, x1 - x0)
        if plate_width < config.PLATE_MIN_WIDTH_PX or y1 <= y0:
            group_counts[CATEGORIES[1]] += 1
            group_widths[CATEGORIES[1]].append(plate_width)
            continue

        prediction = reader.read_text(image[y0:y1, x0:x1].copy())
        raw_ocr_confidence = prediction.confidence if prediction is not None else 0.0
        if isinstance(raw_ocr_confidence, Real):
            ocr_confidence = float(raw_ocr_confidence)
        else:
            confidence_values = np.asarray(raw_ocr_confidence, dtype=float)
            ocr_confidence = (
                float(np.nan_to_num(confidence_values).mean())
                if confidence_values.size else 0.0
            )
        confidence = (
            max(0.0, min(float(detection.confidence), 1.0))
            * max(0.0, min(ocr_confidence, 1.0))
        )
        recognized = prediction.text.strip() if prediction is not None else ""
        truth = true_text_by_name[image_path.name]
        if not recognized or confidence < config.PLATE_MIN_COMBINED_CONFIDENCE:
            group_counts[CATEGORIES[1]] += 1
            group_widths[CATEGORIES[1]].append(plate_width)
            continue
        read_count += 1
        if recognized == truth:
            group_counts[CATEGORIES[3]] += 1
            group_widths[CATEGORIES[3]].append(plate_width)
        else:
            group_counts[CATEGORIES[2]] += 1
            group_widths[CATEGORIES[2]].append(plate_width)
            misread_edits += _edit_distance(recognized, truth)
            misread_characters += max(len(truth), 1)

    group_counts = {
        category: {
            "count": group_counts[category],
            "median_plate_width_px": (
                statistics.median(widths) if widths else None
            ),
        }
        for category, widths in group_widths.items()
    }
    return {
        "label": (
            f"pilot, n={len(image_paths)}, footage type: {footage_type}"
        ),
        "n": len(image_paths),
        "plates_read": read_count,
        "groups": group_counts,
        "legible_misread_character_error_rate": (
            misread_edits / misread_characters
            if misread_characters else None
        ),
    }


def _load_labels(csv_path: Path) -> dict[str, str]:
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_filename", "true_text"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                "The truth CSV must have image_filename and true_text columns."
            )
        labels: dict[str, str] = {}
        for row in reader:
            filename = (row.get("image_filename") or "").strip()
            text = (row.get("true_text") or "").strip()
            if not filename or not text:
                raise ValueError("Every truth CSV row must include a filename and text.")
            if filename in labels:
                raise ValueError(f"Duplicate truth CSV row for {filename}.")
            labels[filename] = text
    return labels


def _inside_project(path: Path) -> bool:
    try:
        path.resolve().relative_to(ROOT.resolve())
        return True
    except ValueError:
        return False


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--footage-type", required=True)
    parser.add_argument(
        "--output", type=Path, default=config.RESULTS_DIR / "plate_check.json"
    )
    args = parser.parse_args(argv)
    image_dir = args.images.resolve()
    if _inside_project(image_dir):
        parser.error("Keep plate crops outside the repository; use a folder outside the project.")
    if _inside_project(args.labels.resolve()):
        parser.error("Keep the true-text CSV outside the repository.")
    if not image_dir.is_dir():
        parser.error(f"Image folder does not exist: {image_dir}")

    try:
        labels = _load_labels(args.labels)
        image_paths = sorted(
            path for path in image_dir.iterdir()
            if path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES
        )
        if not image_paths:
            raise ValueError("No supported plate crop images found.")
        if set(labels) != {path.name for path in image_paths}:
            raise ValueError("The truth CSV filenames must match the image folder exactly.")
        reader = create_default_plate_reader()
        report = evaluate_plate_crops(
            image_paths,
            labels,
            reader,
            footage_type=args.footage_type,
        )
        output_path = args.output.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
