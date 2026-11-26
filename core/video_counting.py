"""Vehicle tracking and virtual-line counts for video.

Two entry points:
- ``process_video_upload``: for files uploaded through the UI.  No provenance row
  is required.  Used only by the interactive tab.
- ``process_video``: for sample clips stored in ``data/samples/video/``.  A
  complete PROVENANCE.csv row is still required for those files.

Both share the same counting kernel (``_run_counting_loop``).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import math
import shutil
import subprocess
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Protocol, Sequence
from urllib.parse import urlparse

import cv2
import numpy as np
import supervision as sv

from . import config, live_panel, plates, settings
from .detector import Detection, Detector

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public error type
# ---------------------------------------------------------------------------

class VideoProcessingError(ValueError):
    """A human-readable error for video pipeline failures."""


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VideoCountResult:
    """Summary of one completed (or stopped) video pass."""

    inbound: int
    outbound: int
    crossings: tuple[dict, ...]
    frames_processed: int
    width: int
    height: int
    fps: float
    confidence: float
    model: str
    # Per-class and track statistics
    inbound_by_class: dict[str, int] = field(default_factory=dict)
    outbound_by_class: dict[str, int] = field(default_factory=dict)
    track_count: int = 0
    fragment_count: int = 0
    partial: bool = False
    source_note: str = ""
    feed_events: tuple[dict, ...] = ()
    timeline: tuple[dict, ...] = ()
    quality_preset: str = "Full"
    plates_read: int = 0
    plates_not_legible: int = 0


# ---------------------------------------------------------------------------
# Tracker protocol
# ---------------------------------------------------------------------------

class _Tracker(Protocol):
    def update(self, detections: sv.Detections) -> sv.Detections:
        ...


# ---------------------------------------------------------------------------
# Provenance gate (kept for sample clips)
# ---------------------------------------------------------------------------

def verify_video_provenance(
    filename: str, provenance_csv: Path = config.VIDEO_PROVENANCE_CSV
) -> dict[str, str]:
    """Require a complete provenance record for a sample clip filename."""
    path = Path(provenance_csv)
    if not path.is_file():
        raise VideoProcessingError(
            f"No video provenance file found at {path}. "
            "Add a row to data/samples/video/PROVENANCE.csv first."
        )
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    matches = [
        row for row in rows
        if (row.get("filename") or "").strip().casefold() == Path(filename).name.casefold()
    ]
    if len(matches) != 1:
        raise VideoProcessingError(
            f"No unique provenance row for {Path(filename).name}. "
            "Add its source URL, author, licence text, and download date to PROVENANCE.csv."
        )

    row = matches[0]
    required = ("source_url", "author", "licence_text", "download_date")
    missing = [f for f in required if not (row.get(f) or "").strip()]
    if missing:
        raise VideoProcessingError(
            f"Video provenance for {Path(filename).name} is incomplete: "
            f"{', '.join(missing)}."
        )
    parsed_url = urlparse(row["source_url"].strip())
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
        raise VideoProcessingError(
            "Video provenance source_url must be an HTTP(S) URL."
        )
    try:
        date.fromisoformat(row["download_date"].strip())
    except ValueError as error:
        raise VideoProcessingError(
            "Video provenance download_date must use YYYY-MM-DD format."
        ) from error
    return {f: (row.get(f) or "").strip() for f in ("filename", *required)}


def list_sample_clips(
    provenance_csv: Path = config.VIDEO_PROVENANCE_CSV,
) -> list[dict[str, str]]:
    """Return rows from PROVENANCE.csv whose clip file exists in VIDEO_SAMPLES_DIR."""
    if not provenance_csv.is_file():
        return []
    with provenance_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result = []
    for row in rows:
        filename = (row.get("filename") or "").strip()
        if not filename:
            continue
        clip_path = config.VIDEO_SAMPLES_DIR / filename
        if clip_path.is_file():
            result.append(
                {
                    "filename": filename,
                    "path": str(clip_path),
                    "author": (row.get("author") or "").strip(),
                    "licence_text": (row.get("licence_text") or "").strip(),
                    "source_url": (row.get("source_url") or "").strip(),
                }
            )
    return result


# ---------------------------------------------------------------------------
# Video validation
# ---------------------------------------------------------------------------

def validate_video_file(
    path: Path,
    *,
    max_bytes: int = config.MAX_VIDEO_UPLOAD_BYTES,
    max_seconds: float = config.VIDEO_DEFAULT_MAX_SECONDS,
    default_fps: float = config.VIDEO_DEFAULT_FPS,
) -> dict:
    """Open ``path`` with OpenCV and return metadata, raising ``VideoProcessingError`` on any problem.

    Returns a dict with keys: width, height, fps, assumed_fps, frame_count, duration_s.
    ``assumed_fps`` is True when the container reported 0/NaN and the default was used.
    """
    size = path.stat().st_size
    if size == 0:
        raise VideoProcessingError(
            "The uploaded file is empty (0 bytes). "
            "Check that the upload completed and try again."
        )
    if size > max_bytes:
        limit_mb = max_bytes // (1024 * 1024)
        raise VideoProcessingError(
            f"The video is {size // (1024*1024)} MB, which exceeds the {limit_mb} MB limit. "
            "Trim the clip before uploading. Example ffmpeg command:\n\n"
            "    ffmpeg -i input.mp4 -ss 0 -t 60 -c copy trimmed.mp4"
        )

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoProcessingError(
            f"Could not open the video file '{path.name}'. "
            "The file may be corrupt or use a codec OpenCV cannot decode. "
            "If the file uses HEVC (H.265), convert it first:\n\n"
            "    ffmpeg -i input.mp4 -vcodec libx264 -acodec aac converted.mp4"
        )
    try:
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count_prop = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Try reading a first frame to catch zero-frame or unreadable files
        ok, _ = cap.read()
    finally:
        cap.release()

    if not ok or width <= 0 or height <= 0:
        raise VideoProcessingError(
            f"'{path.name}' has no readable frames or invalid dimensions. "
            "The file may be corrupt or truncated."
        )

    assumed_fps = False
    if not math.isfinite(raw_fps) or raw_fps <= 0:
        fps = default_fps
        assumed_fps = True
    else:
        fps = raw_fps

    # frame_count from the container header is often unreliable; use it only as a hint
    if frame_count_prop > 0:
        duration_s = frame_count_prop / fps
    else:
        duration_s = None  # will be measured during processing

    return {
        "width": width,
        "height": height,
        "fps": fps,
        "assumed_fps": assumed_fps,
        "frame_count": frame_count_prop if frame_count_prop > 0 else None,
        "duration_s": duration_s,
    }


def file_content_hash(path: Path) -> str:
    """Return the SHA-256 of ``path``'s bytes."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def crossing_csv_with_source_note(csv_data: bytes, source_note: str) -> bytes:
    """Return a crossing CSV with explicit run-note metadata and no media content."""
    try:
        reader = csv.DictReader(io.StringIO(csv_data.decode("utf-8-sig")))
        original_fields = reader.fieldnames or []
        rows = list(reader)
    except (UnicodeDecodeError, csv.Error) as error:
        raise VideoProcessingError("The crossing CSV could not be updated with its source note.") from error

    fields = ["record_type", *[field for field in original_fields if field not in {
        "record_type", "source_note"
    }], "source_note"]
    crossing_fields = ("track_id", "frame", "time_s", "direction", "class")
    crossing_rows = [
        row for row in rows
        if any((row.get(field) or "").strip() for field in crossing_fields)
    ]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    if crossing_rows:
        for row in crossing_rows:
            row["record_type"] = "crossing"
            row["source_note"] = source_note
            writer.writerow(row)
    else:
        writer.writerow({"record_type": "run_metadata", "source_note": source_note})
    return output.getvalue().encode("utf-8")


QUALITY_PRESETS: dict[str, tuple[int | None, int]] = {
    "Fast": (640, 2),
    "Balanced": (960, 1),
    "Full": (None, 1),
}


def load_enabled_pipeline_model_keys(
    path: Path = config.PIPELINE_MODELS_JSON,
) -> tuple[str, ...]:
    """Return the configured enabled pretrained models for the video pipeline."""
    try:
        return config.load_enabled_model_keys(path)
    except ValueError as error:
        raise VideoProcessingError(
            f"Could not load enabled pipeline models from {path}: {error}"
        ) from error


def load_pipeline_model_key(
    path: Path = config.PIPELINE_MODELS_JSON,
) -> str:
    """Return the default video model, restricted to configured enabled models."""
    eligible = load_enabled_pipeline_model_keys(path)
    if config.DEFAULT_MODEL_NAME in eligible:
        return config.DEFAULT_MODEL_NAME
    return eligible[0]


def rickshaw_model_is_enabled(
    path: Path = config.PIPELINE_MODELS_JSON,
) -> bool:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise VideoProcessingError(
            f"Could not load enabled pipeline models from {path}: {error}"
        ) from error
    return (
        record.get("rickshaw_model") == config.FINETUNED_MODEL_KEY
        and record.get("rickshaw_model_enabled") is True
    )


def _resize_for_quality(
    frame: np.ndarray,
    max_dimension: int | None,
) -> tuple[np.ndarray, float]:
    if max_dimension is None or max(frame.shape[:2]) <= max_dimension:
        return frame, 1.0
    scale = max_dimension / max(frame.shape[:2])
    resized = cv2.resize(
        frame,
        (max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def benchmark_quality_presets(
    video_path: Path,
    detector: Detector,
    *,
    settings_path: Path = config.FINAL_SETTINGS_JSON,
    sample_inferences: int = 8,
) -> dict[str, float]:
    """Measure source-frame throughput for each preset on the current machine."""
    model_key = load_pipeline_model_key()
    model_settings = settings.settings_record(settings_path)["models"].get(model_key)
    if not model_settings:
        raise VideoProcessingError(
            f"Frozen settings do not include enabled model {model_key!r}."
        )
    confidence = float(model_settings["confidence"])
    input_size = model_settings.get("input_size")
    nms_iou = model_settings.get("nms_iou") if model_settings.get("uses_nms") else None
    warmup = getattr(detector, "warmup", None)
    if callable(warmup):
        warmup()

    measured: dict[str, float] = {}
    for name, (max_dimension, stride) in QUALITY_PRESETS.items():
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            capture.release()
            raise VideoProcessingError(f"Could not open '{video_path.name}' for speed test.")
        source_frames = 0
        inferences = 0
        started = time.perf_counter()
        try:
            while inferences < sample_inferences:
                ok, frame = capture.read()
                if not ok:
                    break
                source_frames += 1
                if (source_frames - 1) % stride:
                    continue
                resized, _ = _resize_for_quality(frame, max_dimension)
                detector.detect(
                    resized, confidence, input_size=input_size, nms_iou=nms_iou
                )
                inferences += 1
        finally:
            capture.release()
        elapsed = time.perf_counter() - started
        if inferences == 0:
            raise VideoProcessingError(
                f"No readable video frames were available to measure the {name} preset."
            )
        measured[name] = source_frames / max(elapsed, 1e-9)
    return measured


# ---------------------------------------------------------------------------
# ByteTrack factory
# ---------------------------------------------------------------------------

def _create_bytetrack(frame_rate: float, confidence: float) -> _Tracker:
    try:
        from trackers import ByteTrackTracker
    except ImportError as error:
        raise VideoProcessingError(
            "ByteTrack is unavailable. Install the project requirements, including "
            "the Roboflow trackers package, before processing video."
        ) from error
    return ByteTrackTracker(
        frame_rate=frame_rate,
        track_activation_threshold=confidence,
        high_conf_det_threshold=max(confidence, 0.6),
        minimum_consecutive_frames=2,
    )


def _apply_plate_result(
    event: dict,
    result: plates.PlateResult,
    *,
    burn_full: bool,
) -> None:
    reading = result.chosen_reading or (
        result.readings[-1] if result.readings else None
    )
    reading_key = (
        (reading.track_id, reading.frame, reading.plate_box_in_frame)
        if reading is not None else None
    )
    zoomed_image = event.get("plate_zoom_image")
    plate_crop = event.get("plate_crop")
    zoomed_width = int(event.get("plate_original_width_px", 0))
    low_resolution = bool(event.get("plate_low_resolution", False))
    if reading_key != event.get("_plate_reading_key"):
        zoomed_image = None
        plate_crop = reading.plate_crop.copy() if reading is not None else None
        zoomed_width = 0
        low_resolution = False
    if reading is not None and reading_key != event.get("_plate_reading_key"):
        zoomed = plates.make_zoomed_plate_picture(
            reading.plate_crop,
            (0, 0, reading.plate_crop.shape[1], reading.plate_crop.shape[0]),
        )
        zoomed_image = zoomed.image.copy() if zoomed.image is not None else None
        zoomed_width = zoomed.original_width_px
        low_resolution = zoomed.low_resolution
    event.update(
        {
            "plate": result,
            "plate_status": result.status,
            "plate_text": result.text,
            "plate_cause": result.cause,
            "plate_detector_confidence": (
                reading.detection_confidence if reading is not None else 0.0
            ),
            "plate_ocr_confidence": (
                reading.ocr_confidence if reading is not None else 0.0
            ),
            "plate_width_px": (
                reading.plate_width_px if reading is not None else 0
            ),
            "plate_crop": (
                plate_crop
            ),
            "plate_zoom_image": zoomed_image,
            "plate_original_width_px": zoomed_width,
            "plate_low_resolution": low_resolution,
            "_plate_reading_key": reading_key,
            "plate_display": plates.composite_plate_text(
                {"plate": result},
                burn_full=burn_full,
            ),
            "matches_expected_format": result.matches_expected_format,
        }
    )


# ---------------------------------------------------------------------------
# Detection helpers
# ---------------------------------------------------------------------------

def _to_supervision_detections(
    detections: list[Detection],
    *,
    include_other: bool = False,
) -> sv.Detections:
    vehicles = [
        detection for detection in detections
        if detection.class_name in config.TARGET_CLASS_NAMES
        or (
            include_other
            and live_panel.traffic_category(
                detection.class_name, rickshaw_enabled=True
            ) == "other"
        )
        or (include_other and detection.class_name == "rickshaw")
    ]
    if not vehicles:
        return sv.Detections(
            xyxy=np.empty((0, 4), dtype=np.float32),
            confidence=np.empty((0,), dtype=np.float32),
            class_id=np.empty((0,), dtype=np.int32),
        )
    return sv.Detections(
        xyxy=np.asarray([d.xyxy for d in vehicles], dtype=np.float32),
        confidence=np.asarray([d.confidence for d in vehicles], dtype=np.float32),
        class_id=np.asarray([d.class_id for d in vehicles], dtype=np.int32),
    )


def _box_iou(left: Sequence[float], right: Sequence[float]) -> float:
    x0 = max(float(left[0]), float(right[0]))
    y0 = max(float(left[1]), float(right[1]))
    x1 = min(float(left[2]), float(right[2]))
    y1 = min(float(left[3]), float(right[3]))
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    left_area = max(0.0, float(left[2]) - float(left[0])) * max(
        0.0, float(left[3]) - float(left[1])
    )
    right_area = max(0.0, float(right[2]) - float(right[0])) * max(
        0.0, float(right[3]) - float(right[1])
    )
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def reconcile_rickshaw_detections(
    detections: Sequence[Detection],
    rickshaw_detections: Sequence[Detection],
    *,
    iou_threshold: float = 0.5,
) -> list[Detection]:
    """Replace overlapping base vehicle boxes with rickshaw-aware boxes."""
    reconciled = list(detections)
    for candidate in sorted(
        rickshaw_detections, key=lambda detection: detection.confidence, reverse=True
    ):
        overlaps = [
            index for index, detection in enumerate(reconciled)
            if detection.class_name in config.TARGET_CLASS_NAMES
            and _box_iou(detection.xyxy, candidate.xyxy) >= iou_threshold
        ]
        if overlaps:
            best_index = max(
                overlaps,
                key=lambda index: _box_iou(reconciled[index].xyxy, candidate.xyxy),
            )
            reconciled.pop(best_index)
        reconciled.append(
            Detection(99, "rickshaw", candidate.confidence, candidate.xyxy)
        )
    return reconciled


def _signed_side(
    point: tuple[float, float],
    start: tuple[int, int],
    end: tuple[int, int],
) -> int:
    value = (end[0] - start[0]) * (point[1] - start[1]) - (
        end[1] - start[1]
    ) * (point[0] - start[0])
    return 0 if math.isclose(value, 0.0, abs_tol=1e-6) else (1 if value > 0 else -1)


def _crosses_line_segment(
    previous: tuple[float, float],
    current: tuple[float, float],
    start: tuple[int, int],
    end: tuple[int, int],
) -> bool:
    motion = (current[0] - previous[0], current[1] - previous[1])
    line = (end[0] - start[0], end[1] - start[1])
    denominator = motion[0] * line[1] - motion[1] * line[0]
    if math.isclose(denominator, 0.0, abs_tol=1e-9):
        return False
    offset = (start[0] - previous[0], start[1] - previous[1])
    motion_fraction = (offset[0] * line[1] - offset[1] * line[0]) / denominator
    line_fraction = (offset[0] * motion[1] - offset[1] * motion[0]) / denominator
    return (
        -1e-9 <= motion_fraction <= 1.0 + 1e-9
        and -1e-9 <= line_fraction <= 1.0 + 1e-9
    )


def _point_segment_distance(
    point: tuple[float, float],
    start: tuple[int, int],
    end: tuple[int, int],
) -> float:
    segment_x, segment_y = end[0] - start[0], end[1] - start[1]
    denominator = segment_x * segment_x + segment_y * segment_y
    if denominator == 0:
        return math.dist(point, start)
    fraction = max(
        0.0,
        min(
            1.0,
            ((point[0] - start[0]) * segment_x
             + (point[1] - start[1]) * segment_y) / denominator,
        ),
    )
    nearest = (start[0] + fraction * segment_x, start[1] + fraction * segment_y)
    return math.dist(point, nearest)


def _line_direction(previous_side: int, current_side: int) -> str:
    return "inbound" if previous_side < current_side else "outbound"


# ---------------------------------------------------------------------------
# Frame drawing
# ---------------------------------------------------------------------------

def _draw_frame(
    frame: np.ndarray,
    detections: sv.Detections,
    line_start: tuple[int, int],
    line_end: tuple[int, int],
    inbound: int,
    outbound: int,
    inbound_label: str = "Inbound",
    outbound_label: str = "Outbound",
) -> None:
    cv2.line(frame, line_start, line_end, (0, 255, 255), 2)
    tracker_ids = detections.tracker_id
    for index, box in enumerate(detections.xyxy):
        x0, y0, x1, y1 = (int(round(float(v))) for v in box)
        track_id = int(tracker_ids[index]) if tracker_ids is not None else -1
        cv2.rectangle(frame, (x0, y0), (x1, y1), (60, 220, 60), 2)
        cv2.putText(
            frame, f"ID {track_id}",
            (x0, max(16, y0 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 220, 60), 1, cv2.LINE_AA,
        )
    cv2.putText(
        frame,
        f"{inbound_label}: {inbound}  {outbound_label}: {outbound}",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
    )


# ---------------------------------------------------------------------------
# Line overlay helper (for preview)
# ---------------------------------------------------------------------------

def draw_line_on_frame(
    frame: np.ndarray,
    line_start: tuple[int, int],
    line_end: tuple[int, int],
    inbound_label: str = "Inbound",
    outbound_label: str = "Outbound",
) -> np.ndarray:
    """Return a copy of ``frame`` with the counting line drawn on it."""
    out = frame.copy()
    cv2.line(out, line_start, line_end, (0, 255, 255), 2)
    # Label the two sides near the midpoint
    mid_x = (line_start[0] + line_end[0]) // 2
    mid_y = (line_start[1] + line_end[1]) // 2
    cv2.putText(
        out, f"← {outbound_label} | {inbound_label} →",
        (max(0, mid_x - 80), max(16, mid_y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA,
    )
    return out


# ---------------------------------------------------------------------------
# H.264 encoding via ffmpeg (best-effort)
# ---------------------------------------------------------------------------

def resolve_ffmpeg_executable() -> tuple[str | None, str]:
    """Find ffmpeg on PATH, then use the imageio-ffmpeg bundled executable."""
    executable = shutil.which("ffmpeg")
    if executable:
        return executable, "PATH"
    try:
        import imageio_ffmpeg

        executable = imageio_ffmpeg.get_ffmpeg_exe()
        if executable and Path(executable).is_file():
            return executable, "imageio-ffmpeg"
    except (ImportError, OSError, RuntimeError) as error:
        logger.debug("Could not resolve bundled ffmpeg: %s", error)
    return None, "unavailable"


def ffmpeg_diagnostics() -> dict[str, str | bool | None]:
    """Return local ffmpeg details for logs and support reports."""
    executable, route = resolve_ffmpeg_executable()
    diagnostics: dict[str, str | bool | None] = {
        "path": executable,
        "route": route,
        "version": None,
        "libx264": False,
    }
    if executable is None:
        return diagnostics
    try:
        version = subprocess.run(
            [executable, "-version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        diagnostics["version"] = (
            version.stdout.splitlines()[0] if version.stdout else None
        )
        encoders = subprocess.run(
            [executable, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        diagnostics["libx264"] = (
            encoders.returncode == 0 and "libx264" in encoders.stdout
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        logger.warning("Could not inspect ffmpeg at %s: %s", executable, error)
    return diagnostics


def _pad_frame_even(frame: np.ndarray) -> np.ndarray:
    """Pad only the right or bottom edge when a codec requires even dimensions."""
    height, width = frame.shape[:2]
    add_right, add_bottom = width % 2, height % 2
    if not add_right and not add_bottom:
        return frame
    return cv2.copyMakeBorder(
        frame,
        0,
        add_bottom,
        0,
        add_right,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )


def encode_h264(raw_path: Path, out_path: Path) -> bool:
    """Re-encode to browser-compatible H.264 MP4, preserving geometry by padding."""
    executable, route = resolve_ffmpeg_executable()
    if executable is None:
        logger.warning("H.264 output unavailable: no ffmpeg executable found.")
        return False
    out_path.unlink(missing_ok=True)
    command = [
        executable, "-y", "-i", str(raw_path),
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-an", str(out_path),
    ]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=300, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        logger.warning("H.264 transcode failed using %s: %s", route, error)
        out_path.unlink(missing_ok=True)
        return False
    if result.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
        logger.warning(
            "H.264 transcode failed using %s (exit %s): %s",
            route,
            result.returncode,
            (result.stderr or "").strip()[-4000:],
        )
        out_path.unlink(missing_ok=True)
        return False
    return True


# ---------------------------------------------------------------------------
# View check: sample three frames
# ---------------------------------------------------------------------------

def sample_frame_detections(
    video_path: Path,
    detector: Detector,
    confidence: float,
    input_size: int | None,
    nms_iou: float | None,
    *,
    n_samples: int = 3,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> list[int]:
    """Detect on ``n_samples`` evenly-spaced frames; return per-frame vehicle counts."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or config.VIDEO_DEFAULT_FPS
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        start_frame = int(start_s * fps)
        end_frame = int(end_s * fps) if end_s is not None and end_s > 0 else total
        end_frame = min(end_frame, total) if total > 0 else end_frame
        span = max(end_frame - start_frame, 1)
        sample_frames = [
            start_frame + int(i * span / max(n_samples - 1, 1))
            for i in range(n_samples)
        ]
        counts = []
        for frame_idx in sample_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
            ok, frame = cap.read()
            if not ok:
                counts.append(0)
                continue
            dets = detector.detect(frame, confidence, input_size=input_size, nms_iou=nms_iou)
            vehicle_dets = [d for d in dets if d.class_name in config.TARGET_CLASS_NAMES]
            counts.append(len(vehicle_dets))
        return counts
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Core counting loop (shared by both entry points)
# ---------------------------------------------------------------------------

def _run_counting_loop(
    input_path: Path,
    annotated_output_path: Path,
    crossings_csv_path: Path,
    detector: Detector,
    line_start: tuple[int, int],
    line_end: tuple[int, int],
    confidence: float,
    input_size: int | None,
    nms_iou: float | None,
    fps: float,
    *,
    tracker_factory: Callable[[float, float], _Tracker] | None = None,
    start_frame: int = 0,
    end_frame: int | None = None,
    frame_stride: int = 1,
    inbound_label: str = "Inbound",
    outbound_label: str = "Outbound",
    stop_flag: list[bool] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    frame_callback: Callable[[np.ndarray, dict[str, object]], None] | None = None,
    live_view: bool = False,
    trail_length: int = 12,
    trails_enabled: bool = True,
    max_dimension: int | None = None,
    rickshaw_detector: Detector | None = None,
    rickshaw_confidence: float | None = None,
    rickshaw_input_size: int | None = None,
    rickshaw_nms_iou: float | None = None,
    quality_preset: str = "Full",
    feed_limit: int = config.VIDEO_FEED_MAX_LIMIT,
    plate_reader: plates.PlateReader | None = None,
    plate_every_n_frames: int = config.PLATE_EVERY_N_FRAMES,
    plate_max_readings_per_track: int = config.PLATE_MAX_READINGS_PER_TRACK,
    selected_classes: Sequence[str] | None = None,
    show_plate_boxes: bool = False,
    include_plate_text_in_exports: bool = False,
    burn_plates_into_video: bool = False,
    mask_plates: bool = False,
    source_note: str = "",
) -> VideoCountResult:
    """Core frame loop.  Shared by upload and sample-clip entry points."""
    live_view = live_view or frame_callback is not None
    if trail_length < 0:
        raise ValueError("trail_length must be non-negative.")
    if feed_limit < 1:
        raise ValueError("feed_limit must be positive.")
    if plate_reader is not None and plate_every_n_frames < 1:
        raise ValueError("plate_every_n_frames must be positive.")
    if plate_reader is not None and plate_max_readings_per_track < 1:
        raise ValueError("plate_max_readings_per_track must be positive.")
    rickshaw_mode = rickshaw_detector is not None
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise VideoProcessingError(
            f"Could not open '{input_path.name}'. The file may have been removed or is locked."
        )

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames_prop = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if line_start == line_end:
        cap.release()
        raise VideoProcessingError("The virtual line start and end points must be different.")
    for x, y in (line_start, line_end):
        if not (0 <= x < width and 0 <= y < height):
            cap.release()
            raise VideoProcessingError(
                f"Line coordinates ({x},{y}) must be inside the {width}×{height} frame."
            )

    output_path = Path(annotated_output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    crossings_path = Path(crossings_csv_path)
    crossings_path.parent.mkdir(parents=True, exist_ok=True)

    # Write raw mp4v first; re-encode to H.264 afterwards if ffmpeg available
    raw_output = output_path.with_suffix(".raw.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    output_width = width + live_panel.traffic_panel_width(width) if live_view else width
    output_width += output_width % 2
    output_height = height + height % 2
    writer = cv2.VideoWriter(
        str(raw_output), fourcc, fps, (output_width, output_height)
    )
    if not writer.isOpened():
        cap.release()
        raise VideoProcessingError(
            f"Could not create output video at '{raw_output}'. "
            "Check that the output directory is writable."
        )

    tracker = (tracker_factory or _create_bytetrack)(fps, confidence)
    plate_tracker = (
        plates.PlateTracker(
            plate_reader,
            line_start,
            line_end,
            fps,
            every_n_frames=plate_every_n_frames,
            max_readings_per_track=plate_max_readings_per_track,
        )
        if plate_reader is not None else None
    )
    track_sides: dict[int, tuple[int, tuple[float, float], int]] = {}
    track_first_seen: dict[int, int] = {}
    track_classes: dict[int, str] = {}
    track_confidences: dict[int, float] = {}
    track_trails: dict[int, deque[tuple[int, int]]] = {}
    sharpest_by_track: dict[int, tuple[float, np.ndarray]] = {}
    crossing_event_indices: dict[int, list[int]] = {}
    feed_events_by_track: dict[int, list[dict]] = {}
    crossings: list[dict] = []
    feed_events: list[dict] = []
    timeline: list[dict] = []
    event_order = 0
    inbound = 0
    outbound = 0
    inbound_by_class: dict[str, int] = {}
    outbound_by_class: dict[str, int] = {}
    fragment_count = 0
    plates_read = 0
    plates_not_legible = 0
    frames_processed = 0
    partial = False

    # Class id → name mapping from registry detections
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))
    actual_end = end_frame if end_frame is not None else (total_frames_prop or 10**9)
    processing_started = time.perf_counter()

    try:
        while True:
            if stop_flag is not None and stop_flag[0]:
                partial = True
                break
            pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            if pos >= actual_end:
                break
            # frame stride: skip frames between reads
            if frame_stride > 1 and frames_processed > 0:
                for _ in range(frame_stride - 1):
                    cap.grab()

            success, frame = cap.read()
            if not success:
                break
            source_frame_number = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1

            inference_frame, scale = _resize_for_quality(frame, max_dimension)
            dets = detector.detect(
                inference_frame, confidence, input_size=input_size, nms_iou=nms_iou
            )
            if scale != 1.0:
                dets = [
                    Detection(
                        item.class_id,
                        item.class_name,
                        item.confidence,
                        tuple(value / scale for value in item.xyxy),
                    )
                    for item in dets
                ]
            if rickshaw_detector is not None:
                extra_detections = rickshaw_detector.detect(
                    inference_frame,
                    float(rickshaw_confidence),
                    input_size=rickshaw_input_size,
                    nms_iou=rickshaw_nms_iou,
                )
                if scale != 1.0:
                    extra_detections = [
                        Detection(
                            item.class_id,
                            "rickshaw",
                            item.confidence,
                            tuple(value / scale for value in item.xyxy),
                        )
                        for item in extra_detections
                    ]
                dets = reconcile_rickshaw_detections(dets, extra_detections)
            if selected_classes is not None:
                selected = set(selected_classes)
                dets = [
                    item for item in dets
                    if (
                        item.class_name in selected
                        or (
                            live_panel.traffic_category(
                                item.class_name, rickshaw_enabled=True
                            ) == "other"
                            and "other" in selected
                        )
                        or (
                            live_panel.traffic_category(
                                item.class_name, rickshaw_enabled=True
                            ) == "rickshaw"
                            and "rickshaw" in selected
                        )
                    )
                ]
            sv_dets = _to_supervision_detections(dets, include_other=live_view)
            tracked = tracker.update(sv_dets)

            det_class_map = {
                item.class_id: item.class_name
                for item in dets
                if item.class_name in config.TARGET_CLASS_NAMES
                or (
                    live_view
                    and live_panel.traffic_category(
                        item.class_name, rickshaw_enabled=rickshaw_mode
                    ) == "other"
                )
                or (rickshaw_mode and item.class_name == "rickshaw")
            }
            tids = tracked.tracker_id
            track_rows: list[dict[str, object]] = []
            active_ids: set[int] = set()
            crossing_ids: set[int] = set()
            confidences = tracked.confidence
            if tids is not None:
                for idx, track_val in enumerate(tids):
                    track_id = int(track_val)
                    if track_id < 0:
                        continue
                    class_id = (
                        int(tracked.class_id[idx])
                        if tracked.class_id is not None else -1
                    )
                    class_name = det_class_map.get(
                        class_id, "other" if live_view else "unknown"
                    )
                    if live_panel.traffic_category(
                        class_name, rickshaw_enabled=rickshaw_mode
                    ) is None:
                        continue
                    x0, y0, x1, y1 = tracked.xyxy[idx]
                    anchor = (float((x0 + x1) / 2), float(y1))
                    side = _signed_side(anchor, line_start, line_end)
                    if side == 0:
                        continue
                    active_ids.add(track_id)
                    track_classes[track_id] = class_name
                    confidence_value = (
                        float(confidences[idx]) if confidences is not None else 0.0
                    )
                    track_confidences[track_id] = confidence_value
                    if trails_enabled and trail_length:
                        points = track_trails.setdefault(
                            track_id, deque(maxlen=trail_length)
                        )
                        points.append((int(round(anchor[0])), int(round(anchor[1]))))
                    if live_view and _point_segment_distance(
                        anchor, line_start, line_end
                    ) <= max(48.0, min(width, height) * 0.12):
                        best = live_panel.sharpest_crop(
                            frame, tracked.xyxy[idx], sharpest_by_track.get(track_id)
                        )
                        if best is not None:
                            score, crop = best
                            if max(crop.shape[:2]) > 256:
                                ratio = 256 / max(crop.shape[:2])
                                crop = cv2.resize(
                                    crop,
                                    (
                                        max(1, round(crop.shape[1] * ratio)),
                                        max(1, round(crop.shape[0] * ratio)),
                                    ),
                                    interpolation=cv2.INTER_AREA,
                                )
                            sharpest_by_track[track_id] = (score, crop)
                    prev = track_sides.get(track_id)
                    crossed_now = (
                        prev is not None
                        and prev[0] != side
                        and _crosses_line_segment(
                            prev[1], anchor, line_start, line_end
                        )
                    )
                    plate_result = (
                        plate_tracker.update(
                            frame,
                            track_id,
                            tracked.xyxy[idx],
                            source_frame_number,
                            crossed=crossed_now,
                        )
                        if plate_tracker is not None else None
                    )
                    plate_readings = (
                        plate_result.readings if plate_result is not None else ()
                    )
                    current_reading = (
                        plate_result.chosen_reading
                        if plate_result is not None
                        and plate_result.chosen_reading is not None
                        else (plate_readings[-1] if plate_readings else None)
                    )
                    if plate_result is not None:
                        for crossing_index in crossing_event_indices.get(track_id, ()):
                            _apply_plate_result(
                                crossings[crossing_index],
                                plate_result,
                                burn_full=burn_plates_into_video,
                            )
                        for feed_event in feed_events_by_track.get(track_id, ()):
                            _apply_plate_result(
                                feed_event,
                                plate_result,
                                burn_full=burn_plates_into_video,
                            )
                        plates_read = sum(
                            event.get("plate_status") == "read"
                            for event in crossings
                        )
                        plates_not_legible = sum(
                            event.get("plate_status") == "not_legible"
                            for event in crossings
                        )
                    if track_id not in track_first_seen:
                        track_first_seen[track_id] = frames_processed
                    elif prev is not None:
                        # Detect re-appearance after a gap → fragment
                        if abs(frames_processed - prev[2]) > fps * 2:
                            fragment_count += 1
                    if crossed_now and prev is not None:
                        direction = _line_direction(prev[0], side)
                        frame_number = (
                            int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                            if live_view else frames_processed + start_frame
                        )
                        time_s = round(frame_number / fps, 3)
                        crossing = {
                            "track_id": track_id,
                            "frame": frame_number,
                            "time_s": time_s,
                            "direction": direction,
                            "class": class_name,
                        }
                        if plate_tracker is not None:
                            current_plate = plate_result or plate_tracker.result(track_id)
                            _apply_plate_result(
                                crossing,
                                current_plate,
                                burn_full=burn_plates_into_video,
                            )
                        crossing_index = len(crossings)
                        crossings.append(crossing)
                        if plate_tracker is not None:
                            crossing_event_indices.setdefault(track_id, []).append(
                                crossing_index
                            )
                        crossing_ids.add(track_id)
                        if direction == "inbound":
                            inbound += 1
                            inbound_by_class[class_name] = inbound_by_class.get(class_name, 0) + 1
                        else:
                            outbound += 1
                            outbound_by_class[class_name] = outbound_by_class.get(class_name, 0) + 1
                        if live_view:
                            selected_crop = sharpest_by_track.pop(track_id, None)
                            thumbnail = (
                                selected_crop[1].copy()
                                if selected_crop is not None else None
                            )
                            feed_event = {
                                **crossing,
                                "confidence": confidence_value,
                                "thumbnail": thumbnail,
                                "event_order": event_order,
                            }
                            if plate_tracker is not None:
                                current_plate = plate_result or plate_tracker.result(track_id)
                                _apply_plate_result(
                                    feed_event,
                                    current_plate,
                                    burn_full=burn_plates_into_video,
                                )
                                feed_events_by_track.setdefault(track_id, []).append(
                                    feed_event
                                )
                            feed_events.append(feed_event)
                            event_order += 1
                            if len(feed_events) > feed_limit:
                                del feed_events[:len(feed_events) - feed_limit]
                                retained_events = {id(item) for item in feed_events}
                                for tracked_events in feed_events_by_track.values():
                                    tracked_events[:] = [
                                        item for item in tracked_events
                                        if id(item) in retained_events
                                    ]
                    track_sides[track_id] = (side, anchor, frames_processed)  # type: ignore[assignment]
                    track_rows.append({
                        "track_id": track_id,
                        "class": class_name,
                        "confidence": confidence_value,
                        "xyxy": tuple(float(value) for value in tracked.xyxy[idx]),
                        "plate_xyxy": (
                            current_reading.plate_box_in_frame
                            if current_reading is not None else None
                        ),
                    })

            frame_number = (
                int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                if live_view else frames_processed + start_frame
            )
            time_s = frame_number / fps
            elapsed_process = time.perf_counter() - processing_started
            measured_fps = (frames_processed + 1) / max(elapsed_process, 1e-9)
            tally = live_panel.build_tally(
                crossings, rickshaw_enabled=rickshaw_mode
            )
            if live_view:
                annotated = live_panel.draw_tracking_overlay(
                    frame,
                    track_rows,
                    track_trails if trails_enabled else {},
                    line_start,
                    line_end,
                    inbound_label,
                    outbound_label,
                    frame_number=frame_number,
                    time_s=time_s,
                    measured_fps=measured_fps,
                    crossing_ids=crossing_ids,
                    show_plate_boxes=show_plate_boxes,
                    mask_plates=mask_plates,
                )
                panel_state = {
                    "frame": frame_number,
                    "time_s": time_s,
                    "tally": tally,
                    "vehicles_in_view": len(active_ids),
                    "elapsed_s": time_s - start_frame / fps,
                    "measured_fps": measured_fps,
                    "plates_read": plates_read,
                    "plates_not_legible": plates_not_legible,
                    "vehicles_crossed": len(crossings),
                }
                timeline.append(panel_state)
                composite = live_panel.compose_traffic_frame(
                    annotated,
                    tally,
                    vehicles_in_view=len(active_ids),
                    elapsed_s=float(panel_state["elapsed_s"]),
                    feed=feed_events,
                    plate_reading_enabled=plate_reader is not None,
                    plates_read=plates_read,
                    vehicles_crossed=len(crossings),
                    mask_plates=mask_plates,
                    burn_plates=burn_plates_into_video,
                )
                writer.write(_pad_frame_even(composite))
                if frame_callback is not None:
                    frame_callback(annotated.copy(), {
                        **panel_state,
                        "tracks": track_rows,
                        "feed": list(feed_events),
                        "source_frame": frame.copy(),
                    })
            else:
                _draw_frame(
                    frame, tracked, line_start, line_end, inbound, outbound,
                    inbound_label, outbound_label,
                )
                writer.write(_pad_frame_even(frame))
            frames_processed += 1

            if progress_callback is not None:
                total_est = (actual_end - start_frame) // max(frame_stride, 1)
                progress_callback(frames_processed, total_est)

        if plate_tracker is not None:
            for track_id in track_first_seen:
                final_plate = plate_tracker.finalize_track(track_id)
                for crossing_index in crossing_event_indices.get(track_id, ()):
                    _apply_plate_result(
                        crossings[crossing_index],
                        final_plate,
                        burn_full=burn_plates_into_video,
                    )
                for feed_event in feed_events_by_track.get(track_id, ()):
                    _apply_plate_result(
                        feed_event,
                        final_plate,
                        burn_full=burn_plates_into_video,
                    )
            plates_read = sum(
                event.get("plate_status") == "read" for event in crossings
            )
            plates_not_legible = sum(
                event.get("plate_status") == "not_legible" for event in crossings
            )
            if timeline:
                timeline[-1]["plates_read"] = plates_read
                timeline[-1]["plates_not_legible"] = plates_not_legible
                timeline[-1]["vehicles_crossed"] = len(crossings)

        if frames_processed == 0:
            raise VideoProcessingError(
                f"'{input_path.name}' contains no readable frames in the selected range."
            )
    finally:
        cap.release()
        writer.release()
        if plate_tracker is not None:
            plate_tracker.clear()

    # Try H.264 re-encode; fall back to raw mp4v
    h264_ok = encode_h264(raw_output, output_path)
    if h264_ok:
        raw_output.unlink(missing_ok=True)
        encoding_used = "h264"
    else:
        raw_output.rename(output_path)
        encoding_used = "mp4v"

    # Write crossing CSV with extended columns
    fields, export_rows = plates.export_crossing_rows(
        crossings,
        include_plate_text=include_plate_text_in_exports,
    )
    csv_buffer = io.StringIO(newline="")
    w = csv.DictWriter(csv_buffer, fieldnames=fields)
    w.writeheader()
    w.writerows(export_rows)
    crossings_path.write_bytes(
        crossing_csv_with_source_note(
            csv_buffer.getvalue().encode("utf-8"), source_note
        )
    )

    result = VideoCountResult(
        inbound=inbound,
        outbound=outbound,
        crossings=tuple(crossings),
        frames_processed=frames_processed,
        width=width,
        height=height,
        fps=fps,
        confidence=confidence,
        model=detector.name,
        inbound_by_class=inbound_by_class,
        outbound_by_class=outbound_by_class,
        track_count=len(track_first_seen),
        fragment_count=fragment_count,
        partial=partial,
        feed_events=tuple(feed_events),
        timeline=tuple(timeline),
        quality_preset=quality_preset,
        source_note=source_note,
        plates_read=plates_read,
        plates_not_legible=plates_not_legible,
    )
    # Attach encoding metadata as a non-frozen attribute via object.__setattr__
    object.__setattr__(result, "_encoding_used", encoding_used)
    return result


# ---------------------------------------------------------------------------
# Public entry point 1: uploaded file (no provenance required)
# ---------------------------------------------------------------------------

def process_video_upload(
    input_path: Path,
    annotated_output_path: Path,
    crossings_csv_path: Path,
    detector: Detector,
    line_start: tuple[int, int],
    line_end: tuple[int, int],
    *,
    settings_path: Path = config.FINAL_SETTINGS_JSON,
    tracker_factory: Callable[[float, float], _Tracker] | None = None,
    start_s: float = 0.0,
    end_s: float | None = None,
    frame_stride: int = 1,
    inbound_label: str = "Inbound",
    outbound_label: str = "Outbound",
    stop_flag: list[bool] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    frame_callback: Callable[[np.ndarray, dict[str, object]], None] | None = None,
    source_note: str = "",
    live_view: bool = False,
    trail_length: int = 12,
    trails_enabled: bool = True,
    max_dimension: int | None = None,
    rickshaw_detector: Detector | None = None,
    quality_preset: str = "Full",
    feed_limit: int = config.VIDEO_FEED_MAX_LIMIT,
    plate_reader: plates.PlateReader | None = None,
    plate_every_n_frames: int = config.PLATE_EVERY_N_FRAMES,
    plate_max_readings_per_track: int = config.PLATE_MAX_READINGS_PER_TRACK,
    selected_classes: Sequence[str] | None = None,
    show_plate_boxes: bool = False,
    include_plate_text_in_exports: bool = False,
    burn_plates_into_video: bool = False,
    mask_plates: bool = False,
) -> VideoCountResult:
    """Process an uploaded video file.  No provenance row is required."""
    settings_record = settings.settings_record(settings_path)
    model_key = load_pipeline_model_key()
    model_settings = settings_record["models"].get(model_key)
    if not model_settings:
        raise VideoProcessingError(
            f"Frozen settings do not include model '{model_key}'."
        )
    confidence = float(model_settings["confidence"])
    input_size = model_settings.get("input_size")
    nms_iou = model_settings.get("nms_iou") if model_settings.get("uses_nms") else None
    rickshaw_confidence: float | None = None
    rickshaw_input_size: int | None = None
    rickshaw_nms_iou: float | None = None
    if rickshaw_detector is not None:
        if not rickshaw_model_is_enabled():
            raise VideoProcessingError(
                "Rickshaw-aware mode is disabled in configs/pipeline_models.json."
            )
        try:
            fine_settings = json.loads(
                config.FINETUNED_SETTINGS_JSON.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as error:
            raise VideoProcessingError(
                f"Could not load frozen rickshaw detector settings: {error}"
            ) from error
        if fine_settings.get("model_key") != config.FINETUNED_MODEL_KEY:
            raise VideoProcessingError(
                "Frozen rickshaw settings reference an unexpected model."
            )
        rickshaw_confidence = float(fine_settings["confidence"])
        rickshaw_input_size = int(fine_settings["input_size"])
        rickshaw_nms_iou = (
            float(fine_settings["nms_iou"])
            if fine_settings.get("uses_nms") else None
        )

    meta = validate_video_file(input_path)
    fps = meta["fps"]
    start_frame = int(start_s * fps)
    end_frame = int(end_s * fps) if end_s is not None else None

    result = _run_counting_loop(
        input_path, annotated_output_path, crossings_csv_path,
        detector, line_start, line_end,
        confidence, input_size, nms_iou, fps,
        tracker_factory=tracker_factory,
        start_frame=start_frame,
        end_frame=end_frame,
        frame_stride=frame_stride,
        inbound_label=inbound_label,
        outbound_label=outbound_label,
        stop_flag=stop_flag,
        progress_callback=progress_callback,
        frame_callback=frame_callback,
        live_view=live_view,
        trail_length=trail_length,
        trails_enabled=trails_enabled,
        max_dimension=max_dimension,
        rickshaw_detector=rickshaw_detector,
        quality_preset=quality_preset,
        feed_limit=feed_limit,
        plate_reader=plate_reader,
        plate_every_n_frames=plate_every_n_frames,
        plate_max_readings_per_track=plate_max_readings_per_track,
        selected_classes=selected_classes,
        show_plate_boxes=show_plate_boxes,
        include_plate_text_in_exports=include_plate_text_in_exports,
        burn_plates_into_video=burn_plates_into_video,
        mask_plates=mask_plates,
        source_note=source_note,
        rickshaw_confidence=rickshaw_confidence,
        rickshaw_input_size=rickshaw_input_size,
        rickshaw_nms_iou=rickshaw_nms_iou,
    )
    return result


# ---------------------------------------------------------------------------
# Public entry point 2: sample clip (provenance required)
# ---------------------------------------------------------------------------

def process_video(
    input_path: Path,
    annotated_output_path: Path,
    crossings_csv_path: Path,
    detector: Detector,
    line_start: tuple[int, int],
    line_end: tuple[int, int],
    *,
    settings_path: Path = config.FINAL_SETTINGS_JSON,
    provenance_path: Path = config.VIDEO_PROVENANCE_CSV,
    tracker_factory: Callable[[float, float], _Tracker] | None = None,
) -> VideoCountResult:
    """Process a sample clip; a provenance row is required.

    This function keeps the original signature used by tests and scripts.
    """
    provenance = verify_video_provenance(Path(input_path).name, provenance_path)

    settings_record = settings.settings_record(settings_path)
    model_key = load_pipeline_model_key()
    model_settings = settings_record["models"].get(model_key)
    if not model_settings:
        raise VideoProcessingError(
            f"Frozen settings do not include enabled video model {model_key}."
        )
    confidence = float(model_settings["confidence"])
    input_size = model_settings.get("input_size")
    nms_iou = model_settings.get("nms_iou") if model_settings.get("uses_nms") else None

    cap_check = cv2.VideoCapture(str(input_path))
    if not cap_check.isOpened():
        cap_check.release()
        raise VideoProcessingError(f"Could not open video file {Path(input_path).name}.")
    fps_raw = cap_check.get(cv2.CAP_PROP_FPS)
    cap_check.release()

    if not math.isfinite(fps_raw) or fps_raw <= 0:
        raise VideoProcessingError("Video has invalid frame rate or dimensions.")

    return _run_counting_loop(
        input_path, annotated_output_path, crossings_csv_path,
        detector, line_start, line_end,
        confidence, input_size, nms_iou, fps_raw,
        tracker_factory=tracker_factory,
        source_note=provenance["licence_text"],
    )
