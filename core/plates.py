"""Local, opt-in plate reading helpers."""
from __future__ import annotations

import importlib.util
import json
import math
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import Mapping, Protocol, Sequence

import cv2
import numpy as np

from . import config

NOT_DETECTED = "not_detected"
TOO_SMALL = "too_small"
LOW_CONFIDENCE = "low_confidence"


class PlateReadingError(RuntimeError):
    """A readable error for local plate-reader setup or inference failures."""


class PlateFormatError(ValueError):
    """Invalid expected plate-format configuration."""


@dataclass(frozen=True)
class PlateDetection:
    box: tuple[float, float, float, float]
    confidence: float


@dataclass(frozen=True)
class PlateOCR:
    text: str
    confidence: float | Sequence[float]


@dataclass(frozen=True)
class PlateReading:
    track_id: int
    frame: int
    plate_box_in_vehicle_crop: tuple[int, int, int, int]
    plate_box_in_frame: tuple[int, int, int, int]
    detection_confidence: float
    ocr_confidence: float
    text: str
    plate_width_px: int
    plate_crop: np.ndarray = field(compare=False, repr=False)
    sharpness: float = 0.0

    @property
    def combined_confidence(self) -> float:
        return self.detection_confidence * self.ocr_confidence


@dataclass(frozen=True)
class PlateResult:
    track_id: int
    status: str
    cause: str | None
    text: str | None
    combined_confidence: float
    chosen_crop: np.ndarray | None = field(default=None, compare=False, repr=False)
    chosen_reading: PlateReading | None = field(
        default=None, compare=False, repr=False
    )
    masked_text: str | None = None
    matches_expected_format: str | None = None
    readings: tuple[PlateReading, ...] = ()


@dataclass(frozen=True)
class ZoomedPlatePicture:
    image: np.ndarray | None = field(compare=False, repr=False)
    original_width_px: int
    low_resolution: bool
    placeholder: str | None = None


@dataclass(frozen=True)
class PlateObservation:
    text: str | None
    detector_confidence: float
    ocr_confidence: float
    plate_width_px: int
    crop: np.ndarray | None
    cause: str | None

    @property
    def combined_confidence(self) -> float:
        return self.detector_confidence * self.ocr_confidence


@dataclass(frozen=True)
class PlateDecision:
    text: str | None
    cause: str | None
    detector_confidence: float
    ocr_confidence: float
    combined_confidence: float
    plate_width_px: int
    crop: np.ndarray | None


class PlateReader(Protocol):
    """Find plate boxes in a vehicle crop and OCR an individual plate crop."""

    def find_plates(self, vehicle_crop: np.ndarray) -> Sequence[PlateDetection]:
        ...

    def read_text(self, plate_crop: np.ndarray) -> PlateOCR | None:
        ...


@dataclass
class _TrackPlateState:
    readings: list[PlateReading] = field(default_factory=list)
    attempts: int = 0
    not_detected: int = 0
    too_small: int = 0
    low_confidence: int = 0
    last_sample_frame: int | None = None
    crossed_frame: int | None = None
    confident_result: PlateResult | None = None


def tesseract_available() -> bool:
    """Return whether both the pytesseract wrapper and executable are installed."""
    return (
        importlib.util.find_spec("pytesseract") is not None
        and shutil.which("tesseract") is not None
    )


def tesseract_status() -> str:
    if tesseract_available():
        return "Tesseract fallback is installed."
    return "Tesseract fallback is not installed; the local ONNX reader remains primary."


class _TesseractOCR:
    def __init__(self) -> None:
        import pytesseract
        from pytesseract import Output

        self._pytesseract = pytesseract
        self._output = Output

    def predict(self, plate_crop: np.ndarray) -> PlateOCR | None:
        data = self._pytesseract.image_to_data(
            plate_crop,
            config="--oem 3 --psm 7",
            output_type=self._output.DICT,
        )
        tokens = [
            (text, float(confidence) / 100.0)
            for text, confidence in zip(data["text"], data["conf"])
            if text.strip() and float(confidence) >= 0
        ]
        if not tokens:
            return PlateOCR("", 0.0)
        return PlateOCR(
            "".join(text for text, _ in tokens),
            tuple(confidence for _, confidence in tokens),
        )


class FastALPRPlateReader:
    """FastALPR's default local ONNX detector and OCR, with optional Tesseract fallback."""

    def __init__(self) -> None:
        try:
            from fast_alpr.default_detector import DefaultDetector
            from fast_alpr.default_ocr import DefaultOCR

            self.detector = DefaultDetector(
                model_name=config.PLATE_DETECTOR_MODEL,
                conf_thresh=config.PLATE_DETECTOR_CONFIDENCE,
            )
        except Exception as error:
            raise PlateReadingError(
                f"Could not initialize the local FastALPR plate detector: {error}"
            ) from error

        self._tesseract = _TesseractOCR() if tesseract_available() else None
        self.using_tesseract = False
        try:
            self.ocr = DefaultOCR(hub_ocr_model=config.PLATE_OCR_MODEL)
        except Exception as error:
            if self._tesseract is None:
                raise PlateReadingError(
                    "Could not initialize the FastALPR ONNX OCR, and "
                    "Tesseract is not installed as a fallback."
                ) from error
            self.ocr = self._tesseract
            self.using_tesseract = True

    def find_plates(self, vehicle_crop: np.ndarray) -> Sequence[PlateDetection]:
        try:
            detections = self.detector.predict(vehicle_crop)
        except Exception as error:
            raise PlateReadingError(f"Local plate detection failed: {error}") from error
        return tuple(
            PlateDetection(
                (
                    float(item.bounding_box.x1),
                    float(item.bounding_box.y1),
                    float(item.bounding_box.x2),
                    float(item.bounding_box.y2),
                ),
                float(item.confidence),
            )
            for item in detections
        )

    def read_text(self, plate_crop: np.ndarray) -> PlateOCR | None:
        try:
            prediction = self.ocr.predict(plate_crop)
        except Exception as error:
            if self._tesseract is None or self.using_tesseract:
                raise PlateReadingError(f"Local plate OCR failed: {error}") from error
            try:
                prediction = self._tesseract.predict(plate_crop)
            except Exception as fallback_error:
                raise PlateReadingError(
                    f"FastALPR OCR failed ({error}); Tesseract fallback failed "
                    f"({fallback_error})."
                ) from fallback_error
            self.using_tesseract = True

        if prediction is None:
            return None
        return PlateOCR(str(prediction.text), prediction.confidence)


def create_default_plate_reader() -> PlateReader:
    """Construct the default model stack lazily when the user enables plate reading."""
    return FastALPRPlateReader()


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


def _sharpness(crop: np.ndarray) -> float:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _sample_vehicle_crop(
    reader: PlateReader,
    vehicle_crop: np.ndarray,
    *,
    track_id: int,
    frame_number: int,
    frame_origin: tuple[int, int],
) -> tuple[PlateReading | None, str | None]:
    height, width = vehicle_crop.shape[:2]
    detections = reader.find_plates(vehicle_crop)
    if not detections:
        return None, NOT_DETECTED

    candidates: list[PlateReading] = []
    seen_too_small = False
    saw_usable_width = False
    for detection in detections:
        x0, y0, x1, y1 = (
            int(round(value)) for value in detection.box
        )
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(width, x1), min(height, y1)
        plate_width = max(0, x1 - x0)
        if plate_width < config.PLATE_MIN_WIDTH_PX or y1 <= y0:
            seen_too_small = True
            continue
        saw_usable_width = True
        plate_crop = vehicle_crop[y0:y1, x0:x1].copy()
        prediction = reader.read_text(plate_crop)
        text = prediction.text.strip() if prediction is not None else ""
        ocr_confidence = (
            _confidence_value(prediction.confidence)
            if prediction is not None else 0.0
        )
        detection_confidence = max(
            0.0, min(float(detection.confidence), 1.0)
        )
        candidates.append(PlateReading(
            track_id=track_id,
            frame=frame_number,
            plate_box_in_vehicle_crop=(x0, y0, x1, y1),
            plate_box_in_frame=(
                frame_origin[0] + x0,
                frame_origin[1] + y0,
                frame_origin[0] + x1,
                frame_origin[1] + y1,
            ),
            detection_confidence=detection_confidence,
            ocr_confidence=ocr_confidence,
            text=text,
            plate_width_px=plate_width,
            plate_crop=plate_crop,
            sharpness=_sharpness(plate_crop),
        ))

    if not candidates:
        return None, TOO_SMALL if seen_too_small else NOT_DETECTED
    best = max(
        candidates,
        key=lambda item: (
            item.combined_confidence,
            item.detection_confidence,
            item.plate_width_px,
        ),
    )
    if (
        best.text
        and best.combined_confidence >= config.PLATE_MIN_COMBINED_CONFIDENCE
    ):
        return best, None
    return best, LOW_CONFIDENCE if saw_usable_width else TOO_SMALL


class PlateTracker:
    """Track local plate readings for each vehicle without cross-track reuse."""

    def __init__(
        self,
        reader: PlateReader,
        line_start: tuple[int, int],
        line_end: tuple[int, int],
        fps: float,
        *,
        approach_band_px: float = config.PLATE_APPROACH_BAND_PX,
        post_crossing_window_s: float = config.PLATE_POST_CROSSING_WINDOW_S,
        every_n_frames: int = config.PLATE_EVERY_N_FRAMES,
        max_readings_per_track: int = config.PLATE_MAX_READINGS_PER_TRACK,
        minimum_vehicle_width: int = config.PLATE_MIN_VEHICLE_WIDTH_PX,
        minimum_vehicle_height: int = config.PLATE_MIN_VEHICLE_HEIGHT_PX,
        formats: Sequence[tuple[str, re.Pattern[str]]] | None = None,
    ) -> None:
        if line_start == line_end:
            raise ValueError("The plate approach line must have distinct endpoints.")
        if fps <= 0 or approach_band_px < 0 or post_crossing_window_s < 0:
            raise ValueError("Plate tracker timing and band values must be non-negative.")
        if every_n_frames < 1 or max_readings_per_track < 1:
            raise ValueError("Plate sampling and reading limits must be positive.")
        if minimum_vehicle_width < 1 or minimum_vehicle_height < 1:
            raise ValueError("Minimum vehicle dimensions must be positive.")
        self.reader = reader
        self.line_start = line_start
        self.line_end = line_end
        self.fps = float(fps)
        self.approach_band_px = float(approach_band_px)
        self.post_crossing_window_s = float(post_crossing_window_s)
        self.every_n_frames = every_n_frames
        self.max_readings_per_track = max_readings_per_track
        self.minimum_vehicle_width = minimum_vehicle_width
        self.minimum_vehicle_height = minimum_vehicle_height
        self.formats = tuple(formats) if formats is not None else load_plate_formats()
        self._tracks: dict[int, _TrackPlateState] = {}
        self._finalized: dict[int, PlateResult] = {}

    def _result(
        self,
        track_id: int,
        state: _TrackPlateState,
        *,
        finalized: bool,
    ) -> PlateResult:
        if state.confident_result is not None:
            return state.confident_result

        qualified = [
            reading for reading in state.readings
            if reading.text
            and reading.plate_width_px >= config.PLATE_MIN_WIDTH_PX
            and reading.combined_confidence >= config.PLATE_MIN_COMBINED_CONFIDENCE
        ]
        if qualified:
            vote_weights: dict[str, float] = defaultdict(float)
            latest_vote: dict[str, int] = {}
            for index, reading in enumerate(state.readings):
                if reading in qualified:
                    vote_weights[reading.text] += reading.combined_confidence
                    latest_vote[reading.text] = index
            chosen_text = max(
                vote_weights,
                key=lambda text: (vote_weights[text], latest_vote[text]),
            )
            chosen_reading = max(
                (
                    reading for reading in qualified
                    if reading.text == chosen_text
                ),
                key=lambda reading: reading.plate_width_px * reading.sharpness,
            )
            result = PlateResult(
                track_id=track_id,
                status="read",
                cause=None,
                text=chosen_text,
                combined_confidence=chosen_reading.combined_confidence,
                chosen_crop=chosen_reading.plate_crop,
                chosen_reading=chosen_reading,
                masked_text=mask_plate(chosen_text),
                matches_expected_format=matching_plate_format(
                    chosen_text, self.formats
                ),
                readings=tuple(state.readings),
            )
            state.confident_result = result
            return result

        status = "not_legible" if finalized else "reading"
        cause = None
        if finalized:
            if state.low_confidence:
                cause = LOW_CONFIDENCE
            elif state.too_small:
                cause = TOO_SMALL
            else:
                cause = NOT_DETECTED
        return PlateResult(
            track_id=track_id,
            status=status,
            cause=cause,
            text=None,
            combined_confidence=0.0,
            chosen_crop=None,
            masked_text=None,
            readings=tuple(state.readings),
        )

    def update(
        self,
        frame: np.ndarray,
        track_id: int,
        vehicle_box: Sequence[float],
        frame_number: int,
        *,
        crossed: bool = False,
    ) -> PlateResult:
        track_id = int(track_id)
        if track_id in self._finalized:
            del self._finalized[track_id]
        state = self._tracks.setdefault(track_id, _TrackPlateState())
        if state.confident_result is not None:
            return state.confident_result
        if crossed and state.crossed_frame is None:
            state.crossed_frame = frame_number

        box_x0, box_y0, box_x1, box_y1 = (
            int(round(float(value))) for value in vehicle_box
        )
        frame_height, frame_width = frame.shape[:2]
        x0, y0 = max(0, box_x0), max(0, box_y0)
        x1, y1 = min(frame_width, box_x1), min(frame_height, box_y1)
        vehicle_width, vehicle_height = x1 - x0, y1 - y0
        if x1 <= x0 or y1 <= y0:
            return self._result(track_id, state, finalized=False)

        anchor = ((x0 + x1) / 2, float(y1))
        within_approach = (
            state.crossed_frame is None
            and _point_segment_distance(anchor, self.line_start, self.line_end)
            <= self.approach_band_px
        )
        within_post_crossing = (
            state.crossed_frame is not None
            and 0 <= frame_number - state.crossed_frame
            <= self.fps * self.post_crossing_window_s
        )
        scheduled = (
            state.last_sample_frame is None
            or frame_number - state.last_sample_frame >= self.every_n_frames
        )
        if not (within_approach or within_post_crossing) or not scheduled:
            return self._result(track_id, state, finalized=False)

        state.last_sample_frame = frame_number
        state.attempts += 1
        if (
            vehicle_width < self.minimum_vehicle_width
            or vehicle_height < self.minimum_vehicle_height
        ):
            state.too_small += 1
            return self._result(track_id, state, finalized=False)

        reading, cause = _sample_vehicle_crop(
            self.reader,
            frame[y0:y1, x0:x1],
            track_id=track_id,
            frame_number=frame_number,
            frame_origin=(x0, y0),
        )
        if reading is not None:
            state.readings.append(reading)
            if len(state.readings) > self.max_readings_per_track:
                del state.readings[:-self.max_readings_per_track]
        if cause == NOT_DETECTED:
            state.not_detected += 1
        elif cause == TOO_SMALL:
            state.too_small += 1
        elif cause == LOW_CONFIDENCE:
            state.low_confidence += 1
        result = self._result(track_id, state, finalized=False)
        return result

    def mark_crossed(self, track_id: int, frame_number: int) -> None:
        state = self._tracks.get(int(track_id))
        if state is not None and state.crossed_frame is None:
            state.crossed_frame = int(frame_number)

    def finalize_track(self, track_id: int) -> PlateResult:
        track_id = int(track_id)
        state = self._tracks.pop(track_id, None)
        if state is None:
            return self._finalized.get(
                track_id,
                PlateResult(track_id, "not_legible", NOT_DETECTED, None, 0.0),
            )
        result = self._result(track_id, state, finalized=True)
        self._finalized[track_id] = result
        return result

    def result(self, track_id: int) -> PlateResult:
        track_id = int(track_id)
        if track_id in self._tracks:
            return self._result(
                track_id, self._tracks[track_id], finalized=False
            )
        return self._finalized.get(
            track_id,
            PlateResult(track_id, "reading", None, None, 0.0),
        )

    def clear(self) -> None:
        self._tracks.clear()
        self._finalized.clear()


def make_zoomed_plate_picture(
    frame: np.ndarray,
    plate_box: Sequence[float],
    *,
    target_width: int = config.PLATE_ZOOM_WIDTH_PX,
    margin_fraction: float = 0.06,
) -> ZoomedPlatePicture:
    if target_width < 1 or margin_fraction < 0:
        raise ValueError("Zoom width must be positive and margin non-negative.")
    height, width = frame.shape[:2]
    raw_x0, raw_y0, raw_x1, raw_y1 = (
        float(value) for value in plate_box
    )
    original_width = max(0, int(round(raw_x1 - raw_x0)))
    margin_x = (raw_x1 - raw_x0) * margin_fraction
    margin_y = (raw_y1 - raw_y0) * margin_fraction
    x0 = max(0, int(math.floor(raw_x0 - margin_x)))
    y0 = max(0, int(math.floor(raw_y0 - margin_y)))
    x1 = min(width, int(math.ceil(raw_x1 + margin_x)))
    y1 = min(height, int(math.ceil(raw_y1 + margin_y)))
    if x1 - x0 < 1 or y1 - y0 < 1:
        return ZoomedPlatePicture(
            None,
            original_width,
            original_width < config.PLATE_MIN_WIDTH_PX,
            "Plate crop unavailable.",
        )
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return ZoomedPlatePicture(
            None,
            original_width,
            original_width < config.PLATE_MIN_WIDTH_PX,
            "Plate crop unavailable.",
        )
    output_height = max(1, int(round(crop.shape[0] * target_width / crop.shape[1])))
    enlarged = cv2.resize(
        crop,
        (target_width, output_height),
        interpolation=cv2.INTER_CUBIC,
    )
    return ZoomedPlatePicture(
        enlarged,
        original_width,
        original_width < config.PLATE_MIN_WIDTH_PX,
    )


def _confidence_value(value: float | Sequence[float] | None) -> float:
    if value is None:
        return 0.0
    if isinstance(value, Real):
        return max(0.0, min(float(value), 1.0))
    values = [max(0.0, min(float(item), 1.0)) for item in value]
    return sum(values) / len(values) if values else 0.0


def observe_vehicle_crop(
    reader: PlateReader,
    vehicle_crop: np.ndarray,
    *,
    minimum_width: int = config.PLATE_MIN_WIDTH_PX,
    minimum_combined_confidence: float = config.PLATE_MIN_COMBINED_CONFIDENCE,
) -> PlateObservation:
    detections = reader.find_plates(vehicle_crop)
    if not detections:
        return PlateObservation(None, 0.0, 0.0, 0, None, NOT_DETECTED)

    height, width = vehicle_crop.shape[:2]
    viable: list[PlateObservation] = []
    seen_too_small = False
    seen_large_enough = False
    for detection in detections:
        x0, y0, x1, y1 = (
            int(round(value)) for value in detection.box
        )
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(width, x1), min(height, y1)
        plate_width = max(0, x1 - x0)
        if plate_width < minimum_width or y1 <= y0:
            seen_too_small = True
            continue
        seen_large_enough = True
        plate_crop = vehicle_crop[y0:y1, x0:x1].copy()
        prediction = reader.read_text(plate_crop)
        text = prediction.text if prediction is not None else ""
        ocr_confidence = (
            _confidence_value(prediction.confidence)
            if prediction is not None else 0.0
        )
        observation = PlateObservation(
            text or None,
            max(0.0, min(float(detection.confidence), 1.0)),
            ocr_confidence,
            plate_width,
            plate_crop,
            None,
        )
        if text and observation.combined_confidence >= minimum_combined_confidence:
            viable.append(observation)
        else:
            viable.append(
                PlateObservation(
                    None,
                    observation.detector_confidence,
                    observation.ocr_confidence,
                    plate_width,
                    plate_crop,
                    LOW_CONFIDENCE,
                )
            )

    qualified = [
        item for item in viable
        if item.cause is None
        and item.text
        and item.plate_width_px >= minimum_width
        and item.combined_confidence >= minimum_combined_confidence
    ]
    if qualified:
        return max(
            qualified,
            key=lambda item: (
                item.combined_confidence,
                item.detector_confidence,
                item.plate_width_px,
            ),
        )
    if seen_large_enough:
        return max(
            (item for item in viable if item.cause == LOW_CONFIDENCE),
            key=lambda item: item.combined_confidence,
            default=PlateObservation(None, 0.0, 0.0, 0, None, LOW_CONFIDENCE),
        )
    if seen_too_small:
        return PlateObservation(None, 0.0, 0.0, 0, None, TOO_SMALL)
    return PlateObservation(None, 0.0, 0.0, 0, None, NOT_DETECTED)


def choose_plate(
    readings: Sequence[PlateObservation],
    *,
    maximum_readings: int = config.PLATE_MAX_READINGS_PER_TRACK,
    minimum_width: int = config.PLATE_MIN_WIDTH_PX,
    minimum_combined_confidence: float = config.PLATE_MIN_COMBINED_CONFIDENCE,
) -> PlateDecision:
    if maximum_readings < 1:
        raise ValueError("maximum_readings must be positive.")
    recent = readings[-maximum_readings:]
    votes: dict[str, float] = defaultdict(float)
    latest_vote: dict[str, int] = {}
    for index, reading in enumerate(recent):
        if (
            reading.text
            and reading.plate_width_px >= minimum_width
            and reading.combined_confidence >= minimum_combined_confidence
            and reading.cause is None
        ):
            votes[reading.text] += reading.combined_confidence
            latest_vote[reading.text] = index
    if votes:
        text = max(votes, key=lambda item: (votes[item], latest_vote[item]))
        best = max(
            (
                reading for reading in recent
                if reading.text == text
                and reading.cause is None
                and reading.plate_width_px >= minimum_width
                and reading.combined_confidence >= minimum_combined_confidence
            ),
            key=lambda item: item.combined_confidence,
        )
        return PlateDecision(
            text,
            None,
            best.detector_confidence,
            best.ocr_confidence,
            best.combined_confidence,
            best.plate_width_px,
            best.crop,
        )

    if not recent:
        return PlateDecision(None, NOT_DETECTED, 0.0, 0.0, 0.0, 0, None)
    last = recent[-1]
    return PlateDecision(
        None,
        last.cause or LOW_CONFIDENCE,
        last.detector_confidence,
        last.ocr_confidence,
        last.combined_confidence,
        last.plate_width_px,
        last.crop,
    )


def mask_plate(text: str) -> str:
    """Show at most the first two and last two characters, masking the middle."""
    if len(text) <= 4:
        return text
    return f"{text[:2]}{'.' * (len(text) - 4)}{text[-2:]}"


def display_plate(text: str | None, mode: str) -> str | None:
    if text is None:
        return None
    if mode == "Full":
        return text
    if mode != "Masked":
        raise ValueError(f"Unsupported plate display mode: {mode}")
    return mask_plate(text)


def read_image_plates(
    image: np.ndarray,
    detections: Sequence[object],
    reader: PlateReader,
    *,
    enabled: bool = config.PLATE_READING_ENABLED,
    formats: Sequence[tuple[str, re.Pattern[str]]] | None = None,
) -> tuple[PlateResult, ...]:
    """Read plates for vehicle detections in one supplied image when explicitly enabled."""
    if not enabled:
        return ()
    selected_formats = tuple(formats) if formats is not None else load_plate_formats()
    height, width = image.shape[:2]
    band = math.hypot(width, height) * 2
    tracker = PlateTracker(
        reader,
        (0, height // 2),
        (max(1, width - 1), height // 2),
        fps=1.0,
        approach_band_px=band,
        every_n_frames=1,
        formats=selected_formats,
    )
    results = []
    for track_id, detection in enumerate(detections):
        vehicle_box = getattr(detection, "xyxy", None)
        if vehicle_box is None:
            vehicle_box = getattr(detection, "box", None)
        if vehicle_box is None:
            raise TypeError("Image detections must provide an xyxy bounding box.")
        tracker.update(image, track_id, vehicle_box, frame_number=0)
        results.append(tracker.finalize_track(track_id))
    tracker.clear()
    return tuple(results)


def load_plate_formats(
    path: Path = config.PLATE_FORMATS_JSON,
) -> tuple[tuple[str, re.Pattern[str]], ...]:
    try:
        content = path.read_text(encoding="utf-8")
        records = json.loads(content)
    except (OSError, ValueError) as error:
        raise PlateFormatError(f"Could not load plate formats from {path}: {error}") from error
    if not isinstance(records, list):
        raise PlateFormatError(f"{path} must contain a JSON list of named regular expressions.")
    formats: list[tuple[str, re.Pattern[str]]] = []
    for index, record in enumerate(records):
        if (
            not isinstance(record, Mapping)
            or not isinstance(record.get("name"), str)
            or not isinstance(record.get("pattern"), str)
        ):
            raise PlateFormatError(
                f"{path} entry {index + 1} must contain string name and pattern fields."
            )
        try:
            formats.append((record["name"], re.compile(record["pattern"])))
        except re.error as error:
            raise PlateFormatError(
                f"{path} entry {index + 1} has an invalid regular expression: {error}"
            ) from error
    return tuple(formats)


def matching_plate_format(
    text: str,
    formats: Sequence[tuple[str, re.Pattern[str]]],
) -> str | None:
    for name, pattern in formats:
        if pattern.fullmatch(text):
            return name
    return None


def composite_plate_text(event: Mapping[str, object], *, burn_full: bool) -> str | None:
    text = event.get("plate_text")
    if not isinstance(text, str) or not text:
        plate = event.get("plate")
        text = plate.text if isinstance(plate, PlateResult) else None
    if not isinstance(text, str) or not text:
        return None
    return text if burn_full else mask_plate(text)


def sanitize_plate_event(
    event: Mapping[str, object],
    *,
    include_plate_text: bool = False,
) -> dict[str, object]:
    """Remove plate text and image data from a serialized event unless explicitly enabled."""
    sanitized = {
        key: value
        for key, value in event.items()
        if key not in {
            "plate",
            "plate_text",
            "plate_crop",
            "zoomed_plate_picture",
            "plate_zoom_image",
            "plate_display",
            "_plate_reading_key",
        }
    }
    result = event.get("plate")
    legacy_text = event.get("plate_text")
    if include_plate_text and isinstance(result, PlateResult):
        sanitized["plate"] = {
            "track_id": result.track_id,
            "status": result.status,
            "cause": result.cause,
            "text": result.text,
            "combined_confidence": result.combined_confidence,
            "masked_text": result.masked_text,
            "matches_expected_format": result.matches_expected_format,
        }
    elif include_plate_text and isinstance(legacy_text, str):
        sanitized["plate_text"] = legacy_text
    return sanitized


def plate_history_metadata(
    enabled: bool,
    results: Sequence[PlateResult],
) -> dict[str, object]:
    """Return only the permitted aggregate plate fields for history records."""
    if not enabled:
        return {}
    return {
        "plate_reading_enabled": True,
        "plates_read": sum(result.status == "read" for result in results),
        "plates_not_legible": sum(result.status == "not_legible" for result in results),
    }


def export_crossing_rows(
    crossings: Sequence[Mapping[str, object]],
    *,
    include_plate_text: bool,
) -> tuple[tuple[str, ...], list[dict[str, object]]]:
    fields = ("track_id", "frame", "time_s", "direction", "class")
    if include_plate_text:
        fields += (
            "plate_text",
            "plate_detector_confidence",
            "plate_ocr_confidence",
            "plate_width_px",
            "plate_cause",
        )
    rows = []
    for crossing in crossings:
        row = {field: crossing.get(field, "") for field in fields}
        plate = crossing.get("plate")
        if include_plate_text and isinstance(plate, PlateResult):
            chosen = plate.chosen_reading
            row.update({
                "plate_text": plate.text or "",
                "plate_detector_confidence": (
                    chosen.detection_confidence if chosen is not None else ""
                ),
                "plate_ocr_confidence": (
                    chosen.ocr_confidence if chosen is not None else ""
                ),
                "plate_width_px": (
                    chosen.plate_width_px if chosen is not None else ""
                ),
                "plate_cause": plate.cause or "",
            })
        rows.append(row)
    return fields, rows
