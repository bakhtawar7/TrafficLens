"""Video tab: upload, validate, preview, count, and download.

Provenance is NOT required for uploaded files; the user accepts responsibility
via the notice shown in the uploader.  Provenance IS still required for sample
clips stored in data/samples/video/.

No result bytes are stored in the history database; only the filename, content
hash, and optional source note are recorded.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import queue
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from core import config, live_panel, settings
from core import history, plates
from core.video_counting import (
    QUALITY_PRESETS,
    VideoProcessingError,
    crossing_csv_with_source_note,
    draw_line_on_frame,
    _pad_frame_even,
    encode_h264,
    load_pipeline_model_key,
    list_sample_clips,
    process_video,
    process_video_upload,
    rickshaw_model_is_enabled,
    sample_frame_detections,
    validate_video_file,
    verify_video_provenance,
)

from . import components, copy as ui_copy
from . import density as density_view

# ---------------------------------------------------------------------------
# Accepted extensions (shown to Streamlit's file_uploader)
# ---------------------------------------------------------------------------
_VIDEO_EXTS = [e.lstrip(".") for e in config.ALLOWED_VIDEO_EXTENSIONS]

# ---------------------------------------------------------------------------
# Session-state keys
# ---------------------------------------------------------------------------
_KEY_STOP = "video_stop_flag"
_KEY_CACHE = "video_result_cache"   # dict keyed by cache_key → (result, video_bytes, csv_bytes)
_KEY_UPLOAD_HASH = "video_last_hash"
_KEY_PREPARED = "video_prepared_source"
_KEY_RUN = "video_live_run"
_KEY_PARAMS = "video_live_params"
_REPLAY_MAX_FRAMES = 300
_REPLAY_MAX_DIMENSION = 960
_REPLAY_MAX_BYTES = 40 * 1024 * 1024
logger = logging.getLogger(__name__)


class _MeasuredDetector:
    def __init__(self, detector, run_state: dict) -> None:
        self._detector = detector
        self._run_state = run_state

    def __getattr__(self, name: str):
        return getattr(self._detector, name)

    def detect(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return self._detector.detect(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - started
            with self._run_state["detector_lock"]:
                self._run_state["detector_seconds"] += elapsed
                self._run_state["detector_calls"] += 1


# ---------------------------------------------------------------------------
# Detector (cached at process level)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading the YOLOv8n model for video")
def _get_video_detector():
    from core.detector import build_detector
    return build_detector(load_pipeline_model_key())


@st.cache_resource(show_spinner="Loading the optional rickshaw-aware detector")
def _get_rickshaw_detector():
    from core.detector import build_detector
    return build_detector(config.FINETUNED_MODEL_KEY)


@st.cache_resource(show_spinner="Loading the local plate reader on first use")
def _get_plate_reader() -> plates.PlateReader:
    return plates.create_default_plate_reader()


def _plate_models_available() -> bool:
    cache = Path.home() / ".cache"
    detector_model = (
        cache / "open-image-models" / config.PLATE_DETECTOR_MODEL
        / "yolo-v9-t-384-license-plates-end2end.onnx"
    )
    ocr_model = (
        cache / "fast-plate-ocr" / config.PLATE_OCR_MODEL
        / "cct_xs_v2_global.onnx"
    )
    return detector_model.is_file() and ocr_model.is_file()


def _rickshaw_weights_available() -> bool:
    return (
        rickshaw_model_is_enabled()
        and config.FINETUNED_MODEL_WEIGHTS.is_file()
    )


def _downscale_live_frame(
    frame: np.ndarray, maximum_dimension: int = 1280
) -> tuple[np.ndarray, float]:
    if max(frame.shape[:2]) <= maximum_dimension:
        return frame, 1.0
    scale = maximum_dimension / max(frame.shape[:2])
    resized = cv2.resize(
        frame,
        (max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _settings_hash(*, rickshaw_mode: bool = False) -> str:
    try:
        standard = hashlib.sha256(config.FINAL_SETTINGS_JSON.read_bytes()).hexdigest()
        pipeline = hashlib.sha256(config.PIPELINE_MODELS_JSON.read_bytes()).hexdigest()
        fine = (
            hashlib.sha256(config.FINETUNED_SETTINGS_JSON.read_bytes()).hexdigest()
            if rickshaw_mode else ""
        )
        return hashlib.sha256(f"{standard}|{pipeline}|{fine}".encode()).hexdigest()
    except OSError:
        return "unavailable"


def _cache_key(
    content_hash: str,
    line_start: tuple[int, int],
    line_end: tuple[int, int],
    start_s: float,
    end_s: float,
    stride: int,
    inbound_label: str,
    outbound_label: str,
    quality_preset: str = "Full",
    max_dimension: int | None = None,
    trail_length: int = 12,
    trails_enabled: bool = True,
    rickshaw_mode: bool = False,
    plate_mode: bool = False,
    plate_every_n_frames: int = config.PLATE_EVERY_N_FRAMES,
    plate_max_readings_per_track: int = config.PLATE_MAX_READINGS_PER_TRACK,
    selected_classes: tuple[str, ...] = (),
    show_plate_boxes: bool = False,
    include_plate_text_in_exports: bool = False,
    burn_plates_into_video: bool = False,
    mask_plates: bool = False,
    source_note: str = "",
    frame_ratio: str = "16:9",
) -> str:
    return hashlib.sha256(
        f"{content_hash}|{_settings_hash(rickshaw_mode=rickshaw_mode)}|{line_start}|{line_end}"
        f"|{start_s:.3f}|{end_s:.3f}|{stride}|{inbound_label}|{outbound_label}"
        f"|{quality_preset}|{max_dimension}|{trail_length}|{trails_enabled}"
        f"|{rickshaw_mode}|{load_pipeline_model_key()}|{plate_mode}"
        f"|{plate_every_n_frames}|{plate_max_readings_per_track}|{selected_classes}"
        f"|{show_plate_boxes}|{include_plate_text_in_exports}"
        f"|{burn_plates_into_video}|{mask_plates}"
        f"|{hashlib.sha256(source_note.encode('utf-8')).hexdigest()}"
        f"|{frame_ratio}"
        .encode()
    ).hexdigest()


def _first_readable_frame(path: Path) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def _create_replay_frames(
    video_path: Path, folder: Path, display_width: int | None = None
) -> tuple[list[Path], list[int]]:
    """Create bounded JPEG replay frames for browsers that cannot play the MP4."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        return [], []
    try:
        frame_count = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        step = max(1, math.ceil(frame_count / _REPLAY_MAX_FRAMES))
        paths: list[Path] = []
        frame_numbers: list[int] = []
        total_bytes = 0
        frame_number = 0
        while len(paths) < _REPLAY_MAX_FRAMES:
            ok, frame = capture.read()
            if not ok:
                break
            if display_width is not None:
                frame = frame[:, :display_width]
            if frame_number % step == 0:
                height, width = frame.shape[:2]
                scale = min(1.0, _REPLAY_MAX_DIMENSION / max(width, height))
                if scale < 1:
                    frame = cv2.resize(
                        frame,
                        (max(1, round(width * scale)), max(1, round(height * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                ok, encoded = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82]
                )
                if not ok:
                    raise OSError("Could not encode a replay frame.")
                payload = encoded.tobytes()
                if total_bytes + len(payload) > _REPLAY_MAX_BYTES:
                    break
                path = folder / f"frame_{len(paths):05d}.jpg"
                path.write_bytes(payload)
                total_bytes += len(payload)
                paths.append(path)
                frame_numbers.append(frame_number)
            frame_number += 1
        return paths, frame_numbers
    finally:
        capture.release()


def _read_replay_stage(path: Path, frame_ratio: str) -> np.ndarray:
    encoded = np.fromfile(path, dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None:
        raise OSError(f"Could not read replay frame '{path.name}'.")
    fitted, _ = components.fit_frame(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), frame_ratio
    )
    return fitted


def _render_stage_frame(
    container,
    frame: np.ndarray,
    frame_ratio: str,
    tracking_count: int,
) -> None:
    fitted, _ = components.fit_frame(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        frame_ratio,
    )
    encoded, buffer = cv2.imencode(
        ".jpg",
        cv2.cvtColor(fitted, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 82],
    )
    if not encoded:
        raise OSError(ui_copy.VIDEO_FRAME_ENCODE_ERROR)
    data_uri = "data:image/jpeg;base64," + base64.b64encode(buffer).decode("ascii")
    container.markdown(
        components.video_stage_markup(data_uri, frame_ratio, tracking_count),
        unsafe_allow_html=True,
    )


def _render_stage_rgb(
    container,
    frame_rgb: np.ndarray,
    frame_ratio: str,
    tracking_count: int,
) -> None:
    encoded, buffer = cv2.imencode(
        ".jpg",
        cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 82],
    )
    if not encoded:
        raise OSError(ui_copy.VIDEO_FRAME_ENCODE_ERROR)
    data_uri = "data:image/jpeg;base64," + base64.b64encode(buffer).decode("ascii")
    container.markdown(
        components.video_stage_markup(data_uri, frame_ratio, tracking_count),
        unsafe_allow_html=True,
    )


def _detector_time_ms(run: dict | None) -> str:
    if not run:
        return "—"
    lock = run.get("detector_lock")
    if lock is None:
        calls = int(run.get("detector_calls", 0))
        seconds = float(run.get("detector_seconds", 0.0))
    else:
        with lock:
            calls = int(run.get("detector_calls", 0))
            seconds = float(run.get("detector_seconds", 0.0))
    if calls < 1:
        return "—"
    return f"{seconds * 1000 / calls:.1f}"


@st.fragment(run_every=0.1)
def _render_video_header() -> None:
    run = st.session_state.get(_KEY_RUN)
    prepared = st.session_state.get(_KEY_PREPARED)
    status = ui_copy.VIDEO_STATUS_IDLE
    state = None

    if run and run.get("active"):
        status = ui_copy.VIDEO_STATUS_LIVE
        latest = run.get("latest")
        if latest is not None:
            state = latest[1]
    elif run and run.get("done"):
        status = ui_copy.VIDEO_STATUS_DONE
        result = run.get("result")
        if result is not None and result.timeline:
            target_frame = int(result.timeline[-1].get("frame", 0))
            cache_key = str(run.get("cache_key", ""))
            replay_frame = st.session_state.get(f"video_replay_{cache_key}")
            if replay_frame is None:
                replay_index = st.session_state.get(
                    f"video_replay_index_{cache_key}"
                )
                frame_numbers = run.get("replay_frame_numbers", ())
                if replay_index is not None and frame_numbers:
                    replay_frame = frame_numbers[
                        min(int(replay_index), len(frame_numbers) - 1)
                    ]
            if replay_frame is not None:
                state, _ = live_panel.timeline_state(
                    result.timeline,
                    result.feed_events,
                    frame_number=int(replay_frame),
                )
            if state is None:
                state = result.timeline[-1]
        elif run.get("latest") is not None:
            state = run["latest"][1]

    source = (
        str(prepared.get("name", ui_copy.VIDEO_SOURCE_EMPTY))
        if prepared else ui_copy.VIDEO_SOURCE_EMPTY
    )
    if state is not None:
        elapsed = f"{float(state.get('time_s', 0.0)):.2f}s"
    elif prepared:
        elapsed = "0.00s"
    else:
        elapsed = ui_copy.VIDEO_ELAPSED_EMPTY
    components.video_header_strip(status, source, elapsed)


def _snapshot_png(
    run: dict | None,
    prepared: dict | None,
    params: dict,
    *,
    mask_plates: bool,
) -> bytes | None:
    state = None
    frame = None
    if run and run.get("latest") is not None:
        frame, state = run["latest"]
        frame = frame.copy()
    elif prepared and Path(prepared["path"]).is_file():
        frame = _first_readable_frame(prepared["path"])
        if frame is not None:
            frame = draw_line_on_frame(
                frame,
                params.get("line_start", (0, 0)),
                params.get("line_end", (0, 0)),
                params.get("inbound_label", ""),
                params.get("outbound_label", ""),
            )
            state = {
                "tally": live_panel.empty_tally(
                    rickshaw_enabled=bool(params.get("rickshaw_mode"))
                ),
                "vehicles_in_view": 0,
                "elapsed_s": 0.0,
                "feed": [],
                "plates_read": 0,
                "vehicles_crossed": 0,
                "tracks": [],
            }
    if frame is None or state is None:
        return None

    frame = live_panel.mask_plate_regions(
        frame,
        state.get("tracks", ()),
        mask_plates=mask_plates,
    )
    snapshot = live_panel.compose_traffic_frame(
        frame,
        state.get("tally", {}),
        vehicles_in_view=int(state.get("vehicles_in_view", 0)),
        elapsed_s=float(state.get("elapsed_s", 0.0)),
        feed=state.get("feed", ()),
        plate_reading_enabled=bool(params.get("plate_mode")),
        plates_read=int(state.get("plates_read", 0)),
        vehicles_crossed=int(state.get("vehicles_crossed", 0)),
        mask_plates=mask_plates,
        burn_plates=bool(params.get("plate_mode")),
    )
    encoded, buffer = cv2.imencode(".png", snapshot)
    if not encoded:
        raise OSError(ui_copy.VIDEO_SNAPSHOT_ERROR)
    return buffer.tobytes()


def _stage_video_bytes(
    video_bytes: bytes, display_width: int, fps: float
) -> bytes | None:
    """Make a stage-only browser video from the annotated side-by-side result."""
    with tempfile.TemporaryDirectory(prefix="trafficlens_stage_") as temporary:
        root = Path(temporary)
        source = root / "composite.mp4"
        raw_stage = root / "stage.avi"
        encoded_stage = root / "stage.mp4"
        source.write_bytes(video_bytes)
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            capture.release()
            logger.warning("Could not open the processed video for stage extraction.")
            return None
        writer = None
        try:
            ok, first = capture.read()
            if not ok:
                logger.warning("The processed video has no readable stage frame.")
                return None
            stage = first[:, :display_width]
            stage = _pad_frame_even(stage)
            height, width = stage.shape[:2]
            writer = cv2.VideoWriter(
                str(raw_stage),
                cv2.VideoWriter_fourcc(*"MJPG"),
                max(float(fps), 1.0),
                (width, height),
            )
            if not writer.isOpened():
                logger.warning("Could not create a temporary stage video.")
                return None
            writer.write(stage)
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                stage = _pad_frame_even(frame[:, :display_width])
                writer.write(stage)
        finally:
            capture.release()
            if writer is not None:
                writer.release()
        if not encode_h264(raw_stage, encoded_stage):
            return None
        return encoded_stage.read_bytes()


def _render_preview(frame: np.ndarray, line_start, line_end, inbound_label, outbound_label) -> None:
    overlay = draw_line_on_frame(frame, line_start, line_end, inbound_label, outbound_label)
    _render_stage_frame(
        st,
        overlay,
        st.session_state.get("video_frame_ratio", "16:9"),
        0,
    )


def _render_results(result, video_bytes: bytes, csv_bytes: bytes, encoding_used: str) -> None:
    """Display counts and download buttons for a completed or partial result."""
    partial_note = " (partial — processing was stopped early)" if result.partial else ""
    st.success(f"Processed {result.frames_processed} frames at {result.fps:.1f} fps.{partial_note}")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Inbound", result.inbound)
    col2.metric("Outbound", result.outbound)
    col3.metric("Tracks", result.track_count)
    col4.metric("ID fragments", result.fragment_count,
                help="Apparent track re-identifications. Each fragment may cause a double count or miss.")

    if result.inbound_by_class or result.outbound_by_class:
        all_classes = sorted(
            set(result.inbound_by_class) | set(result.outbound_by_class)
        )
        import pandas as pd
        rows = [
            {
                "Class": cls,
                "Inbound": result.inbound_by_class.get(cls, 0),
                "Outbound": result.outbound_by_class.get(cls, 0),
            }
            for cls in all_classes
        ]
        st.markdown("**Crossings by class**")
        st.dataframe(pd.DataFrame(rows), hide_index=True)

    if encoding_used == "h264":
        st.video(video_bytes)
    else:
        with tempfile.TemporaryDirectory(prefix="trafficlens_replay_") as temporary:
            root = Path(temporary)
            source = root / "processed.mp4"
            replay_dir = root / "frames"
            replay_dir.mkdir()
            source.write_bytes(video_bytes)
            replay_frames, _ = _create_replay_frames(source, replay_dir, result.width)
            if replay_frames:
                replay_index = st.slider(
                    "Replay position",
                    0,
                    len(replay_frames) - 1,
                    len(replay_frames) - 1,
                    key="video_sync_replay_position",
                )
                st.image(
                    _read_replay_stage(replay_frames[replay_index], "16:9"),
                    width="stretch",
                )
            else:
                st.info("Preview unavailable.")

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "Download annotated video" if encoding_used == "h264" else "Download video",
        video_bytes,
        file_name="trafficlens_annotated.mp4",
        mime="video/mp4",
        key="video_dl_annotated",
    )
    dl2.download_button(
        "Download crossing CSV",
        csv_bytes,
        file_name="trafficlens_crossings.csv",
        mime="text/csv",
        key="video_dl_csv",
    )


def _record_video_history(result, params: dict) -> tuple[str | None, str | None]:
    try:
        recorded = history.record_video_run(
            {
                "run_key": params["cache_key"],
                "input_filename": params["input_filename"],
                "content_sha256": params["content_hash"],
                "source_note": params.get("source_note", ""),
                "settings_sha256": _settings_hash(
                    rickshaw_mode=bool(params["rickshaw_mode"])
                ),
                "line_start": params["line_start"],
                "line_end": params["line_end"],
                "start_s": params["start_s"],
                "end_s": params["end_s"],
                "partial": result.partial,
                "frames_processed": result.frames_processed,
                "inbound": result.inbound,
                "outbound": result.outbound,
                "track_count": result.track_count,
                "fragment_count": result.fragment_count,
                "plate_reading_enabled": bool(params.get("plate_mode")),
                "plates_read": result.plates_read,
                "plates_not_legible": result.plates_not_legible,
                "model": result.model,
                "confidence": result.confidence,
                "rickshaw_mode": bool(params["rickshaw_mode"]),
                "counts_by_class": {
                    name: int(result.inbound_by_class.get(name, 0))
                    + int(result.outbound_by_class.get(name, 0))
                    for name in set(result.inbound_by_class)
                    | set(result.outbound_by_class)
                },
            }
        )
    except (history.HistoryStoreError, KeyError, TypeError, ValueError) as error:
        return None, str(error)
    return recorded.run_id, None


# ---------------------------------------------------------------------------
# Line configuration panel
# ---------------------------------------------------------------------------

def _line_controls(
    width: int,
    height: int,
    *,
    key_prefix: str = "video",
) -> tuple[tuple[int, int], tuple[int, int], str, str]:
    """Return (line_start, line_end, inbound_label, outbound_label)."""
    st.markdown(f"**{ui_copy.VIDEO_CONTROL_LINE}**")
    st.caption(ui_copy.VIDEO_LINE_DIRECTION_HELP)

    preset = st.selectbox(
        ui_copy.VIDEO_LINE_PRESET_LABEL,
        ui_copy.VIDEO_LINE_PRESET_OPTIONS,
        key=f"{key_prefix}_line_preset",
        help=ui_copy.VIDEO_LINE_PRESET_HELP,
    )
    if preset == "Horizontal mid-frame":
        default_x1, default_y1 = 0, height // 2
        default_x2, default_y2 = width - 1, height // 2
    elif preset == "Vertical mid-frame":
        default_x1, default_y1 = width // 2, 0
        default_x2, default_y2 = width // 2, height - 1
    else:
        default_x1, default_y1 = 0, height // 2
        default_x2, default_y2 = width - 1, height // 2

    c1, c2, c3, c4 = st.columns(4)
    x1 = int(c1.number_input(ui_copy.VIDEO_LINE_START_X, 0, width - 1, default_x1, key=f"{key_prefix}_x1"))
    y1 = int(c2.number_input(ui_copy.VIDEO_LINE_START_Y, 0, height - 1, default_y1, key=f"{key_prefix}_y1"))
    x2 = int(c3.number_input(ui_copy.VIDEO_LINE_END_X, 0, width - 1, default_x2, key=f"{key_prefix}_x2"))
    y2 = int(c4.number_input(ui_copy.VIDEO_LINE_END_Y, 0, height - 1, default_y2, key=f"{key_prefix}_y2"))

    d1, d2 = st.columns(2)
    inbound_label = d1.text_input(
        ui_copy.VIDEO_INBOUND_LABEL,
        value=ui_copy.VIDEO_INBOUND_DEFAULT,
        key=f"{key_prefix}_inbound_label",
        help=ui_copy.VIDEO_INBOUND_HELP,
    )
    outbound_label = d2.text_input(
        ui_copy.VIDEO_OUTBOUND_LABEL,
        value=ui_copy.VIDEO_OUTBOUND_DEFAULT,
        key=f"{key_prefix}_outbound_label",
    )
    return (
        (x1, y1),
        (x2, y2),
        inbound_label or ui_copy.VIDEO_INBOUND_DEFAULT,
        outbound_label or ui_copy.VIDEO_OUTBOUND_DEFAULT,
    )


# ---------------------------------------------------------------------------
# Processing controls panel
# ---------------------------------------------------------------------------

def _processing_controls(duration_s: float | None) -> tuple[float, float, int]:
    """Return (start_s, end_s, frame_stride)."""
    st.markdown("**Processing range and speed**")
    max_s = duration_s if duration_s and duration_s > 0 else 600.0

    allow_longer = st.checkbox(
        f"Process beyond the default {config.VIDEO_DEFAULT_MAX_SECONDS:.0f} s limit",
        key="video_allow_longer",
        help="Processing time scales linearly with clip length. Long clips can take several minutes.",
    )
    if allow_longer:
        st.warning(
            f"Extended processing is enabled. Clips longer than "
            f"{config.VIDEO_DEFAULT_MAX_SECONDS:.0f} s may take several minutes "
            "depending on hardware."
        )
    effective_max = max_s if allow_longer else min(max_s, config.VIDEO_DEFAULT_MAX_SECONDS)

    c1, c2 = st.columns(2)
    start_s = float(c1.number_input(
        "Start (seconds)", 0.0, float(effective_max), 0.0, 1.0, key="video_start_s",
        help="Skip to this point before processing begins.",
    ))
    end_s = float(c2.number_input(
        "End (seconds)", start_s, float(effective_max), float(effective_max), 1.0,
        key="video_end_s",
        help="Stop processing at this point.",
    ))

    stride = int(st.slider(
        "Frame stride",
        min_value=1, max_value=10, value=1, step=1,
        key="video_stride",
        help=(
            "Process every Nth frame. Stride 1 = every frame (slowest, most accurate). "
            "Stride 2 = every other frame (2× faster, may miss fast crossings)."
        ),
    ))
    if stride > 1:
        st.caption(
            f"Stride {stride}: approximately {1/stride:.0%} of frames will be processed. "
            "Fast-moving vehicles may be missed."
        )
    return start_s, end_s, stride


# ---------------------------------------------------------------------------
# View check
# ---------------------------------------------------------------------------

def _view_check(input_path: Path, confidence: float, input_size, nms_iou,
                start_s: float, end_s: float) -> None:
    if not st.button("Run view check (3 sample frames)", key="video_view_check",
                     help="Detect vehicles on 3 frames to confirm the angle suits these models."):
        return
    with st.spinner("Sampling 3 frames…"):
        try:
            counts = sample_frame_detections(
                input_path, _get_video_detector(), confidence, input_size, nms_iou,
                start_s=start_s, end_s=end_s if end_s > start_s else None,
            )
        except Exception as exc:
            st.warning(f"View check failed: {exc}")
            return
    st.write(f"Vehicles found on 3 sample frames: {counts}")
    if all(c == 0 for c in counts):
        st.warning(
            "No vehicles were detected in the preview. You can still continue."
        )
    else:
        st.success(f"View check passed — vehicles visible in at least one sample frame.")


# ---------------------------------------------------------------------------
# Main pipeline for a path-on-disk video
# ---------------------------------------------------------------------------

def _process_and_show(
    input_path: Path,
    content_hash: str,
    source_note: str,
    meta: dict,
    line_start: tuple[int, int],
    line_end: tuple[int, int],
    start_s: float,
    end_s: float,
    stride: int,
    inbound_label: str,
    outbound_label: str,
    for_sample: bool = False,
    sample_provenance: dict | None = None,
) -> None:
    ck = _cache_key(content_hash, line_start, line_end, start_s, end_s, stride,
                    inbound_label, outbound_label)

    cache: dict = st.session_state.get(_KEY_CACHE, {})
    if ck in cache:
        result, video_bytes, csv_bytes = cache[ck]
        st.info("Showing cached result — settings and line unchanged.")
        enc = getattr(result, "_encoding_used", "mp4v")
        _render_results(result, video_bytes, csv_bytes, enc)
        return

    # --- confidence / size / nms from settings ---
    try:
        srec = settings.settings_record(config.FINAL_SETTINGS_JSON)
        msettings = srec["models"].get(config.DEFAULT_MODEL_NAME, {})
        confidence = float(msettings.get("confidence", config.DEFAULT_CONFIDENCE))
        input_size = msettings.get("input_size")
        nms_iou = msettings.get("nms_iou") if msettings.get("uses_nms") else None
    except Exception:
        confidence = config.DEFAULT_CONFIDENCE
        input_size = None
        nms_iou = None

    _view_check(input_path, confidence, input_size, nms_iou, start_s, end_s)

    if not st.button("Process video", type="primary", key="video_process_btn"):
        return

    # Initialise stop flag in session state
    st.session_state[_KEY_STOP] = [False]

    stop_col, _ = st.columns([1, 4])
    stop_btn = stop_col.button("Stop", key="video_stop_btn",
                               help="End processing cleanly; partial results will be shown.")
    if stop_btn:
        st.session_state[_KEY_STOP][0] = True

    progress_bar = st.progress(0, text="Starting…")
    fps_display = st.empty()
    t_start = time.perf_counter()
    frames_done = [0]

    def _progress(done: int, total: int) -> None:
        frames_done[0] = done
        frac = min(done / max(total, 1), 1.0)
        elapsed = time.perf_counter() - t_start
        fps_now = done / max(elapsed, 1e-6)
        remaining = (total - done) / max(fps_now, 1e-6) if total > done else 0
        progress_bar.progress(frac, text=f"{done}/{total} frames")
        fps_display.caption(
            f"{fps_now:.1f} frames/s — "
            f"~{remaining:.0f} s remaining"
        )

    with tempfile.TemporaryDirectory(prefix="trafficlens_out_") as tmp_out:
        out_video = Path(tmp_out) / "annotated.mp4"
        out_csv = Path(tmp_out) / "crossings.csv"

        try:
            with st.spinner("Processing…"):
                if for_sample:
                    result = process_video(
                        input_path, out_video, out_csv,
                        _get_video_detector(), line_start, line_end,
                        provenance_path=config.VIDEO_PROVENANCE_CSV,
                    )
                else:
                    result = process_video_upload(
                        input_path, out_video, out_csv,
                        _get_video_detector(), line_start, line_end,
                        start_s=start_s,
                        end_s=end_s if end_s > start_s else None,
                        frame_stride=stride,
                        inbound_label=inbound_label,
                        outbound_label=outbound_label,
                        stop_flag=st.session_state.get(_KEY_STOP),
                        progress_callback=_progress,
                        source_note=source_note,
                    )
        except VideoProcessingError as exc:
            progress_bar.empty()
            fps_display.empty()
            st.error(str(exc))
            return
        except Exception as exc:
            progress_bar.empty()
            fps_display.empty()
            st.error(
                f"An unexpected error occurred during processing: {exc}. "
                "Check the video file and try again."
            )
            return

        progress_bar.progress(1.0, text="Done")
        fps_display.empty()

        video_bytes = out_video.read_bytes()
        csv_bytes = out_csv.read_bytes()

    # Cache result
    cache[ck] = (result, video_bytes, csv_bytes)
    st.session_state[_KEY_CACHE] = cache

    enc = getattr(result, "_encoding_used", "mp4v")
    _render_results(result, video_bytes, csv_bytes, enc)


# ---------------------------------------------------------------------------
# Main render function
# ---------------------------------------------------------------------------

def render() -> None:
    """Render the responsive single-view video workflow."""
    _render_live_view()


def _render_video_meta(meta: dict) -> None:
    fps_note = " (assumed — container did not report a valid rate)" if meta["assumed_fps"] else ""
    duration_note = (
        f"{meta['duration_s']:.1f} s"
        if meta["duration_s"] is not None
        else "unknown"
    )
    st.caption(
        f"Resolution: {meta['width']} × {meta['height']} px | "
        f"Frame rate: {meta['fps']:.2f} fps{fps_note} | "
        f"Duration: {duration_note}"
        + (
            f" | Frames (container header): {meta['frame_count']}"
            if meta["frame_count"] is not None
            else ""
        )
    )


def _cleanup_run(run: dict | None) -> None:
    if not run:
        return
    stop_flag = run.get("stop_flag")
    if stop_flag is not None:
        stop_flag[0] = True
    thread = run.get("thread")
    if thread is not None and thread.is_alive():
        thread.join()
    updates = run.get("updates")
    if updates is not None:
        while not updates.empty():
            try:
                updates.get_nowait()
            except queue.Empty:
                break
    run["latest"] = None
    run["result"] = None
    run["video_bytes"] = None
    run["stage_video_bytes"] = None
    run["csv_bytes"] = None
    run["density_map"] = None
    run["density_reference_frame"] = None
    replay_temporary = run.pop("replay_temporary", None)
    if replay_temporary is not None:
        replay_temporary.cleanup()
    run["replay_frames"] = []
    run["replay_frame_numbers"] = []
    params = run.get("params")
    if isinstance(params, dict):
        params.pop("plate_reader", None)
        params.pop("plate_formats", None)
    temporary = run.pop("temporary", None)
    if temporary is not None:
        temporary.cleanup()


def _release_prepared_source() -> None:
    _cleanup_run(st.session_state.pop(_KEY_RUN, None))
    prepared = st.session_state.pop(_KEY_PREPARED, None)
    if prepared and prepared.get("temporary") is not None:
        prepared["temporary"].cleanup()
    st.session_state.pop(_KEY_UPLOAD_HASH, None)
    st.session_state[_KEY_CACHE] = {}
    st.session_state.pop(_KEY_PARAMS, None)
    st.session_state.pop(_KEY_STOP, None)
    st.session_state.pop("video_quality_benchmarks", None)


def _prepare_uploaded_source(uploaded, *, force_reload: bool = False) -> dict:
    data = uploaded.getvalue()
    content_hash = _file_hash(data)
    current = st.session_state.get(_KEY_PREPARED)
    if current and current.get("content_hash") == content_hash:
        if current["path"].is_file() and not force_reload:
            del data
            return current
        completed_run = st.session_state.get(_KEY_RUN)
        if (
            not force_reload
            and completed_run
            and completed_run.get("done")
            and completed_run.get("params", {}).get("content_hash") == content_hash
        ):
            del data
            return current
        if current.get("temporary") is not None:
            current["temporary"].cleanup()
        temporary = tempfile.TemporaryDirectory(prefix="trafficlens_upload_")
        path = Path(temporary.name) / Path(uploaded.name).name
        try:
            path.write_bytes(data)
            meta = validate_video_file(
                path,
                max_bytes=config.MAX_VIDEO_UPLOAD_BYTES,
                max_seconds=9999,
            )
        except Exception:
            temporary.cleanup()
            raise
        finally:
            del data
        current.update(path=path, meta=meta, temporary=temporary)
        return current

    _release_prepared_source()
    temporary = tempfile.TemporaryDirectory(prefix="trafficlens_upload_")
    path = Path(temporary.name) / Path(uploaded.name).name
    try:
        path.write_bytes(data)
        meta = validate_video_file(
            path,
            max_bytes=config.MAX_VIDEO_UPLOAD_BYTES,
            max_seconds=9999,
        )
    except Exception:
        temporary.cleanup()
        raise
    finally:
        del data

    prepared = {
        "path": path,
        "content_hash": content_hash,
        "name": Path(uploaded.name).name,
        "meta": meta,
        "sample": False,
        "source_note": "",
        "temporary": temporary,
    }
    st.session_state[_KEY_PREPARED] = prepared
    st.session_state[_KEY_UPLOAD_HASH] = content_hash
    return prepared


def _set_sample_source(clip: dict[str, str]) -> dict:
    path = Path(clip["path"])
    content_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    current = st.session_state.get(_KEY_PREPARED)
    if current and current.get("content_hash") == content_hash:
        return current
    _release_prepared_source()
    meta = validate_video_file(
        path,
        max_bytes=config.MAX_VIDEO_UPLOAD_BYTES,
        max_seconds=9999,
    )
    prepared = {
        "path": path,
        "content_hash": content_hash,
        "name": clip["filename"],
        "meta": meta,
        "sample": True,
        "source_note": clip["licence_text"],
        "temporary": None,
    }
    st.session_state[_KEY_PREPARED] = prepared
    return prepared


def _render_traffic_panel(
    tally,
    vehicles_in_view: int,
    elapsed_s: float,
    events,
    *,
    rickshaw_mode: bool,
    key_scope: str,
    plate_enabled: bool = False,
    mask_plates: bool = False,
    plates_read: int = 0,
    vehicles_crossed: int = 0,
) -> bool:
    if "video_mask_plates" not in st.session_state:
        st.session_state["video_mask_plates"] = False
    masked = bool(st.session_state.get("video_mask_plates", mask_plates))
    total_in = sum(int(values.get("inbound", 0)) for values in tally.values())
    total_out = sum(int(values.get("outbound", 0)) for values in tally.values())
    total = total_in + total_out

    with components.video_panel_card(ui_copy.VIDEO_CROSSINGS):
        components.video_crossing_totals(total, total_in, total_out)

    category_order = ["car", "bus", "truck", "motorcycle", "rickshaw", "other"]
    with components.video_panel_card(ui_copy.VIDEO_BY_TYPE):
        for category in category_order:
            values = tally.get(category, {})
            components.video_type_row(category, int(values.get("total", 0)))

    latest = live_panel.latest_event(events)
    with_plate_models = _plate_models_available()
    if latest is None:
        if not plate_enabled:
            empty_plate_message = ui_copy.VIDEO_PLATE_OFF
        elif not with_plate_models:
            empty_plate_message = ui_copy.VIDEO_PLATE_MODELS_UNAVAILABLE
        else:
            empty_plate_message = ui_copy.VIDEO_NO_PLATE
        components.video_latest_vehicle_card(
            ui_copy.VIDEO_LATEST_VEHICLE,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            f"{ui_copy.VIDEO_NO_CROSSING} {empty_plate_message}",
        )
    else:
        vehicle_type = str(latest.get("class", "other"))
        track_id = int(latest.get("track_id", -1))
        time_label = f"{float(latest.get('time_s', 0)):.2f}s"
        direction = str(latest.get("direction", ""))
        plate_image = None
        plate_text_value = None
        plate_status_label = None
        pixel_width_label = None
        empty_plate_message = ""
        if not plate_enabled:
            empty_plate_message = ui_copy.VIDEO_PLATE_OFF
        elif (
            not with_plate_models
            and latest.get("plate") is None
            and latest.get("plate_text") is None
            and latest.get("plate_zoom_image") is None
        ):
            empty_plate_message = ui_copy.VIDEO_PLATE_MODELS_UNAVAILABLE
        else:
            result = latest.get("plate")
            raw_status = str(
                getattr(result, "status", latest.get("plate_status", "reading"))
            )
            zoomed = latest.get("plate_zoom_image")
            if isinstance(zoomed, np.ndarray):
                shown_crop = (
                    cv2.GaussianBlur(zoomed, (9, 9), 0)
                    if masked else zoomed
                )
                plate_image = cv2.cvtColor(shown_crop, cv2.COLOR_BGR2RGB)
                width_px = int(latest.get("plate_original_width_px", 0))
                if width_px > 0:
                    pixel_width_label = f"{width_px} px"
            if raw_status == "read":
                plate_status_label = ui_copy.VIDEO_STATUS_READ
                result_text = getattr(result, "text", None) or latest.get("plate_text")
                if isinstance(result_text, str):
                    plate_text_value = (
                        plates.mask_plate(result_text) if masked else result_text
                    )
            elif raw_status == "reading":
                plate_status_label = ui_copy.VIDEO_STATUS_READING
            else:
                plate_status_label = ui_copy.VIDEO_STATUS_NOT_LEGIBLE
                empty_plate_message = ui_copy.VIDEO_NO_CROP

        components.video_latest_vehicle_card(
            ui_copy.VIDEO_LATEST_VEHICLE,
            vehicle_type,
            track_id,
            time_label,
            direction,
            plate_image,
            plate_text_value,
            plate_status_label,
            pixel_width_label,
            empty_plate_message,
        )

    with components.video_panel_card(ui_copy.VIDEO_RECENT):
        categories = category_order
        filter_options = [ui_copy.VIDEO_FILTER_ALL, *(name.title() for name in categories)]
        chosen_filter = st.selectbox(
            ui_copy.VIDEO_FILTER_LABEL,
            filter_options,
            key=f"{key_scope}_feed_filter",
        )
        limit_key = f"{key_scope}_feed_limit"
        if limit_key not in st.session_state:
            st.session_state[limit_key] = 8
        limit = min(int(st.session_state[limit_key]), config.VIDEO_FEED_MAX_LIMIT)
        filtered = live_panel.feed_items(
            events,
            category=None
            if chosen_filter == ui_copy.VIDEO_FILTER_ALL
            else chosen_filter.casefold(),
            limit=limit + 1,
        )
        latest_filtered = live_panel.latest_event(filtered)
        recent = [item for item in filtered if item is not latest_filtered][:limit]
        with st.container(
            height=82,
            border=False,
            key=f"{key_scope}_recent_crossings",
        ):
            if not recent:
                st.caption(ui_copy.VIDEO_NO_RECENT)
            for event in recent:
                with st.container(border=True):
                    thumb_col, detail_col = st.columns([0.24, 0.76])
                    thumbnail = event.get("thumbnail")
                    if isinstance(thumbnail, np.ndarray):
                        thumb_col.image(
                            cv2.cvtColor(thumbnail, cv2.COLOR_BGR2RGB),
                            width=56,
                        )
                    detail_col.markdown(
                        f"**{str(event.get('class', 'other')).title()} · "
                        f"#{int(event.get('track_id', -1))}**"
                    )
                    detail_col.caption(
                        f"{float(event.get('time_s', 0)):.2f}s · "
                        f"{str(event.get('direction', '')).title()}"
                    )
                    if plate_enabled:
                        small_crop = event.get("plate_crop")
                        if isinstance(small_crop, np.ndarray):
                            shown_small = (
                                cv2.GaussianBlur(small_crop, (9, 9), 0)
                                if masked else small_crop
                            )
                            detail_col.image(
                                cv2.cvtColor(shown_small, cv2.COLOR_BGR2RGB),
                                width=72,
                            )
                        result = event.get("plate")
                        status = str(
                            getattr(result, "status", event.get("plate_status", "reading"))
                        )
                        text = getattr(result, "text", None) or event.get("plate_text")
                        if status == "read" and isinstance(text, str):
                            detail_col.caption(
                                plates.mask_plate(text) if masked else text
                            )
                        elif status == "reading":
                            detail_col.caption(ui_copy.VIDEO_STATUS_READING)
                        else:
                            detail_col.caption(ui_copy.VIDEO_STATUS_NOT_LEGIBLE)
        if len(filtered) > limit and limit < config.VIDEO_FEED_MAX_LIMIT:
            if st.button(ui_copy.VIDEO_LOAD_MORE, key=f"{key_scope}_feed_more"):
                st.session_state[limit_key] = min(
                    limit + 8, config.VIDEO_FEED_MAX_LIMIT
                )

    run = st.session_state.get(_KEY_RUN)
    current_fps = run.get("display_fps") if run else None
    if current_fps is None and run and run.get("result") and run["result"].timeline:
        current_fps = run["result"].timeline[-1].get("measured_fps")
    fps_label = f"{float(current_fps):.1f}" if current_fps is not None else "—"
    components.video_system_card(
        ui_copy.VIDEO_SYSTEM,
        fps_label,
        _detector_time_ms(run),
    )
    return masked


def _start_live_run(params: dict) -> dict:
    _cleanup_run(st.session_state.get(_KEY_RUN))
    temporary = tempfile.TemporaryDirectory(prefix="trafficlens_output_")
    output_path = Path(temporary.name) / "trafficlens_composite.mp4"
    csv_path = Path(temporary.name) / "trafficlens_crossings.csv"
    state = {
        "stop_flag": [False],
        "updates": queue.Queue(maxsize=1),
        "active": True,
        "done": False,
        "error": None,
        "latest": None,
        "result": None,
        "video_bytes": None,
        "stage_video_bytes": None,
        "csv_bytes": None,
        "replay_temporary": None,
        "replay_frames": [],
        "replay_frame_numbers": [],
        "encoding": "mp4v",
        "history_error": None,
        "progress": (0, 0),
        "cache_key": params["cache_key"],
        "params": dict(params),
        "temporary": temporary,
        "started_at": time.perf_counter(),
        "encoded_mask_plates": bool(params.get("mask_plates", False)),
        "detector_seconds": 0.0,
        "detector_calls": 0,
        "detector_lock": threading.Lock(),
        "density_map": None,
        "density_reference_frame": None,
    }

    def frame_update(frame, panel_state) -> None:
        tracks = panel_state.get("tracks", ())
        if state["density_map"] is None:
            state["density_map"] = density_view.new_density_map(frame.shape)
        density_view.add_box_density(
            state["density_map"],
            frame.shape,
            (track["xyxy"] for track in tracks),
        )
        source_frame = panel_state.pop("source_frame", None)
        if source_frame is not None:
            state["density_reference_frame"] = live_panel.mask_plate_regions(
                source_frame, tracks, mask_plates=True
            )
        frame, scale = _downscale_live_frame(frame)
        if scale != 1.0:
            panel_state = dict(panel_state)
            panel_state["tracks"] = [
                {
                    **track,
                    "xyxy": tuple(float(value) * scale for value in track["xyxy"]),
                    "plate_xyxy": (
                        tuple(float(value) * scale for value in track["plate_xyxy"])
                        if track.get("plate_xyxy") is not None else None
                    ),
                }
                for track in panel_state.get("tracks", ())
            ]
        try:
            state["updates"].put_nowait((frame, panel_state))
        except queue.Full:
            try:
                state["updates"].get_nowait()
            except queue.Empty:
                pass
            state["updates"].put_nowait((frame, panel_state))

    def progress_update(done: int, total: int) -> None:
        state["progress"] = (done, total)

    def process() -> None:
        try:
            measured_detector = _MeasuredDetector(params["detector"], state)
            measured_rickshaw = (
                _MeasuredDetector(params["rickshaw_detector"], state)
                if params.get("rickshaw_detector") is not None else None
            )
            result = process_video_upload(
                params["path"],
                output_path,
                csv_path,
                measured_detector,
                params["line_start"],
                params["line_end"],
                start_s=params["start_s"],
                end_s=params["end_s"],
                frame_stride=params["frame_stride"],
                inbound_label=params["inbound_label"],
                outbound_label=params["outbound_label"],
                stop_flag=state["stop_flag"],
                progress_callback=progress_update,
                frame_callback=frame_update,
                source_note=params["source_note"],
                live_view=True,
                trail_length=params["trail_length"],
                trails_enabled=params["trails_enabled"],
                max_dimension=params["max_dimension"],
                rickshaw_detector=measured_rickshaw,
                quality_preset=params["quality_preset"],
                feed_limit=config.VIDEO_FEED_MAX_LIMIT,
                plate_reader=params.get("plate_reader"),
                plate_every_n_frames=params.get(
                    "plate_every_n_frames", config.PLATE_EVERY_N_FRAMES
                ),
                plate_max_readings_per_track=params.get(
                    "plate_max_readings_per_track",
                    config.PLATE_MAX_READINGS_PER_TRACK,
                ),
                selected_classes=params.get("selected_classes"),
                show_plate_boxes=params.get("show_plate_boxes", False),
                include_plate_text_in_exports=params.get(
                    "include_plate_text_in_exports", False
                ),
                burn_plates_into_video=params.get("burn_plates_into_video", False),
                mask_plates=params.get("mask_plates", False),
            )
            state["result"] = result
            state["video_bytes"] = output_path.read_bytes()
            state["csv_bytes"] = csv_path.read_bytes()
            state["encoding"] = getattr(result, "_encoding_used", "mp4v")
            state["stage_video_bytes"] = _stage_video_bytes(
                state["video_bytes"], result.width, result.fps
            )
            if state["stage_video_bytes"] is None:
                replay_temporary = tempfile.TemporaryDirectory(
                    prefix="trafficlens_replay_"
                )
                replay_folder = Path(replay_temporary.name) / "frames"
                replay_folder.mkdir()
                try:
                    replay_frames, replay_numbers = _create_replay_frames(
                        output_path, replay_folder, result.width
                    )
                except Exception:
                    replay_temporary.cleanup()
                    raise
                state["replay_temporary"] = replay_temporary
                state["replay_frames"] = replay_frames
                state["replay_frame_numbers"] = replay_numbers
            object.__setattr__(
                result, "_stage_video_bytes", state["stage_video_bytes"]
            )
            (
                state["history_run_id"],
                state["history_error"],
            ) = _record_video_history(result, params)
            state["history_recorded"] = True
        except Exception as error:
            state["error"] = f"{type(error).__name__}: {error}"
        finally:
            if state.get("error") and state.get("replay_temporary") is not None:
                state["replay_temporary"].cleanup()
                state["replay_temporary"] = None
            temporary.cleanup()
            source_temporary = params.get("source_temporary")
            if source_temporary is not None:
                source_temporary.cleanup()
            state["active"] = False
            state["done"] = True

    thread = threading.Thread(target=process, name="trafficlens-video", daemon=True)
    state["thread"] = thread
    st.session_state[_KEY_RUN] = state
    thread.start()
    return state


def _render_completed_result(run: dict, params: dict) -> None:
    result = run["result"]
    run["stage_video_bytes"] = (
        run.get("stage_video_bytes")
        or getattr(result, "_stage_video_bytes", None)
    )
    if run["stage_video_bytes"] is None:
        run["stage_video_bytes"] = _stage_video_bytes(
            run["video_bytes"], result.width, result.fps
        )
    if run["stage_video_bytes"] is None and not run.get("replay_frames"):
        replay_temporary = tempfile.TemporaryDirectory(
            prefix="trafficlens_replay_"
        )
        replay_folder = Path(replay_temporary.name) / "frames"
        replay_folder.mkdir()
        try:
            replay_temporary_video = replay_folder.parent / "processed.mp4"
            replay_temporary_video.write_bytes(run["video_bytes"])
            replay_frames, replay_numbers = _create_replay_frames(
                replay_temporary_video, replay_folder, result.width
            )
            replay_temporary_video.unlink(missing_ok=True)
        except Exception:
            replay_temporary.cleanup()
            raise
        run["replay_temporary"] = replay_temporary
        run["replay_frames"] = replay_frames
        run["replay_frame_numbers"] = replay_numbers
    if not run.get("history_recorded"):
        run["history_run_id"], run["history_error"] = _record_video_history(
            result, params
        )
        run["history_recorded"] = True
    if run.get("history_run_id"):
        try:
            check_run = history.get_check_run(run["history_run_id"], "video")
        except history.HistoryStoreError as error:
            st.warning(f"The video result could not be prepared for checking: {error}")
            check_run = None
        if check_run is not None:
            frame = run.get("density_reference_frame")
            st.session_state["check_latest_source"] = {
                "run_id": run["history_run_id"],
                "kind": "video",
                "input_filename": params["input_filename"],
                "media_sha256": params["content_hash"],
                "frame_bgr": frame.copy() if frame is not None else None,
                "start_s": check_run["start_s"],
                "model_results": check_run["model_results"],
                "detections": [],
                "rickshaw_mode": bool(params["rickshaw_mode"]),
            }
    run["csv_bytes"] = crossing_csv_with_source_note(
        run["csv_bytes"], params.get("source_note", result.source_note)
    )
    if result.timeline:
        run["display_fps"] = result.timeline[-1].get("measured_fps")
    tracking_state = result.timeline[-1] if result.timeline else None
    requested_frame = st.session_state.get(f"video_replay_{run['cache_key']}")
    if requested_frame is None and run.get("replay_frame_numbers"):
        replay_key = f"video_replay_index_{run['cache_key']}"
        replay_index = min(
            int(st.session_state.get(replay_key, len(run["replay_frame_numbers"]) - 1)),
            len(run["replay_frame_numbers"]) - 1,
        )
        requested_frame = run["replay_frame_numbers"][replay_index]
    if requested_frame is not None and result.timeline:
        tracking_state, _ = live_panel.timeline_state(
            result.timeline,
            result.feed_events,
            frame_number=int(requested_frame),
        )
    tracking_count = (
        int(tracking_state.get("vehicles_in_view", 0))
        if tracking_state is not None else 0
    )
    current_mask = bool(st.session_state.get("video_mask_plates", False))
    encoded_mask = bool(run.get(
        "encoded_mask_plates", params.get("mask_plates", False)
    ))
    mask_matches = (
        not params.get("plate_mode")
        or current_mask == encoded_mask
    )
    col_video, col_panel = st.columns([68, 32], gap="medium")
    show_density = bool(
        st.session_state.get("video_density_view", False)
        and run.get("density_map") is not None
        and run.get("density_reference_frame") is not None
    )
    if show_density:
        col_video.markdown(
            components.video_stage_marker(params.get("frame_ratio", "16:9")),
            unsafe_allow_html=True,
        )
        col_video.markdown(
            components.video_tracking_tag(tracking_count),
            unsafe_allow_html=True,
        )
        density_frame = density_view.density_overlay(
            run["density_reference_frame"], run["density_map"]
        )
        _render_stage_frame(
            col_video, density_frame, params.get("frame_ratio", "16:9"), tracking_count
        )
        col_video.caption(ui_copy.VIDEO_DENSITY_HELP)
        replay_index = len(run.get("replay_frames", ())) - 1
    elif mask_matches:
        if run["stage_video_bytes"] is not None:
            col_video.markdown(
                components.video_stage_marker(params.get("frame_ratio", "16:9")),
                unsafe_allow_html=True,
            )
            col_video.markdown(
                components.video_tracking_tag(tracking_count),
                unsafe_allow_html=True,
            )
            col_video.video(run["stage_video_bytes"])
            replay_index = len(run.get("replay_frames", ())) - 1
        elif run.get("replay_frames"):
            replay_frames = run["replay_frames"]
            replay_key = f"video_replay_index_{run['cache_key']}"
            replay_index = int(st.session_state.get(replay_key, len(replay_frames) - 1))
            if run.get("replay_playing"):
                replay_index = min(replay_index + 1, len(replay_frames) - 1)
                st.session_state[replay_key] = replay_index
                if replay_index >= len(replay_frames) - 1:
                    run["replay_playing"] = False
            col_video.markdown(
                components.video_stage_marker(params.get("frame_ratio", "16:9")),
                unsafe_allow_html=True,
            )
            _render_stage_rgb(
                col_video,
                _read_replay_stage(
                    replay_frames[replay_index],
                    params.get("frame_ratio", "16:9"),
                ),
                params.get("frame_ratio", "16:9"),
                tracking_count,
            )
            if col_video.button(
                "Pause" if run.get("replay_playing") else "Play",
                key=f"video_replay_toggle_{run['cache_key']}",
            ):
                run["replay_playing"] = not bool(run.get("replay_playing"))
            replay_index = col_video.slider(
                ui_copy.VIDEO_REPLAY_POSITION,
                min_value=0,
                max_value=len(replay_frames) - 1,
                value=replay_index,
                key=replay_key,
            )
        else:
            if run.get("latest") is not None:
                _render_stage_frame(
                    col_video,
                    run["latest"][0],
                    params.get("frame_ratio", "16:9"),
                    tracking_count,
                )
            else:
                _render_stage_frame(
                    col_video,
                    np.zeros((360, 640, 3), dtype=np.uint8),
                    params.get("frame_ratio", "16:9"),
                    tracking_count,
                )
            replay_index = 0
    else:
        latest = run.get("latest")
        if latest is not None:
            frame, snapshot = latest
            safe_frame = live_panel.mask_plate_regions(
                frame,
                snapshot.get("tracks", ()),
                mask_plates=current_mask,
            )
            _render_stage_frame(
                col_video,
                safe_frame,
                params.get("frame_ratio", "16:9"),
                int(snapshot.get("vehicles_in_view", 0)),
            )
        else:
            _render_stage_frame(
                col_video,
                np.zeros((360, 640, 3), dtype=np.uint8),
                params.get("frame_ratio", "16:9"),
                tracking_count,
            )
        col_video.caption(ui_copy.VIDEO_MASK_RENDER_HELP)

    selected_state = result.timeline[-1] if result.timeline else {
        "tally": live_panel.build_tally(
            result.crossings,
            rickshaw_enabled=params["rickshaw_mode"],
        ),
        "vehicles_in_view": 0,
        "elapsed_s": 0.0,
        "frame": 0,
    }
    if (
        result.timeline
        and run["stage_video_bytes"] is None
        and run.get("replay_frames")
    ):
        timeline_index = min(replay_index, len(result.timeline) - 1)
        selected_state, selected_feed = live_panel.timeline_state(
            result.timeline,
            result.feed_events,
            frame_number=int(result.timeline[timeline_index]["frame"]),
        )
        if selected_state is None:
            selected_state = result.timeline[timeline_index]
            selected_feed = list(result.feed_events)
    elif result.timeline:
        first_frame = int(result.timeline[0]["frame"])
        last_frame = int(result.timeline[-1]["frame"])
        selected_state = result.timeline[-1]
        selected_feed = list(result.feed_events)
        if run["stage_video_bytes"] is not None:
            replay_frame = st.slider(
                ui_copy.VIDEO_PANEL_TIME,
                min_value=first_frame,
                max_value=max(first_frame, last_frame),
                value=last_frame,
                key=f"video_replay_{run['cache_key']}",
            )
            selected_state, selected_feed = live_panel.timeline_state(
                result.timeline,
                result.feed_events,
                frame_number=replay_frame,
            )
            if selected_state is None:
                selected_state = result.timeline[0]
    else:
        selected_feed = list(result.feed_events)
    if selected_state is not None:
        run["display_fps"] = selected_state.get("measured_fps")

    with col_panel:
        col_panel.markdown(
            '<span class="tl-video-panel-marker"></span>',
            unsafe_allow_html=True,
        )
        _render_traffic_panel(
            selected_state.get("tally", {}),
            int(selected_state.get("vehicles_in_view", 0)),
            float(selected_state.get("elapsed_s", 0)),
            selected_feed,
            rickshaw_mode=params["rickshaw_mode"],
            key_scope=f"completed_{run['cache_key']}",
            plate_enabled=bool(params.get("plate_mode")),
            mask_plates=bool(st.session_state.get("video_mask_plates", False)),
            plates_read=int(selected_state.get("plates_read", 0)),
            vehicles_crossed=int(selected_state.get("vehicles_crossed", 0)),
        )

    summary = {
        "input_filename": params.get("input_filename", ""),
        "content_sha256": params.get("content_hash", ""),
        "source_note": params.get("source_note", result.source_note),
        "partial": bool(result.partial),
        "frames_processed": result.frames_processed,
        "clip_fps": result.fps,
        "measured_processing_fps": (
            float(result.timeline[-1]["measured_fps"]) if result.timeline else None
        ),
        "model": result.model,
        "quality_preset": result.quality_preset,
        "inbound": result.inbound,
        "outbound": result.outbound,
        "inbound_by_class": result.inbound_by_class,
        "outbound_by_class": result.outbound_by_class,
        "track_count": result.track_count,
        "fragment_count": result.fragment_count,
        "crossings": [
            plates.sanitize_plate_event(
                crossing,
                include_plate_text=bool(
                    params.get("include_plate_text_in_exports", False)
                ),
            )
            for crossing in result.crossings
        ],
        "note": (
            "Plate text can be unavailable."
        ),
    }
    if params.get("plate_mode"):
        summary["plates_read"] = result.plates_read
        summary["plates_not_legible"] = result.plates_not_legible
    with st.expander(ui_copy.VIDEO_DOWNLOADS_LABEL):
        st.download_button(
            ui_copy.VIDEO_DOWNLOAD_FALLBACK
            if run["encoding"] != "h264" else ui_copy.VIDEO_DOWNLOAD_RESULT,
            run["video_bytes"],
            file_name="trafficlens_composite.mp4",
            mime="video/mp4",
            key=f"video_download_{run['cache_key']}",
            disabled=not mask_matches,
        )
        st.download_button(
            ui_copy.VIDEO_DOWNLOAD_CSV,
            run["csv_bytes"],
            file_name="trafficlens_crossings.csv",
            mime="text/csv",
            key=f"csv_download_{run['cache_key']}",
        )
        st.download_button(
            ui_copy.VIDEO_DOWNLOAD_SUMMARY,
            json.dumps(summary, indent=2).encode("utf-8"),
            file_name="trafficlens_summary.json",
            mime="application/json",
            key=f"summary_download_{run['cache_key']}",
        )


@st.fragment(run_every=0.1)
def _render_live_fragment() -> None:
    prepared = st.session_state.get(_KEY_PREPARED)
    active_run = st.session_state.get(_KEY_RUN)
    params = st.session_state.get(_KEY_PARAMS, {})
    mask_plates = bool(st.session_state.get("video_mask_plates", False))
    panel_scope = (
        f"completed_{active_run.get('cache_key', 'run')[:12]}"
        if active_run and active_run.get("done") else "video_live"
    )
    if not active_run:
        left, right = st.columns([68, 32], gap="medium")
        if prepared and params:
            frame = _first_readable_frame(prepared["path"])
            if frame is not None:
                overlay = draw_line_on_frame(
                    frame,
                    params["line_start"],
                    params["line_end"],
                    params["inbound_label"],
                    params["outbound_label"],
                )
                _render_stage_frame(
                    left,
                    _downscale_live_frame(overlay)[0],
                    params.get("frame_ratio", "16:9"),
                    0,
                )
        else:
            _render_stage_frame(
                left,
                np.zeros((360, 640, 3), dtype=np.uint8),
                params.get("frame_ratio", "16:9"),
                0,
            )
        right.markdown(
            '<span class="tl-video-panel-marker"></span>',
            unsafe_allow_html=True,
        )
        with right, st.container(key=f"{panel_scope}_panel"):
            _render_traffic_panel(
                live_panel.empty_tally(),
                0,
                0.0,
                [],
                rickshaw_mode=bool(params.get("rickshaw_mode")),
                key_scope="idle",
                plate_enabled=bool(params.get("plate_mode")),
                mask_plates=mask_plates,
            )
        return
    updates = active_run.get("updates")
    if updates is not None:
        while True:
            try:
                active_run["latest"] = updates.get_nowait()
            except queue.Empty:
                break

    if active_run.get("error"):
        st.error(f"Video processing failed: {active_run['error']}")
        return
    if active_run.get("active"):
        progress, total = active_run.get("progress", (0, 0))
        st.progress(
            min(progress / max(total, 1), 1.0),
            text=ui_copy.VIDEO_LOADING,
        )
        update = active_run.get("latest")
        if update is not None:
            frame, snapshot = update
            active_run["display_fps"] = snapshot.get("measured_fps")
            left, right = st.columns([68, 32], gap="medium")
            frame = live_panel.mask_plate_regions(
                frame,
                snapshot.get("tracks", ()),
                mask_plates=mask_plates,
            )
            _render_stage_frame(
                left,
                frame,
                params.get("frame_ratio", "16:9"),
                int(snapshot.get("vehicles_in_view", 0)),
            )
            right.markdown(
                '<span class="tl-video-panel-marker"></span>',
                unsafe_allow_html=True,
            )
            with right, st.container(key=f"{panel_scope}_panel"):
                _render_traffic_panel(
                    snapshot["tally"],
                    int(snapshot["vehicles_in_view"]),
                    float(snapshot["elapsed_s"]),
                    snapshot["feed"],
                    rickshaw_mode=bool(
                        st.session_state.get(_KEY_PARAMS, {}).get("rickshaw_mode")
                    ),
                    key_scope="live",
                    plate_enabled=bool(
                        params.get("plate_mode")
                    ),
                    mask_plates=mask_plates,
                    plates_read=int(snapshot.get("plates_read", 0)),
                    vehicles_crossed=int(snapshot.get("vehicles_crossed", 0)),
                )
        else:
            st.caption(ui_copy.VIDEO_WAITING)
        return

    if active_run.get("done") and active_run.get("result") is not None:
        cache = st.session_state.setdefault(_KEY_CACHE, {})
        cache[active_run["cache_key"]] = (
            active_run["result"],
            active_run["video_bytes"],
            active_run["csv_bytes"],
            active_run.get("density_map"),
            active_run.get("density_reference_frame"),
        )
        _render_completed_result(
            active_run, active_run.get(
                "params", st.session_state.get(_KEY_PARAMS, {})
            )
        )


def _render_live_view() -> None:
        header_slot = st.empty()
        with header_slot.container():
            _render_video_header()
        st.caption(ui_copy.VIDEO_EMPTY)
        generation = int(st.session_state.get("video_upload_generation", 0))
        with st.container(border=True):
            source_col, sample_col = st.columns([1.2, 1])
            uploaded = source_col.file_uploader(
                ui_copy.VIDEO_UPLOAD_LABEL,
                type=_VIDEO_EXTS,
                key=f"video_upload_{generation}",
                help=ui_copy.VIDEO_SOURCE_HELP,
            )
            clips = list_sample_clips()
            clip_options = [ui_copy.VIDEO_EMPTY_SAMPLE] + [
                clip["filename"] for clip in clips
            ]
            chosen_clip = sample_col.selectbox(
                ui_copy.VIDEO_SAMPLE_CHOICE,
                clip_options,
                key=f"video_sample_select_{generation}",
            )
        stage_slot = st.empty()

        prepared = None
        selected_clip = None
        if uploaded is not None:
            try:
                prepared = _prepare_uploaded_source(uploaded)
            except (OSError, VideoProcessingError) as error:
                st.error(str(error))
                return
        elif chosen_clip != ui_copy.VIDEO_EMPTY_SAMPLE:
            selected_clip = next(
                clip for clip in clips if clip["filename"] == chosen_clip
            )
            try:
                verify_video_provenance(selected_clip["filename"])
                prepared = _set_sample_source(selected_clip)
            except (OSError, VideoProcessingError) as error:
                st.error(str(error))
                return
            st.caption(
                ui_copy.VIDEO_SAMPLE_ATTRIBUTION.format(
                    author=selected_clip["author"],
                    licence=selected_clip["licence_text"],
                    source=selected_clip["source_url"],
                )
            )
        elif st.session_state.get(_KEY_PREPARED):
            prepared = st.session_state[_KEY_PREPARED]

        params: dict = {}
        if prepared is not None:
            if not prepared["sample"]:
                source_note = st.text_input(
                    ui_copy.VIDEO_SOURCE_NOTE_LABEL,
                    key=f"video_source_note_{prepared['content_hash'][:10]}",
                    max_chars=500,
                )
            else:
                source_note = prepared["source_note"]
            frame = (
                _first_readable_frame(prepared["path"])
                if prepared["path"].is_file()
                else None
            )
            if frame is None:
                completed_run = st.session_state.get(_KEY_RUN)
                if not (
                    completed_run
                    and completed_run.get("done")
                    and completed_run.get("params", {}).get("content_hash")
                    == prepared["content_hash"]
                ):
                    st.error(f"Could not read the first frame of '{prepared['name']}'.")
                    return

            prefix = prepared["content_hash"][:10]
            with st.container(border=True):
                line_start, line_end, inbound_label, outbound_label = _line_controls(
                    prepared["meta"]["width"],
                    prepared["meta"]["height"],
                    key_prefix=f"video_{prefix}",
                )
                quality = st.selectbox(
                    ui_copy.VIDEO_QUALITY_LABEL,
                    list(QUALITY_PRESETS),
                    index=list(QUALITY_PRESETS).index("Balanced"),
                    key=f"video_quality_{prefix}",
                )
                max_dimension, preset_stride = QUALITY_PRESETS[quality]
                duration = max(float(prepared["meta"]["duration_s"] or 0), 0.1)
                frame_ratio = st.session_state.get(
                    f"video_frame_ratio_{prefix}", "16:9"
                )
                option_values: dict[str, object] = {}
                with st.expander(
                    ui_copy.VIDEO_OPTIONS_LABEL,
                    expanded=bool(st.session_state.get("video_options_expanded", False)),
                ):
                    frame_ratio = st.selectbox(
                        ui_copy.VIDEO_RATIO_LABEL,
                        ui_copy.VIDEO_FRAME_RATIO_OPTIONS,
                        index=0,
                        help=ui_copy.VIDEO_RATIO_HELP,
                        key=f"video_frame_ratio_{prefix}",
                    )
                    st.session_state["video_frame_ratio"] = frame_ratio
                    st.toggle(
                        ui_copy.IMAGE_DENSITY_VIEW,
                        key="video_density_view",
                        help=ui_copy.VIDEO_DENSITY_HELP,
                    )
                    categories = ["car", "bus", "truck", "motorcycle", "other"]
                    rickshaw_available = _rickshaw_weights_available()
                    if rickshaw_available:
                        categories.insert(4, "rickshaw")
                    option_values["selected_classes"] = tuple(st.multiselect(
                        ui_copy.VIDEO_CLASSES_LABEL,
                        categories,
                        default=categories,
                        key=f"video_classes_{prefix}",
                    ))
                    option_values["rickshaw_mode"] = st.toggle(
                        ui_copy.VIDEO_RICKSHAW_MODE_LABEL,
                        value=rickshaw_available,
                        disabled=not rickshaw_available,
                        key=f"video_rickshaw_{prefix}",
                        help=ui_copy.VIDEO_RICKSHAW_MODE_HELP,
                    )
                    plate_available = _plate_models_available()
                    plate_key = f"video_plate_mode_{prefix}"
                    option_values["plate_mode"] = st.toggle(
                        ui_copy.VIDEO_PLATE_MODE_LABEL,
                        value=plate_available,
                        key=plate_key,
                        help=ui_copy.VIDEO_PLATE_TOGGLE_HELP,
                    )
                    option_values["show_plate_boxes"] = st.toggle(
                        ui_copy.VIDEO_PLATE_BOXES_LABEL,
                        value=False,
                        key=f"video_plate_boxes_{prefix}",
                    )
                    option_values["mask_plates"] = bool(
                        st.session_state.get("video_mask_plates", False)
                    )
                    option_values["trails_enabled"] = st.toggle(
                        ui_copy.VIDEO_TRAILS_LABEL,
                        value=True,
                        key=f"video_trails_{prefix}",
                    )
                    option_values["trail_length"] = int(st.slider(
                        ui_copy.VIDEO_TRAIL_LENGTH_LABEL,
                        min_value=1,
                        max_value=60,
                        value=12,
                        disabled=not option_values["trails_enabled"],
                        key=f"video_trail_length_{prefix}",
                    ))
                    option_values["include_plate_text_in_exports"] = st.checkbox(
                        ui_copy.VIDEO_INCLUDE_PLATE_TEXT_LABEL,
                        value=False,
                        disabled=not option_values["plate_mode"],
                        key=f"video_include_plate_text_{prefix}",
                    )
                    option_values["burn_plates_into_video"] = st.checkbox(
                        ui_copy.VIDEO_BURN_PLATES_LABEL,
                        value=False,
                        disabled=not option_values["plate_mode"],
                        key=f"video_burn_plates_{prefix}",
                    )
                    allow_longer = st.checkbox(
                        ui_copy.VIDEO_ALLOW_LONGER_LABEL.format(
                            seconds=f"{config.VIDEO_DEFAULT_MAX_SECONDS:.0f}"
                        ),
                        key=f"video_longer_{prefix}",
                    )
                    end_limit = duration if allow_longer else min(
                        duration, config.VIDEO_DEFAULT_MAX_SECONDS
                    )
                    start_col, end_col = st.columns(2)
                    start_s = float(start_col.number_input(
                        ui_copy.VIDEO_START_SECONDS_LABEL,
                        min_value=0.0,
                        max_value=float(end_limit),
                        value=0.0,
                        step=1.0,
                        key=f"video_start_{prefix}",
                    ))
                    end_key = f"video_end_{prefix}"
                    if end_key in st.session_state and st.session_state[end_key] < start_s:
                        st.session_state[end_key] = start_s
                    end_s = float(end_col.number_input(
                        ui_copy.VIDEO_END_SECONDS_LABEL,
                        min_value=start_s,
                        max_value=float(end_limit),
                        value=float(end_limit),
                        step=1.0,
                        key=end_key,
                    ))
                    stride_key = f"video_stride_{prefix}"
                    preset_key = f"{stride_key}_preset"
                    if st.session_state.get(preset_key) != quality:
                        st.session_state[stride_key] = preset_stride
                        st.session_state[preset_key] = quality
                    frame_stride = int(st.slider(
                        ui_copy.VIDEO_STRIDE_LABEL,
                        min_value=1,
                        max_value=10,
                        value=preset_stride,
                        key=stride_key,
                        help=ui_copy.VIDEO_STRIDE_HELP,
                    ))

                if option_values["plate_mode"]:
                    pass
                try:
                    plate_formats = (
                        plates.load_plate_formats()
                        if option_values["plate_mode"] else ()
                    )
                except plates.PlateFormatError as error:
                    st.error(str(error))
                    plate_formats = ()
                    option_values["plate_mode"] = False

                mask_plates = bool(st.session_state.get("video_mask_plates", False))
                params = {
                    "path": prepared["path"],
                    "input_filename": prepared["name"],
                    "content_hash": prepared["content_hash"],
                    "source_note": source_note,
                    "line_start": line_start,
                    "line_end": line_end,
                    "inbound_label": inbound_label,
                    "outbound_label": outbound_label,
                    "start_s": start_s,
                    "end_s": end_s,
                    "frame_stride": frame_stride,
                    "quality_preset": quality,
                    "frame_ratio": frame_ratio,
                    "max_dimension": max_dimension,
                    "trail_length": option_values["trail_length"],
                    "trails_enabled": option_values["trails_enabled"],
                    "rickshaw_mode": option_values["rickshaw_mode"],
                    "plate_mode": option_values["plate_mode"],
                    "plate_formats": plate_formats,
                    "plate_every_n_frames": config.PLATE_EVERY_N_FRAMES,
                    "plate_max_readings_per_track": config.PLATE_MAX_READINGS_PER_TRACK,
                    "selected_classes": option_values["selected_classes"],
                    "show_plate_boxes": option_values["show_plate_boxes"],
                    "include_plate_text_in_exports": option_values[
                        "include_plate_text_in_exports"
                    ],
                    "burn_plates_into_video": option_values["burn_plates_into_video"],
                    "mask_plates": mask_plates,
                }
                try:
                    params["cache_key"] = _cache_key(
                        prepared["content_hash"],
                        line_start,
                        line_end,
                        start_s,
                        end_s,
                        frame_stride,
                        inbound_label,
                        outbound_label,
                        quality,
                        max_dimension,
                        int(option_values["trail_length"]),
                        bool(option_values["trails_enabled"]),
                        bool(option_values["rickshaw_mode"]),
                        plate_mode=bool(option_values["plate_mode"]),
                        selected_classes=tuple(option_values["selected_classes"]),
                        show_plate_boxes=bool(option_values["show_plate_boxes"]),
                        include_plate_text_in_exports=bool(
                            option_values["include_plate_text_in_exports"]
                        ),
                        burn_plates_into_video=bool(
                            option_values["burn_plates_into_video"]
                        ),
                        mask_plates=mask_plates,
                        source_note=source_note,
                        frame_ratio=frame_ratio,
                    )
                    st.session_state[_KEY_PARAMS] = params
                except VideoProcessingError as error:
                    st.error(str(error))
                    params = {}

        active_run = st.session_state.get(_KEY_RUN)
        control_cols = st.columns([1.0, 0.8, 0.8, 1.0, 1.3, 0.9, 0.7])
        control_cols[0].markdown(
            '<span class="tl-video-controls-marker"></span>',
            unsafe_allow_html=True,
        )
        start_clicked = control_cols[0].button(
                ui_copy.VIDEO_START,
                type="primary",
                disabled=not bool(params) or bool(active_run and active_run.get("active")),
                key="video_live_start",
            )
        stop_clicked = control_cols[1].button(
                ui_copy.VIDEO_STOP,
                disabled=not bool(active_run and active_run.get("active")),
                key="video_live_stop",
            )
        clear_clicked = control_cols[2].button(
            ui_copy.VIDEO_CLEAR,
            key="video_live_clear",
        )
        current_mask = bool(st.session_state.get("video_mask_plates", False))
        snapshot_bytes = _snapshot_png(
            active_run,
            prepared,
            params,
            mask_plates=current_mask,
        )
        control_cols[3].download_button(
            ui_copy.VIDEO_SNAPSHOT_LABEL,
            snapshot_bytes if snapshot_bytes is not None else b"",
            file_name=ui_copy.VIDEO_SNAPSHOT_FILE,
            mime=ui_copy.VIDEO_SNAPSHOT_MIME,
            key="video_snapshot_download",
            disabled=snapshot_bytes is None,
            help=ui_copy.VIDEO_SNAPSHOT_HELP,
        )
        if "video_mask_plates" not in st.session_state:
            st.session_state["video_mask_plates"] = False
        control_cols[4].checkbox(
            ui_copy.VIDEO_MASK_LABEL,
            key="video_mask_plates",
            disabled=not bool(params.get("plate_mode")),
            help=ui_copy.VIDEO_MASK_HELP,
        )
        options_clicked = control_cols[5].button(
            ui_copy.VIDEO_OPTIONS_LABEL,
            key="video_options_toggle",
        )
        about_clicked = control_cols[6].button(
            ui_copy.ABOUT_LINK,
            key="video_about",
        )
        if options_clicked:
            st.session_state["video_options_expanded"] = not bool(
                st.session_state.get("video_options_expanded", False)
            )
            st.rerun()
        if about_clicked:
            components.video_about_dialog()
        if clear_clicked:
            _release_prepared_source()
            st.session_state["video_upload_generation"] = generation + 1
            st.session_state.pop("video_live_params", None)
            st.rerun()
        if stop_clicked and active_run and active_run.get("active"):
            active_run["stop_flag"][0] = True
        if start_clicked and prepared and params:
            try:
                run_params = dict(params)
                run_params["source_temporary"] = prepared.get("temporary")
                cached = st.session_state.setdefault(
                    _KEY_CACHE, {}
                ).get(run_params["cache_key"])
                if cached is None and not Path(run_params["path"]).is_file():
                    prepared = _prepare_uploaded_source(uploaded, force_reload=True)
                    run_params["path"] = prepared["path"]
                    run_params["source_temporary"] = prepared.get("temporary")
                run_params["detector"] = _get_video_detector()
                run_params["rickshaw_detector"] = (
                    _get_rickshaw_detector() if run_params["rickshaw_mode"] else None
                )
                if run_params["plate_mode"]:
                    run_params["plate_reader"] = _get_plate_reader()
                if cached is not None:
                    st.session_state[_KEY_RUN] = {
                        "active": False,
                        "done": True,
                        "error": None,
                        "result": cached[0],
                        "video_bytes": cached[1],
                        "csv_bytes": cached[2],
                        "encoding": getattr(cached[0], "_encoding_used", "mp4v"),
                        "cache_key": run_params["cache_key"],
                        "params": run_params,
                        "temporary": None,
                        "encoded_mask_plates": bool(run_params.get("mask_plates")),
                        "density_map": cached[3] if len(cached) > 3 else None,
                        "density_reference_frame": (
                            cached[4] if len(cached) > 4 else None
                        ),
                    }
                else:
                    _start_live_run(run_params)
            except Exception as error:
                st.error(ui_copy.VIDEO_START_ERROR.format(error=error))

        with stage_slot.container():
            _render_live_fragment()
        current_run = st.session_state.get(_KEY_RUN)
        if (
            current_run
            and current_run.get("done")
            and current_run.get("result") is not None
            and prepared is not None
        ):
            render_key = f"presentation_{current_run.get('cache_key', 'run')[:12]}"
            if st.button(ui_copy.VIDEO_RENDER_PRESENTATION, key=render_key):
                run_params = current_run.get("params", params)
                try:
                    detector = run_params.get("detector") or _get_video_detector()
                    rickshaw_detector = (
                        run_params.get("rickshaw_detector")
                        or (
                            _get_rickshaw_detector()
                            if run_params.get("rickshaw_mode") else None
                        )
                    )
                    plate_reader = (
                        (run_params.get("plate_reader") or _get_plate_reader())
                        if run_params.get("plate_mode") else None
                    )
                    reopened_upload = False
                    if not Path(prepared["path"]).is_file():
                        if uploaded is None or prepared.get("sample"):
                            raise VideoProcessingError(
                                "The video source is unavailable. Re-select the upload "
                                "or sample clip before rendering."
                            )
                        prepared = _prepare_uploaded_source(
                            uploaded, force_reload=True
                        )
                        reopened_upload = True
                    with tempfile.TemporaryDirectory(
                        prefix="trafficlens_presentation_"
                    ) as temporary:
                        output_path = Path(temporary) / "presentation.mp4"
                        crossings_path = Path(temporary) / "crossings.csv"
                        total_frames = max(
                            1,
                            int(
                                (run_params["end_s"] - run_params["start_s"])
                                * prepared["meta"]["fps"]
                            ),
                        )
                        progress = st.progress(0.0, text=ui_copy.VIDEO_RENDERING)
                        rendered = process_video_upload(
                            prepared["path"],
                            output_path,
                            crossings_path,
                            detector,
                            run_params["line_start"],
                            run_params["line_end"],
                            start_s=run_params["start_s"],
                            end_s=run_params["end_s"],
                            frame_stride=1,
                            inbound_label=run_params["inbound_label"],
                            outbound_label=run_params["outbound_label"],
                            source_note=run_params["source_note"],
                            live_view=True,
                            trail_length=int(run_params["trail_length"]),
                            trails_enabled=bool(run_params["trails_enabled"]),
                            max_dimension=None,
                            rickshaw_detector=rickshaw_detector,
                            quality_preset="Full",
                            plate_reader=plate_reader,
                            selected_classes=run_params["selected_classes"],
                            show_plate_boxes=bool(run_params["show_plate_boxes"]),
                            include_plate_text_in_exports=False,
                            burn_plates_into_video=bool(
                                run_params["burn_plates_into_video"]
                            ),
                            mask_plates=bool(
                                st.session_state.get("video_mask_plates", False)
                            ),
                            progress_callback=lambda done, _total: progress.progress(
                                min(done / total_frames, 1.0),
                                text=ui_copy.VIDEO_RENDERED_PROGRESS.format(done=done),
                            ),
                        )
                        current_run["presentation_bytes"] = output_path.read_bytes()
                        current_run["presentation_encoding"] = getattr(
                            rendered, "_encoding_used", "mp4v"
                        )
                        current_run["video_bytes"] = current_run["presentation_bytes"]
                        current_run["encoding"] = current_run["presentation_encoding"]
                        current_run["stage_video_bytes"] = _stage_video_bytes(
                            current_run["presentation_bytes"],
                            current_run["result"].width,
                            current_run["result"].fps,
                        )
                        object.__setattr__(
                            current_run["result"],
                            "_stage_video_bytes",
                            current_run["stage_video_bytes"],
                        )
                        old_replay = current_run.get("replay_temporary")
                        if old_replay is not None:
                            old_replay.cleanup()
                        current_run["replay_temporary"] = None
                        current_run["replay_frames"] = []
                        current_run["replay_frame_numbers"] = []
                        if current_run["stage_video_bytes"] is None:
                            replay_temporary = tempfile.TemporaryDirectory(
                                prefix="trafficlens_replay_"
                            )
                            replay_folder = Path(replay_temporary.name) / "frames"
                            replay_folder.mkdir()
                            try:
                                replay_frames, replay_numbers = _create_replay_frames(
                                    output_path,
                                    replay_folder,
                                    current_run["result"].width,
                                )
                            except Exception:
                                replay_temporary.cleanup()
                                raise
                            current_run["replay_temporary"] = replay_temporary
                            current_run["replay_frames"] = replay_frames
                            current_run["replay_frame_numbers"] = replay_numbers
                        current_run["encoded_mask_plates"] = bool(
                            st.session_state.get("video_mask_plates", False)
                        )
                        progress.empty()
                except (OSError, VideoProcessingError, ValueError) as error:
                    st.error(f"Presentation video could not be rendered: {error}")
                finally:
                    if "reopened_upload" in locals() and reopened_upload:
                        prepared["temporary"].cleanup()
                        prepared["temporary"] = None
            if current_run.get("presentation_bytes"):
                st.download_button(
                    "Download presentation video",
                    current_run["presentation_bytes"],
                    file_name="trafficlens_presentation.mp4",
                    mime="video/mp4",
                    key=f"presentation_download_{render_key}",
                )
