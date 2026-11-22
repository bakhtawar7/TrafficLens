"""Video tab: upload, validate, preview, count, and download.

Provenance is NOT required for uploaded files; the user accepts responsibility
via the notice shown in the uploader.  Provenance IS still required for sample
clips stored in data/samples/video/.

No result bytes are stored in the history database; only the filename, content
hash, and optional source note are recorded.
"""
from __future__ import annotations

import hashlib
import json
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
    load_pipeline_model_key,
    list_sample_clips,
    process_video,
    process_video_upload,
    rickshaw_model_is_enabled,
    sample_frame_detections,
    validate_video_file,
    verify_video_provenance,
)

from . import components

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
        .encode()
    ).hexdigest()


def _first_readable_frame(path: Path) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def _render_preview(frame: np.ndarray, line_start, line_end, inbound_label, outbound_label) -> None:
    overlay = draw_line_on_frame(frame, line_start, line_end, inbound_label, outbound_label)
    st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption="First frame with counting line", width="stretch")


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

    enc_note = (
        "Annotated video encoded as H.264 MP4 (browser-playable)."
        if encoding_used == "h264"
        else "ffmpeg not available — annotated video encoded as mp4v. "
             "It may not play in all browsers; use the download button. "
             "To get H.264: install ffmpeg and reprocess."
    )
    st.caption(enc_note)

    st.video(video_bytes)

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "Download annotated video",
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


def _record_video_history(result, params: dict) -> str | None:
    try:
        history.record_video_run(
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
            }
        )
    except (history.HistoryStoreError, KeyError, TypeError, ValueError) as error:
        return str(error)
    return None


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
    st.markdown("**Counting line**")
    st.caption(
        "Place the line so vehicles cross it perpendicularly. "
        "'Inbound' is movement from the negative to the positive side of the directed "
        "line (start → end); reversing the endpoints swaps the labels."
    )

    preset = st.selectbox(
        "Quick preset",
        ["Custom", "Horizontal mid-frame", "Vertical mid-frame"],
        key=f"{key_prefix}_line_preset",
        help="Choose a preset to fill in the coordinates, then adjust as needed.",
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
    x1 = int(c1.number_input("Start X", 0, width - 1, default_x1, key=f"{key_prefix}_x1"))
    y1 = int(c2.number_input("Start Y", 0, height - 1, default_y1, key=f"{key_prefix}_y1"))
    x2 = int(c3.number_input("End X", 0, width - 1, default_x2, key=f"{key_prefix}_x2"))
    y2 = int(c4.number_input("End Y", 0, height - 1, default_y2, key=f"{key_prefix}_y2"))

    d1, d2 = st.columns(2)
    inbound_label = d1.text_input(
        "Name for inbound direction",
        value="Inbound",
        key=f"{key_prefix}_inbound_label",
        help="Movement from the start-side to the end-side of the line.",
    )
    outbound_label = d2.text_input(
        "Name for outbound direction",
        value="Outbound",
        key=f"{key_prefix}_outbound_label",
    )
    return (x1, y1), (x2, y2), inbound_label or "Inbound", outbound_label or "Outbound"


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
            "No vehicles detected on any sample frame. "
            "These models are trained on street-level footage; "
            "top-down or aerial views, very dark scenes, or heavily occluded traffic "
            "may produce zero detections. You can still proceed."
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
    run["csv_bytes"] = None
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
    header_title, header_mask = st.columns([0.66, 0.34])
    header_title.markdown("### Vehicles passed")
    if "video_mask_plates" not in st.session_state:
        st.session_state["video_mask_plates"] = False
    masked = bool(header_mask.toggle(
        "Mask plates",
        value=mask_plates,
        key="video_mask_plates",
        disabled=not plate_enabled,
        help="Masks displayed plate crops and text. This setting also controls a presentation render.",
    ))
    total_in = sum(int(values.get("inbound", 0)) for values in tally.values())
    total_out = sum(int(values.get("outbound", 0)) for values in tally.values())
    total = total_in + total_out

    st.markdown(
        f'<div class="tl-live-total">{total}</div>',
        unsafe_allow_html=True,
    )
    split_in, split_out = st.columns(2)
    split_in.metric("Inbound", total_in)
    split_out.metric("Outbound", total_out)
    st.caption(f"{vehicles_in_view} in view · {elapsed_s:.1f}s elapsed")
    if plate_enabled:
        st.caption(
            f"{plates_read} readable plates · {vehicles_crossed} crossings"
        )

    st.markdown("**Counts by type**")
    category_order = ["car", "bus", "truck", "motorcycle"]
    if rickshaw_mode:
        category_order.append("rickshaw")
    category_order.append("other")
    count_columns = st.columns(3)
    for index, category in enumerate(category_order):
        values = tally.get(category, {"total": 0, "inbound": 0, "outbound": 0})
        with count_columns[index % len(count_columns)]:
            components.class_count_card(
                category,
                int(values.get("total", 0)),
                f"In {int(values.get('inbound', 0))} · "
                f"out {int(values.get('outbound', 0))}",
            )

    latest = live_panel.latest_event(events)
    st.markdown("**Latest vehicle to cross**")
    with components.latest_vehicle_card():
        if latest is None:
            st.caption("The latest crossing will appear here.")
        else:
            vehicle_col, info_col = st.columns([0.34, 0.66])
            thumbnail = latest.get("thumbnail")
            if isinstance(thumbnail, np.ndarray):
                vehicle_col.image(cv2.cvtColor(thumbnail, cv2.COLOR_BGR2RGB), width=112)
            else:
                vehicle_col.caption("No clear vehicle crop")
            info_col.markdown(
                f"**{str(latest.get('class', 'other')).title()} · "
                f"#{int(latest.get('track_id', -1))}**"
            )
            info_col.caption(
                f"{float(latest.get('time_s', 0)):.2f}s · "
                f"{str(latest.get('direction', '')).title()}"
            )
            if plate_enabled:
                result = latest.get("plate")
                plate_status = str(
                    getattr(result, "status", latest.get("plate_status", "reading"))
                )
                cause = str(
                    getattr(result, "cause", None)
                    or latest.get("plate_cause")
                    or plates.NOT_DETECTED
                )
                if plate_status == "read":
                    components.status_chip("Read", "read")
                elif plate_status == "reading":
                    components.status_chip("Reading", "reading")
                else:
                    components.status_chip(
                        f"Not legible · {cause.replace('_', ' ')}",
                        "not-legible",
                    )
                zoomed = latest.get("plate_zoom_image")
                if isinstance(zoomed, np.ndarray):
                    shown_crop = (
                        cv2.GaussianBlur(zoomed, (9, 9), 0)
                        if masked else zoomed
                    )
                    low_resolution = bool(latest.get("plate_low_resolution", False))
                    pixel_note = f"{int(latest.get('plate_original_width_px', 0))} px"
                    if low_resolution:
                        pixel_note += " · low resolution"
                    components.plate_crop_box(
                        cv2.cvtColor(shown_crop, cv2.COLOR_BGR2RGB),
                        pixel_note,
                        width=260,
                    )
                result_text = getattr(result, "text", None) or latest.get("plate_text")
                if plate_status == "read" and isinstance(result_text, str):
                    shown_text = plates.mask_plate(result_text) if masked else result_text
                    components.plate_text(shown_text)
                    st.caption(
                        f"Combined confidence {float(getattr(result, 'combined_confidence', 0.0)):.2f}"
                    )
            else:
                st.caption("Plate reading is off.")

    st.markdown("**Recent crossings**")
    categories = category_order
    filter_options = ["All", *(name.title() for name in categories)]
    chosen_filter = st.selectbox(
        "Filter recent crossings",
        filter_options,
        key=f"{key_scope}_feed_filter",
    )
    limit_key = f"{key_scope}_feed_limit"
    if limit_key not in st.session_state:
        st.session_state[limit_key] = 8
    limit = min(int(st.session_state[limit_key]), config.VIDEO_FEED_MAX_LIMIT)
    filtered = live_panel.feed_items(
        events,
        category=None if chosen_filter == "All" else chosen_filter.casefold(),
        limit=limit + 1,
    )
    latest_filtered = live_panel.latest_event(filtered)
    recent = [
        item for item in filtered
        if item is not latest_filtered
    ][:limit]
    with st.container(height=245, border=True):
        if not recent:
            st.caption("Previous crossings will appear here.")
        for event in recent:
            with st.container(border=True):
                thumb_col, detail_col = st.columns([0.27, 0.73])
                thumbnail = event.get("thumbnail")
                if isinstance(thumbnail, np.ndarray):
                    thumb_col.image(cv2.cvtColor(thumbnail, cv2.COLOR_BGR2RGB), width=72)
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
                            cv2.cvtColor(shown_small, cv2.COLOR_BGR2RGB), width=86
                        )
                    result = event.get("plate")
                    status = str(getattr(result, "status", event.get("plate_status", "reading")))
                    text = getattr(result, "text", None) or event.get("plate_text")
                    if status == "read" and isinstance(text, str):
                        detail_col.caption(
                            plates.mask_plate(text) if masked else text
                        )
                    elif status == "reading":
                        detail_col.caption("Reading")
                    else:
                        cause = str(
                            getattr(result, "cause", None)
                            or event.get("plate_cause")
                            or plates.NOT_DETECTED
                        )
                        detail_col.caption(f"Not legible · {cause.replace('_', ' ')}")
    if len(filtered) > limit and limit < config.VIDEO_FEED_MAX_LIMIT:
        if st.button("Load more", key=f"{key_scope}_feed_more"):
            st.session_state[limit_key] = min(
                limit + 8, config.VIDEO_FEED_MAX_LIMIT
            )
    st.caption(
        "Live demonstration; counts depend on the detector, the viewing angle, and "
        "the tracker. Plate reading can be wrong or unavailable. Not an evaluation."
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
        "csv_bytes": None,
        "encoding": "mp4v",
        "history_error": None,
        "progress": (0, 0),
        "cache_key": params["cache_key"],
        "params": dict(params),
        "temporary": temporary,
        "started_at": time.perf_counter(),
        "encoded_mask_plates": bool(params.get("mask_plates", False)),
    }

    def frame_update(frame, panel_state) -> None:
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
            result = process_video_upload(
                params["path"],
                output_path,
                csv_path,
                params["detector"],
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
                rickshaw_detector=params["rickshaw_detector"],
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
            state["history_error"] = _record_video_history(result, params)
            state["history_recorded"] = True
        except Exception as error:
            state["error"] = f"{type(error).__name__}: {error}"
        finally:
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
    if not run.get("history_recorded"):
        run["history_error"] = _record_video_history(result, params)
        run["history_recorded"] = True
    run["csv_bytes"] = crossing_csv_with_source_note(
        run["csv_bytes"], params.get("source_note", result.source_note)
    )
    if run.get("history_error"):
        st.warning(f"Video result was not saved to history: {run['history_error']}")
    if result.partial:
        st.warning(
            f"PARTIAL RESULTS — stopped after {result.frames_processed} frames. "
            "Counts below cover only the processed portion."
        )
    else:
        st.success(f"Processed {result.frames_processed} frames.")
    if run["encoding"] == "h264":
        st.caption("Composite video encoded as H.264 MP4.")
    else:
        st.caption(
            "ffmpeg was unavailable or H.264 encoding failed; the composite uses "
            "mp4v and may not play in every browser."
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
    if mask_matches:
        col_video.video(run["video_bytes"])
    else:
        col_video.warning(
            "The mask setting changed after processing. Render a presentation video "
            "with the current mask before previewing or downloading the composite."
        )

    selected_state = result.timeline[-1] if result.timeline else {
        "tally": live_panel.build_tally(
            result.crossings,
            rickshaw_enabled=params["rickshaw_mode"],
        ),
        "vehicles_in_view": 0,
        "elapsed_s": 0.0,
        "frame": 0,
    }
    if result.timeline:
        first_frame = int(result.timeline[0]["frame"])
        last_frame = int(result.timeline[-1]["frame"])
        replay_frame = st.slider(
            "Replay panel at clip frame",
            min_value=first_frame,
            max_value=max(first_frame, last_frame),
            value=last_frame,
            key=f"video_replay_{run['cache_key']}",
        )
        selected_state, replay_feed = live_panel.timeline_state(
            result.timeline,
            result.feed_events,
            frame_number=replay_frame,
        )
        if selected_state is None:
            selected_state = result.timeline[0]
        selected_feed = replay_feed
    else:
        selected_feed = list(result.feed_events)

    with col_panel:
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
    metric_tracks, metric_fragments = st.columns(2)
    metric_tracks.metric("Tracks", result.track_count)
    metric_fragments.metric(
        "ID fragments",
        result.fragment_count,
        help="Apparent track re-identifications that may cause double counts or misses.",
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
            "Live demonstration; counts depend on the detector, the viewing angle, "
            "and the tracker, and identity fragments can cause double counts or misses. "
            "Not an evaluation."
        ),
    }
    if params.get("plate_mode"):
        summary["plates_read"] = result.plates_read
        summary["plates_not_legible"] = result.plates_not_legible
    dl_video, dl_csv, dl_summary = st.columns(3)
    dl_video.download_button(
        "Download composite MP4",
        run["video_bytes"],
        file_name="trafficlens_composite.mp4",
        mime="video/mp4",
        key=f"video_download_{run['cache_key']}",
        disabled=not mask_matches,
    )
    dl_csv.download_button(
        "Download crossing CSV",
        run["csv_bytes"],
        file_name="trafficlens_crossings.csv",
        mime="text/csv",
        key=f"csv_download_{run['cache_key']}",
    )
    dl_summary.download_button(
        "Download summary",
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
                left.image(
                    cv2.cvtColor(_downscale_live_frame(overlay)[0], cv2.COLOR_BGR2RGB),
                    caption="Preview · first frame with the counting line",
                    width="stretch",
                )
        else:
            left.info("Select a sample clip or upload a video, set the counting line, then start.")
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
        elapsed = max(time.perf_counter() - active_run.get("started_at", time.perf_counter()), 1e-6)
        measured_fps = progress / elapsed
        remaining = max(total - progress, 0) / max(measured_fps, 1e-6)
        st.progress(
            min(progress / max(total, 1), 1.0),
            text=(
                f"Live processing · {progress}/{total} frames · "
                f"{measured_fps:.1f} frames/s · ~{remaining:.0f}s remaining"
            ),
        )
        update = active_run.get("latest")
        if update is not None:
            frame, snapshot = update
            left, right = st.columns([68, 32], gap="medium")
            frame = live_panel.mask_plate_regions(
                frame,
                snapshot.get("tracks", ()),
                mask_plates=mask_plates,
            )
            left.image(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                caption=(
                    f"Frame {snapshot['frame']} · {snapshot['time_s']:.2f}s · "
                    f"{snapshot['measured_fps']:.1f} processed frames/s"
                ),
                width="stretch",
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
            st.caption("Starting detector and reading the first frames…")
        return

    if active_run.get("done") and active_run.get("result") is not None:
        cache = st.session_state.setdefault(_KEY_CACHE, {})
        cache[active_run["cache_key"]] = (
            active_run["result"],
            active_run["video_bytes"],
            active_run["csv_bytes"],
        )
        _render_completed_result(
            active_run, active_run.get(
                "params", st.session_state.get(_KEY_PARAMS, {})
            )
        )


def _render_live_view() -> None:
        st.markdown("### Live traffic view")
        st.caption(
            "Live results are demonstrations, not evaluation. Configure the counting line "
            "and options, then start the local run."
        )
        generation = int(st.session_state.get("video_upload_generation", 0))
        with st.container(border=True):
            source_col, sample_col = st.columns([1.2, 1])
            uploaded = source_col.file_uploader(
                "Upload video",
                type=_VIDEO_EXTS,
                key=f"video_upload_{generation}",
                help="The uploaded file is processed locally using temporary storage.",
            )
            clips = list_sample_clips()
            clip_options = ["— no sample selected —"] + [
                clip["filename"] for clip in clips
            ]
            chosen_clip = sample_col.selectbox(
                "Or choose a sample clip",
                clip_options,
                key=f"video_sample_select_{generation}",
            )
        action_slot = st.empty()

        prepared = None
        selected_clip = None
        if uploaded is not None:
            try:
                prepared = _prepare_uploaded_source(uploaded)
            except (OSError, VideoProcessingError) as error:
                st.error(str(error))
                return
        elif chosen_clip != "— no sample selected —":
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
                f"Attribution: {selected_clip['author']} · "
                f"Licence: {selected_clip['licence_text']} · "
                f"Source: {selected_clip['source_url']}"
            )
        elif st.session_state.get(_KEY_PREPARED):
            prepared = st.session_state[_KEY_PREPARED]

        params: dict = {}
        if prepared is not None:
            if not prepared["sample"]:
                st.info(
                    "Your video is processed on this computer and is not kept after processing. "
                    "You are responsible for having the right to use it."
                )
                source_note = st.text_input(
                    "Source or licence note (optional)",
                    key=f"video_source_note_{prepared['content_hash'][:10]}",
                    max_chars=500,
                )
            else:
                source_note = prepared["source_note"]
            _render_video_meta(prepared["meta"])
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
                st.caption(
                    "The temporary upload was removed after processing. It will be "
                    "reopened only if you start another run or render a presentation."
                )

            prefix = prepared["content_hash"][:10]
            with st.container(border=True):
                st.markdown("**Counting line**")
                line_start, line_end, inbound_label, outbound_label = _line_controls(
                    prepared["meta"]["width"],
                    prepared["meta"]["height"],
                    key_prefix=f"video_{prefix}",
                )
                quality = st.selectbox(
                    "Quality preset",
                    list(QUALITY_PRESETS),
                    index=list(QUALITY_PRESETS).index("Balanced"),
                    key=f"video_quality_{prefix}",
                )
                max_dimension, preset_stride = QUALITY_PRESETS[quality]
                duration = max(float(prepared["meta"]["duration_s"] or 0), 0.1)
                option_values: dict[str, object] = {}
                with st.expander("Options", expanded=False):
                    categories = ["car", "bus", "truck", "motorcycle", "other"]
                    rickshaw_available = _rickshaw_weights_available()
                    if rickshaw_available:
                        categories.insert(4, "rickshaw")
                    option_values["selected_classes"] = tuple(st.multiselect(
                        "Classes",
                        categories,
                        default=categories,
                        key=f"video_classes_{prefix}",
                    ))
                    option_values["rickshaw_mode"] = st.toggle(
                        "Rickshaw-aware mode",
                        value=rickshaw_available,
                        disabled=not rickshaw_available,
                        key=f"video_rickshaw_{prefix}",
                        help="Uses the enabled local model and existing box-reconciliation rule.",
                    )
                    plate_available = _plate_models_available()
                    plate_key = f"video_plate_mode_{prefix}"
                    st.session_state.setdefault(plate_key, plate_available)
                    option_values["plate_mode"] = st.toggle(
                        "Read number plates",
                        value=plate_available,
                        key=plate_key,
                        help="Plate inference remains local and is scoped to this video run.",
                    )
                    st.caption(
                        "Plate text is full on screen by default. Use Mask plates in the panel "
                        "header to mask the live display and the next presentation render."
                    )
                    option_values["show_plate_boxes"] = st.toggle(
                        "Show detected plate rectangles",
                        value=False,
                        key=f"video_plate_boxes_{prefix}",
                    )
                    option_values["trails_enabled"] = st.toggle(
                        "Motion trails",
                        value=True,
                        key=f"video_trails_{prefix}",
                    )
                    option_values["trail_length"] = int(st.slider(
                        "Trail length (frames)",
                        min_value=1,
                        max_value=60,
                        value=12,
                        disabled=not option_values["trails_enabled"],
                        key=f"video_trail_length_{prefix}",
                    ))
                    option_values["include_plate_text_in_exports"] = st.checkbox(
                        "Include plate text in exports",
                        value=False,
                        disabled=not option_values["plate_mode"],
                        key=f"video_include_plate_text_{prefix}",
                    )
                    option_values["burn_plates_into_video"] = st.checkbox(
                        "Burn plates into the exported video",
                        value=False,
                        disabled=not option_values["plate_mode"],
                        key=f"video_burn_plates_{prefix}",
                    )
                    allow_longer = st.checkbox(
                        f"Process beyond the default {config.VIDEO_DEFAULT_MAX_SECONDS:.0f} s limit",
                        key=f"video_longer_{prefix}",
                    )
                    end_limit = duration if allow_longer else min(
                        duration, config.VIDEO_DEFAULT_MAX_SECONDS
                    )
                    start_col, end_col = st.columns(2)
                    start_s = float(start_col.number_input(
                        "Start (seconds)",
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
                        "End (seconds)",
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
                        "Frame stride",
                        min_value=1,
                        max_value=10,
                        value=preset_stride,
                        key=stride_key,
                        help="Higher stride is faster but can miss crossings.",
                    ))
                    try:
                        frozen = settings.settings_record(config.FINAL_SETTINGS_JSON)
                        model_settings = frozen["models"][load_pipeline_model_key()]
                        _view_check(
                            prepared["path"],
                            float(model_settings["confidence"]),
                            model_settings.get("input_size"),
                            model_settings.get("nms_iou")
                            if model_settings.get("uses_nms") else None,
                            start_s,
                            end_s,
                        )
                    except (OSError, KeyError, VideoProcessingError, ValueError) as error:
                        st.error(f"Frozen video settings could not be loaded: {error}")
                        model_settings = {}

                if option_values["plate_mode"]:
                    st.info(
                        "Plate reading is for footage you have the right to use. "
                        "Plates can identify people. Results stay on this computer."
                    )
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
                    )
                    st.session_state[_KEY_PARAMS] = params
                except VideoProcessingError as error:
                    st.error(str(error))
                    params = {}

        active_run = st.session_state.get(_KEY_RUN)
        with action_slot.container():
            control_cols = st.columns([1, 1, 1, 5])
            start_clicked = control_cols[0].button(
                "Start",
                type="primary",
                disabled=not bool(params) or bool(active_run and active_run.get("active")),
                key="video_live_start",
            )
            stop_clicked = control_cols[1].button(
                "Stop",
                disabled=not bool(active_run and active_run.get("active")),
                key="video_live_stop",
            )
            clear_clicked = control_cols[2].button("Clear", key="video_live_clear")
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
                    }
                else:
                    _start_live_run(run_params)
            except Exception as error:
                st.error(f"Could not start live processing: {error}")

        _render_live_fragment()
        current_run = st.session_state.get(_KEY_RUN)
        if (
            current_run
            and current_run.get("done")
            and current_run.get("result") is not None
            and prepared is not None
        ):
            render_key = f"presentation_{current_run.get('cache_key', 'run')[:12]}"
            if st.button("Render presentation video", key=render_key):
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
                        progress = st.progress(0.0, text="Rendering at source frame rate")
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
                                text=f"Rendered {done} frames",
                            ),
                        )
                        current_run["presentation_bytes"] = output_path.read_bytes()
                        current_run["presentation_encoding"] = getattr(
                            rendered, "_encoding_used", "mp4v"
                        )
                        current_run["video_bytes"] = current_run["presentation_bytes"]
                        current_run["encoding"] = current_run["presentation_encoding"]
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
                if current_run.get("presentation_encoding") == "h264":
                    st.caption("Presentation video is H.264 and rendered at the source frame rate.")
                else:
                    st.caption(
                        "ffmpeg was unavailable or H.264 encoding failed; presentation uses "
                        "mp4v. Download it if browser playback is unavailable."
                    )
                st.video(current_run["presentation_bytes"])
                st.download_button(
                    "Download presentation video",
                    current_run["presentation_bytes"],
                    file_name="trafficlens_presentation.mp4",
                    mime="video/mp4",
                    key=f"presentation_download_{render_key}",
                )
