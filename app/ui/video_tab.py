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
from core.video_counting import (
    QUALITY_PRESETS,
    VideoProcessingError,
    benchmark_quality_presets,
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
) -> str:
    return hashlib.sha256(
        f"{content_hash}|{_settings_hash(rickshaw_mode=rickshaw_mode)}|{line_start}|{line_end}"
        f"|{start_s:.3f}|{end_s:.3f}|{stride}|{inbound_label}|{outbound_label}"
        f"|{quality_preset}|{max_dimension}|{trail_length}|{trails_enabled}"
        f"|{rickshaw_mode}|{load_pipeline_model_key()}"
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
    run["video_bytes"] = None
    run["csv_bytes"] = None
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


def _prepare_uploaded_source(uploaded) -> dict:
    data = uploaded.getvalue()
    content_hash = _file_hash(data)
    current = st.session_state.get(_KEY_PREPARED)
    if current and current.get("content_hash") == content_hash:
        del data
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
) -> None:
    with st.container(border=True):
        st.markdown("#### Traffic")
        st.caption(
            "Live demonstration; counts depend on the detector, the viewing angle, "
            "and the tracker, and identity fragments can cause double counts or misses. "
            "Not an evaluation."
        )
        total_in = sum(int(values.get("inbound", 0)) for values in tally.values())
        total_out = sum(int(values.get("outbound", 0)) for values in tally.values())
        total = total_in + total_out
        metric_cols = st.columns(2)
        metric_cols[0].metric("Total crossings", total)
        metric_cols[1].metric("Vehicles in view", vehicles_in_view)
        st.caption(f"Elapsed clip time: {elapsed_s:.1f} s")
        st.markdown("**Crossings by type**")
        for category, values in tally.items():
            red, green, blue = config.CLASS_COLORS_RGB.get(
                category, config.DEFAULT_COLOR_RGB
            )
            st.markdown(
                f'<span style="display:inline-block;width:10px;height:10px;'
                f'border-radius:50%;background:rgb({red},{green},{blue});'
                f'margin-right:8px"></span><strong>{category.title()}</strong>',
                unsafe_allow_html=True,
            )
            st.metric(
                f"{category.title()} crossings",
                int(values.get("total", 0)),
                label_visibility="collapsed",
            )
            st.caption(
                f"Inbound {int(values.get('inbound', 0))} · "
                f"Outbound {int(values.get('outbound', 0))}"
            )

        st.markdown("**Crossing feed**")
        categories = [
            "car", "bus", "truck", "motorcycle", "other",
        ] + (["rickshaw"] if rickshaw_mode else [])
        filter_options = ["All", *(name.title() for name in categories)]
        chosen_filter = st.selectbox(
            "Filter feed by type",
            filter_options,
            key=f"{key_scope}_feed_filter",
            label_visibility="collapsed",
        )
        limit_key = f"{key_scope}_feed_limit"
        if limit_key not in st.session_state:
            st.session_state[limit_key] = config.VIDEO_FEED_DEFAULT_LIMIT
        limit = min(int(st.session_state[limit_key]), config.VIDEO_FEED_MAX_LIMIT)
        filtered = live_panel.feed_items(
            events,
            category=None if chosen_filter == "All" else chosen_filter.casefold(),
            limit=limit,
        )
        if not filtered:
            st.caption("Crossings will appear here as vehicles pass the line.")
        for event in filtered:
            with st.container(border=True):
                thumb_col, detail_col = st.columns([1, 2])
                crop = event.get("thumbnail")
                if isinstance(crop, np.ndarray):
                    rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    thumb_col.image(rgb_crop, width=96)
                    with thumb_col.expander("Enlarge"):
                        st.image(rgb_crop, width="stretch")
                else:
                    thumb_col.caption("No clear crop")
                detail_col.markdown(f"**{str(event.get('class', 'other')).title()}**")
                detail_col.caption(
                    f"{float(event.get('time_s', 0)):.2f} s · "
                    f"frame {int(event.get('frame', 0))}"
                )
                detail_col.caption(
                    f"{str(event.get('direction', '')).title()} · "
                    f"track #{int(event.get('track_id', -1))} · "
                    f"confidence {float(event.get('confidence', 0)):.2f}"
                )
        if len(events) > limit and limit < config.VIDEO_FEED_MAX_LIMIT:
            if st.button("Load more", key=f"{key_scope}_feed_more"):
                st.session_state[limit_key] = min(
                    limit + config.VIDEO_FEED_DEFAULT_LIMIT,
                    config.VIDEO_FEED_MAX_LIMIT,
                )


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
        "progress": (0, 0),
        "cache_key": params["cache_key"],
        "temporary": temporary,
    }

    def frame_update(frame, panel_state) -> None:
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
            )
            state["result"] = result
            state["video_bytes"] = output_path.read_bytes()
            state["csv_bytes"] = csv_path.read_bytes()
            state["encoding"] = getattr(result, "_encoding_used", "mp4v")
        except Exception as error:
            state["error"] = f"{type(error).__name__}: {error}"
        finally:
            temporary.cleanup()
            state["active"] = False
            state["done"] = True

    thread = threading.Thread(target=process, name="trafficlens-video", daemon=True)
    state["thread"] = thread
    st.session_state[_KEY_RUN] = state
    thread.start()
    return state


def _render_completed_result(run: dict, params: dict) -> None:
    result = run["result"]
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
    col_video, col_panel = st.columns([7, 3])
    col_video.video(run["video_bytes"])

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
        )

    summary = {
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
        "crossings": list(result.crossings),
        "note": (
            "Live demonstration; counts depend on the detector, the viewing angle, "
            "and the tracker, and identity fragments can cause double counts or misses. "
            "Not an evaluation."
        ),
    }
    dl_video, dl_csv, dl_summary = st.columns(3)
    dl_video.download_button(
        "Download composite MP4",
        run["video_bytes"],
        file_name="trafficlens_composite.mp4",
        mime="video/mp4",
        key=f"video_download_{run['cache_key']}",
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
    controls = st.columns(3)
    start_clicked = controls[0].button(
        "Start", type="primary", disabled=not prepared,
        key="video_live_start",
    )
    stop_clicked = controls[1].button(
        "Stop",
        disabled=not bool(active_run and active_run.get("active")),
        key="video_live_stop",
    )
    clear_clicked = controls[2].button("Clear", key="video_live_clear")

    if clear_clicked:
        _release_prepared_source()
        st.session_state["video_upload_generation"] = (
            int(st.session_state.get("video_upload_generation", 0)) + 1
        )
        st.session_state.pop("video_live_params", None)
        st.rerun()

    if start_clicked:
        params = dict(st.session_state.get(_KEY_PARAMS, {}))
        if not params:
            st.error("Choose a video and configure its counting line before starting.")
        else:
            try:
                params["detector"] = _get_video_detector()
                params["rickshaw_detector"] = (
                    _get_rickshaw_detector() if params["rickshaw_mode"] else None
                )
                cache = st.session_state.setdefault(_KEY_CACHE, {})
                cached = cache.get(params["cache_key"])
                if cached is not None:
                    run = {
                        "active": False,
                        "done": True,
                        "error": None,
                        "result": cached[0],
                        "video_bytes": cached[1],
                        "csv_bytes": cached[2],
                        "encoding": getattr(cached[0], "_encoding_used", "mp4v"),
                        "cache_key": params["cache_key"],
                        "temporary": None,
                    }
                    st.session_state[_KEY_RUN] = run
                else:
                    _start_live_run(params)
            except Exception as error:
                st.error(f"Could not start live processing: {error}")

    active_run = st.session_state.get(_KEY_RUN)
    if stop_clicked and active_run and active_run.get("active"):
        active_run["stop_flag"][0] = True

    if not active_run:
        left, right = st.columns([7, 3])
        left.info("Select a sample clip or upload a video, set the counting line, then start.")
        with right:
            _render_traffic_panel(
                live_panel.empty_tally(),
                0,
                0.0,
                [],
                rickshaw_mode=False,
                key_scope="idle",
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
            text=f"Live processing · {progress}/{total} frames",
        )
        update = active_run.get("latest")
        if update is not None:
            frame, snapshot = update
            left, right = st.columns([7, 3])
            left.image(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                caption=(
                    f"Frame {snapshot['frame']} · {snapshot['time_s']:.2f}s · "
                    f"{snapshot['measured_fps']:.1f} processed frames/s"
                ),
                width="stretch",
            )
            with right:
                _render_traffic_panel(
                    snapshot["tally"],
                    int(snapshot["vehicles_in_view"]),
                    float(snapshot["elapsed_s"]),
                    snapshot["feed"],
                    rickshaw_mode=bool(
                        st.session_state.get(_KEY_PARAMS, {}).get("rickshaw_mode")
                    ),
                    key_scope="live",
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
            active_run, st.session_state.get(_KEY_PARAMS, {})
        )


def _render_live_view() -> None:
    st.markdown("### Live traffic view")
    st.markdown(
        "**Live demonstration; counts depend on the detector, the viewing angle, "
        "and the tracker, and identity fragments can cause double counts or misses. "
        "Not an evaluation. No accuracy claim.**"
    )
    with st.container(border=True):
        st.markdown("**Video source**")
        source_col, sample_col = st.columns([1.2, 1])
        generation = int(st.session_state.get("video_upload_generation", 0))
        uploaded = source_col.file_uploader(
            "Upload video",
            type=_VIDEO_EXTS,
            key=f"video_upload_{generation}",
            help=(
                f"Accepted: {', '.join(e.upper() for e in _VIDEO_EXTS)}. "
                "Uploaded media is held in memory or temporary files only."
            ),
        )
        clips = list_sample_clips()
        clip_options = ["— no sample selected —"] + [
            clip["filename"] for clip in clips
        ]
        chosen_clip = sample_col.selectbox(
            "Or choose a sample clip",
            clip_options,
            key="video_sample_select",
        )

    prepared = None
    if uploaded is not None:
        try:
            prepared = _prepare_uploaded_source(uploaded)
        except (OSError, VideoProcessingError) as error:
            st.error(str(error))
            return
    elif chosen_clip != "— no sample selected —":
        selected_clip = next(
            item for item in clips if item["filename"] == chosen_clip
        )
        try:
            verify_video_provenance(selected_clip["filename"])
            prepared = _set_sample_source(selected_clip)
        except (OSError, VideoProcessingError) as error:
            st.error(str(error))
            return
        sample_col = st.columns(1)[0]
        sample_col.caption(
            f"Attribution: {selected_clip['author']} · "
            f"Licence: {selected_clip['licence_text']} · "
            f"Source: {selected_clip['source_url']}"
        )
    elif st.session_state.get(_KEY_PREPARED):
        prepared = st.session_state[_KEY_PREPARED]

    if prepared is None:
        _render_live_fragment()
        return

    _render_video_meta(prepared["meta"])
    frame = _first_readable_frame(prepared["path"])
    if frame is None:
        st.error(f"Could not read the first frame of '{prepared['name']}'.")
        return

    with st.container(border=True):
        st.markdown("**Counting controls**")
        line_start, line_end, inbound_label, outbound_label = _line_controls(
            prepared["meta"]["width"],
            prepared["meta"]["height"],
            key_prefix=f"video_{prepared['content_hash'][:10]}",
        )
        _render_preview(
            frame, line_start, line_end, inbound_label, outbound_label
        )
        duration = prepared["meta"]["duration_s"] or 600.0
        allow_longer = st.checkbox(
            f"Process beyond the default {config.VIDEO_DEFAULT_MAX_SECONDS:.0f} s limit",
            key=f"video_longer_{prepared['content_hash'][:10]}",
        )
        allowed_end = (
            duration
            if allow_longer
            else min(duration, config.VIDEO_DEFAULT_MAX_SECONDS)
        )
        time_key = prepared["content_hash"][:10]
        start_key = f"video_start_{time_key}"
        end_key = f"video_end_{time_key}"
        start_col, end_col = st.columns(2)
        start_s = float(start_col.number_input(
            "Start time (seconds)", min_value=0.0, max_value=float(allowed_end),
            value=0.0, step=1.0, key=start_key,
        ))
        if end_key in st.session_state and st.session_state[end_key] < start_s:
            st.session_state[end_key] = start_s
        end_s = float(end_col.number_input(
            "End time (seconds)", min_value=start_s,
            max_value=float(allowed_end), value=float(allowed_end), step=1.0,
            key=end_key,
        ))
        preset_col, stride_col, trail_col = st.columns(3)
        quality = preset_col.selectbox(
            "Quality preset", list(QUALITY_PRESETS),
            key=f"video_quality_{prepared['content_hash'][:10]}",
        )
        max_dimension, default_stride = QUALITY_PRESETS[quality]
        stride_key = f"video_stride_{prepared['content_hash'][:10]}"
        last_quality_key = f"{stride_key}_preset"
        if st.session_state.get(last_quality_key) != quality:
            st.session_state[stride_key] = default_stride
            st.session_state[last_quality_key] = quality
        frame_stride = int(stride_col.slider(
            "Frame stride", min_value=1, max_value=10,
            value=default_stride, key=stride_key,
            help="Fast samples every second frame by default; adjust as needed.",
        ))
        trails_enabled = trail_col.toggle(
            "Motion trails", value=True,
            key=f"video_trails_{prepared['content_hash'][:10]}",
        )
        trail_length = int(trail_col.slider(
            "Trail length (frames)", min_value=1, max_value=60, value=12,
            disabled=not trails_enabled,
            key=f"video_trail_length_{prepared['content_hash'][:10]}",
        ))
        rickshaw_mode = st.toggle(
            "Rickshaw-aware mode (experimental)",
            value=False,
            disabled=not rickshaw_model_is_enabled(),
            key=f"video_rickshaw_{prepared['content_hash'][:10]}",
            help=(
                "Adds the separate fine-tuned pilot detector and reconciles its boxes "
                "with the enabled pretrained detector."
            ),
        )
        source_note = (
            prepared["source_note"] if prepared["sample"] else ""
        )
        st.session_state[_KEY_PARAMS] = {
            "path": prepared["path"],
            "content_hash": prepared["content_hash"],
            "source_note": source_note,
            "line_start": line_start,
            "line_end": line_end,
            "start_s": start_s,
            "end_s": end_s,
            "frame_stride": frame_stride,
            "quality_preset": quality,
            "max_dimension": max_dimension,
            "trail_length": trail_length,
            "trails_enabled": trails_enabled,
            "rickshaw_mode": rickshaw_mode,
            "inbound_label": inbound_label,
            "outbound_label": outbound_label,
        }
        try:
            params = st.session_state[_KEY_PARAMS]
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
                trail_length,
                trails_enabled,
                rickshaw_mode,
            )
        except VideoProcessingError as error:
            st.error(str(error))
            params = {}

        if st.button(
            "Measure speed for all quality presets",
            key=f"video_benchmark_{prepared['content_hash'][:10]}",
            disabled=not params,
        ):
            try:
                with st.spinner("Measuring detector throughput on this machine…"):
                    measured = benchmark_quality_presets(
                        prepared["path"], _get_video_detector()
                    )
                st.session_state["video_quality_benchmarks"] = measured
            except (OSError, VideoProcessingError, ValueError) as error:
                st.error(f"Quality preset speed measurement failed: {error}")
        if st.session_state.get("video_quality_benchmarks"):
            st.dataframe(
                [
                    {"Preset": name, "Measured source frames/s": round(value, 2)}
                    for name, value in st.session_state["video_quality_benchmarks"].items()
                ],
                hide_index=True,
            )
            st.caption(
                "Measured locally with the enabled video detector; results vary by clip and hardware."
            )

    _render_live_fragment()
