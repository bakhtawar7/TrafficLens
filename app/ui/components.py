"""Reusable presentation helpers shared by the dashboard tabs."""
from __future__ import annotations

import html
from contextlib import contextmanager
from collections.abc import Iterator

import streamlit as st
import cv2
import numpy as np

from . import copy as ui_copy


FRAME_RATIOS = {
    "16:9": 16 / 9,
    "4:3": 4 / 3,
    "21:9": 21 / 9,
}


def panel_layout_height(stage_width: int, frame_ratio: str) -> tuple[float, float]:
    """Return equal stage and panel heights for a two-column layout."""
    ratio = FRAME_RATIOS.get(frame_ratio, FRAME_RATIOS["16:9"])
    stage_height = stage_width / ratio
    return stage_height, stage_height


def video_stage_marker(frame_ratio: str) -> str:
    suffix = "219" if frame_ratio == "21:9" else "43" if frame_ratio == "4:3" else "169"
    return f'<span class="tl-video-stage-marker tl-video-stage-marker--{suffix}"></span>'


def video_header_strip(
    status: str,
    source: str,
    elapsed: str,
) -> None:
    safe_status = html.escape(status.upper())
    safe_source = html.escape(source)
    safe_elapsed = html.escape(elapsed)
    status_class = status.casefold() if status.casefold() in {"live", "idle", "done"} else "idle"
    st.markdown(
        '<div class="tl-video-header">'
        f'<div class="tl-video-brand"><strong>{html.escape(ui_copy.PAGE_TITLE)}</strong>'
        f'<span>{html.escape(ui_copy.VIDEO_SUBTITLE)}</span></div>'
        '<div class="tl-video-readouts">'
        f'<div class="tl-video-readout tl-video-readout--{status_class}">'
        f'<span class="tl-video-status-dot" aria-hidden="true"></span>'
        f'<span>{safe_status}</span></div>'
        f'<div class="tl-video-readout"><span class="tl-video-readout-label">{ui_copy.VIDEO_SOURCE_LABEL}</span>'
        f'<span class="tl-video-readout-value">{safe_source}</span></div>'
        f'<div class="tl-video-readout"><span class="tl-video-readout-label">{ui_copy.VIDEO_ELAPSED_LABEL}</span>'
        f'<span class="tl-video-readout-value">{safe_elapsed}</span></div>'
        '</div></div>',
        unsafe_allow_html=True,
    )


def video_stage_markup(
    jpeg_data_uri: str,
    frame_ratio: str,
    tracking_count: int,
) -> str:
    suffix = "219" if frame_ratio == "21:9" else "43" if frame_ratio == "4:3" else "169"
    safe_data_uri = html.escape(jpeg_data_uri, quote=True)
    count = max(0, int(tracking_count))
    return (
        f'<span class="tl-video-stage-marker tl-video-stage-marker--{suffix}"></span>'
        f'<div class="tl-video-stage tl-video-stage--{suffix}">'
        f'<img alt="{html.escape(ui_copy.VIDEO_STAGE_ALT)}" src="{safe_data_uri}">'
        f'<span class="tl-video-tracking-tag">{ui_copy.VIDEO_TRACKING} {count}</span>'
        '</div>'
    )


def video_tracking_tag(tracking_count: int) -> str:
    return (
        '<span class="tl-video-tracking-tag tl-video-tracking-tag--player">'
        f'{ui_copy.VIDEO_TRACKING} {max(0, int(tracking_count))}</span>'
    )


@contextmanager
def video_panel_card(title: str) -> Iterator[None]:
    with st.container(border=True):
        st.markdown(
            f'<div class="tl-video-card-title">{html.escape(title)}</div>',
            unsafe_allow_html=True,
        )
        yield


def video_type_row(class_name: str, count: int) -> None:
    safe_name = html.escape(class_name.title())
    safe_count = html.escape(str(int(count)))
    slug = class_name.casefold().replace(" ", "-")
    st.markdown(
        f'<div class="tl-video-type-row" aria-label="{safe_name}: {safe_count}">'
        f'<span class="tl-class-dot tl-class-dot--{slug}" aria-hidden="true"></span>'
        f'<span>{safe_name}</span><strong>{safe_count}</strong></div>',
        unsafe_allow_html=True,
    )


def video_crossing_totals(total: int, inbound: int, outbound: int) -> None:
    st.markdown(
        '<div class="tl-video-crossing-totals">'
        f'<strong>{int(total)}</strong>'
        f'<div><span>{ui_copy.VIDEO_IN}</span><b>{int(inbound)}</b></div>'
        f'<div><span>{ui_copy.VIDEO_OUT}</span><b>{int(outbound)}</b></div>'
        '</div>',
        unsafe_allow_html=True,
    )


def video_latest_vehicle_card(
    title: str,
    vehicle: str | None,
    track_id: int | None,
    time_label: str | None,
    direction: str | None,
    image,
    plate_text_value: str | None,
    plate_status: str | None,
    pixel_width: str | None,
    empty_message: str,
) -> None:
    with video_panel_card(title):
        if vehicle is not None and track_id is not None:
            meta = (
                f"{html.escape(vehicle.title())} · #{int(track_id)}"
                + (f" · {html.escape(time_label)}" if time_label else "")
                + (f" · {html.escape(direction.title())}" if direction else "")
            )
            st.markdown(f'<div class="tl-video-latest-meta">{meta}</div>', unsafe_allow_html=True)
        if image is not None:
            st.image(image, width="stretch")
        if plate_text_value:
            st.markdown(
                f'<div class="tl-video-plate-text">{html.escape(plate_text_value)}</div>',
                unsafe_allow_html=True,
            )
        if plate_status:
            status_chip(plate_status, plate_status.casefold().replace(" ", "-"))
        elif empty_message:
            st.caption(empty_message)
        if pixel_width:
            st.caption(pixel_width)


def video_system_card(
    title: str,
    fps: str,
    detector_ms: str,
) -> None:
    safe_fps = html.escape(fps)
    safe_detector_ms = html.escape(detector_ms)
    with video_panel_card(title):
        st.markdown(
            '<div class="tl-video-system-values">'
            f'<div><span>{ui_copy.VIDEO_FPS}</span><strong>{safe_fps}</strong></div>'
            f'<div><span>{ui_copy.VIDEO_DETECTOR_MS}</span><strong>{safe_detector_ms}</strong></div>'
            '</div>',
            unsafe_allow_html=True,
        )


@st.dialog(ui_copy.ABOUT_TITLE)
def video_about_dialog() -> None:
    st.write(ui_copy.ABOUT_APP)
    st.markdown(f"**{ui_copy.ABOUT_KNOWN_LIMITS_TITLE}**")
    st.write(ui_copy.ABOUT_LIMITS)
    st.write(ui_copy.ABOUT_PRIVACY)
    st.markdown(f"**{ui_copy.ABOUT_CREDITS_TITLE}**")
    st.write(ui_copy.ABOUT_CREDITS)


def fit_frame(frame: np.ndarray, frame_ratio: str) -> tuple[np.ndarray, dict[str, int | float]]:
    """Fit an original frame into dark bars without stretching or cropping."""
    height, width = frame.shape[:2]
    target = FRAME_RATIOS.get(frame_ratio, FRAME_RATIOS["16:9"])
    canvas_width = max(width, round(height * target))
    canvas_height = round(canvas_width / target)
    scale = min(canvas_width / width, canvas_height / height)
    fitted_width = max(1, round(width * scale))
    fitted_height = max(1, round(height * scale))
    resized = cv2.resize(
        frame,
        (fitted_width, fitted_height),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    canvas_width = max(fitted_width, round(fitted_height * target))
    canvas_height = max(fitted_height, round(canvas_width / target))
    canvas = np.zeros((canvas_height, canvas_width, 3), dtype=resized.dtype)
    canvas.fill(8)
    x = (canvas_width - fitted_width) // 2
    y = (canvas_height - fitted_height) // 2
    canvas[y:y + fitted_height, x:x + fitted_width] = resized
    return canvas, {
        "stage_width": canvas_width,
        "stage_height": canvas_height,
        "x": x,
        "y": y,
        "scale": scale,
    }


def stat_card(label: str, value: object, help_text: str | None = None) -> None:
    st.metric(label, value, help=help_text)


def class_count_card(
    class_name: str,
    value: object,
    split: str | None = None,
    *,
    metric_label: str | None = None,
) -> None:
    slug = class_name.casefold().replace(" ", "-")
    safe_name = html.escape(class_name)
    with st.container(border=True):
        st.markdown(
            f'<div class="tl-class-heading"><span class="tl-class-dot '
            f'tl-class-dot--{slug}" aria-hidden="true"></span>{safe_name}</div>',
            unsafe_allow_html=True,
        )
        st.metric(
            metric_label if metric_label is not None else f"{class_name.title()} detections",
            value,
        )
        if split:
            st.caption(split)


def latest_vehicle_card():
    return st.container(border=True)


def empty_state(guidance: str) -> None:
    """Render the shared one-line empty state used by dashboard tabs."""
    safe_guidance = html.escape(guidance)
    st.markdown(
        f'<div class="tl-empty-state">{safe_guidance}</div>',
        unsafe_allow_html=True,
    )


def loading_state(message: str) -> None:
    """Render the shared progress indicator used while a tab is computing."""
    st.progress(0.0, text=html.escape(message))


def error_state(message: str) -> None:
    """Render an existing error message through the shared error style."""
    st.error(message)


def not_available_card(label: str) -> None:
    """Render an explicit unavailable state instead of a misleading zero."""
    status_card(label, "Not available")


def banner(message: str, variant: str = "info") -> None:
    if variant == "warning":
        st.warning(message)
    elif variant == "error":
        st.error(message)
    elif variant == "success":
        st.success(message)
    else:
        st.info(message)


def status_chip(label: str, status: str = "notice") -> None:
    safe_label = html.escape(label)
    safe_status = html.escape(status.casefold().replace(" ", "-"))
    st.markdown(
        f'<span class="tl-status-chip tl-status-chip--{safe_status}">'
        f'{safe_label}</span>',
        unsafe_allow_html=True,
    )


def status_card(label: str, status: str, variant: str = "notice") -> None:
    with st.container(border=True):
        st.markdown(f"**{html.escape(label)}**")
        status_chip(status, variant)


def range_bar(low: object, high: object, label: str = "Count range") -> None:
    safe_label = html.escape(str(label))
    safe_low = html.escape(str(low))
    safe_high = html.escape(str(high))
    st.markdown(
        f'<div class="tl-range-card"><strong>{safe_label}</strong>'
        f'<div class="tl-range-values"><span>{safe_low}</span>'
        '<span class="tl-range-track" aria-hidden="true"></span>'
        f'<span>{safe_high}</span></div></div>',
        unsafe_allow_html=True,
    )


def plate_text(text: str) -> None:
    st.markdown(
        f'<div class="tl-plate-text">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def plate_crop_box(
    image,
    caption: str,
    *,
    width: int = 260,
    placeholder: str = "Plate crop unavailable",
) -> None:
    with st.container(border=True):
        st.markdown(
            '<span class="tl-plate-marker"></span>',
            unsafe_allow_html=True,
        )
        if image is None:
            st.info(placeholder)
        else:
            st.image(image, width=width)
        st.caption(caption)
