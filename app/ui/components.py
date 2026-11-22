"""Reusable presentation helpers shared by the dashboard tabs."""
from __future__ import annotations

import html

import streamlit as st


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
        st.metric(metric_label or f"{class_name.title()} detections", value)
        if split:
            st.caption(split)


def latest_vehicle_card():
    return st.container(border=True)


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
            '<span class="tl-plate-marker" aria-hidden="true"></span>',
            unsafe_allow_html=True,
        )
        if image is None:
            st.info(placeholder)
        else:
            st.image(image, width=width)
        st.caption(caption)
