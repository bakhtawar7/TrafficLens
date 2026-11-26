"""TrafficLens Streamlit entry point.

Builds the global settings and five-tab shell, then delegates each tab to its renderer. The detector is cached with
``st.cache_resource`` so moving the confidence slider never reloads the model.

Run from the project root with: ``streamlit run app/main.py``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure the project root is importable no matter how Streamlit is launched.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.ui import evaluation_tab, history_tab, image_tab, reliability_tab, theme, video_tab
from core import config, detector
from core.detector import YoloDetector

st.set_page_config(
    page_title="TrafficLens",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

from app.ui import copy as ui_copy


def _inject_ui_styles() -> None:
    """Apply the shared visual system across every dashboard tab."""
    theme.inject_theme()


@st.cache_resource(show_spinner="Loading the YOLOv8n model on first use")
def get_detector() -> YoloDetector:
    """Return a process wide cached detector. Loads weights once on first call."""
    return YoloDetector()


@st.cache_resource(show_spinner="Loading the fine-tuned rickshaw model on first use")
def get_finetuned_detector():
    """Return the separately cached fine-tuned detector."""
    return detector.build_detector(config.FINETUNED_MODEL_KEY)


@st.cache_resource(show_spinner="Loading the comparison models on first use")
def get_reliability_detectors() -> list:
    """Return one cached detector per enabled default-pipeline model."""
    return [
        detector.build_detector(key)
        for key in config.load_enabled_model_keys()
    ]


def _render_sidebar():
    """Draw the sidebar controls and return the current selections."""
    selected_classes = st.sidebar.multiselect(
        "Classes to count",
        options=list(config.TARGET_CLASS_NAMES),
        default=list(config.TARGET_CLASS_NAMES),
    )
    confidence_threshold = st.sidebar.slider(
        "Confidence threshold",
        min_value=float(config.MIN_CONFIDENCE),
        max_value=float(config.MAX_CONFIDENCE),
        value=float(config.DEFAULT_CONFIDENCE),
        step=0.05,
        help="Detections below this score are discarded. Range 0.05 to 0.95.",
    )
    return selected_classes, confidence_threshold


def _render_limitations() -> None:
    """Show the persistent, honest limitations expander."""
    with st.sidebar.expander("Limitations", expanded=False):
        st.markdown(
            "\n".join(
                [
                    "* Occlusion and overlap between vehicles can hide vehicles or merge "
                    "their visual evidence.",
                    "* Night scenes and glare can degrade detections.",
                    "* Small and distant vehicles may be missed.",
                    "* Rickshaws and other local vehicle types have no COCO class and may "
                    "be missed or mislabelled.",
                    "* Video tracking may assign duplicate or switched IDs, especially during "
                    "occlusion; video crossing totals may vary.",
                    "* Plate reading is opt-in and runs locally only on media the user uploads "
                    "or selects. It uses no lookups, watchlists, registries, or cross-run "
                    "vehicle matching; plate text is limited to the current run.",
                    "* Plate reading needs frontal or rear views at sufficient resolution and "
                    "fails on distant, top-down, blurred, or night footage. Default models "
                    "were built for other regions' plates and may misread local formats and "
                    "scripts. A displayed plate is not evidence of identity, "
                    "and must only be read with permission. The enlarged picture shows only "
                    "what the camera captured and is blurry when the plate is small.",
                    "* Video plate reading defaults on only when both local models are "
                    "available; it can be disabled in Video Options. Plate text and crops "
                    "remain in memory. CSV/JSON text and composite-video crops/text are "
                    "omitted unless their separate export options are enabled. The Mask "
                    "plates switch controls the live panel and any newly rendered composite.",
                    "* Video results are a demonstration, not an evaluation, and carry no "
                    "count guarantee. No provenance row is required for uploaded clips; "
                    "sample clips in data/samples/video/ still require PROVENANCE.csv.",
                    "* Uploaded video files use temporary storage for processing. History "
                    "stores only the filename, content hash, and optional source/licence note, "
                    "never the video bytes.",
                ]
            )
        )


@st.dialog(ui_copy.ABOUT_TITLE)
def _show_about_dialog() -> None:
    st.write(ui_copy.ABOUT_APP)
    st.markdown(f"**{ui_copy.ABOUT_KNOWN_LIMITS_TITLE}**")
    st.write(ui_copy.ABOUT_LIMITS)
    st.write(ui_copy.ABOUT_PRIVACY)
    st.markdown(f"**{ui_copy.ABOUT_CREDITS_TITLE}**")
    st.write(ui_copy.ABOUT_CREDITS)


def main() -> None:
    """Assemble the full dashboard."""
    _inject_ui_styles()
    with st.container(key="page_header"):
        title_col, about_col = st.columns([0.72, 0.28], vertical_alignment="center")
        with title_col:
            st.title(ui_copy.PAGE_TITLE)
        with about_col:
            if st.button(ui_copy.ABOUT_LINK, key="open_about"):
                _show_about_dialog()

    selected_classes, confidence_threshold = _render_sidebar()

    tab_labels = ["Image", "Video", "Reliability", "Check a count", "History"]
    if os.getenv("TRAFFICLENS_AUTHOR") == "1":
        tab_labels.append("Benchmark")
    previous_tab = st.session_state.get("trafficlens_dashboard_tabs")
    if previous_tab not in tab_labels:
        st.session_state["trafficlens_dashboard_tabs"] = tab_labels[0]
    tab_values = st.tabs(
        tab_labels, key="trafficlens_dashboard_tabs", on_change="rerun"
    )
    tab_image, tab_video, tab_reliability, tab_check, tab_history = tab_values[:5]
    with tab_image:
        limit_mb = config.MAX_UPLOAD_BYTES // (1024 * 1024)
        uploaded_file = st.file_uploader(
            "Upload image",
            type=list(config.ALLOWED_EXTENSIONS),
            max_upload_size=limit_mb,
            help=ui_copy.IMAGE_UPLOAD_HELP,
            key="image_upload",
        )
        st.session_state.setdefault("read_number_plates", False)
        st.session_state["read_number_plates_enabled"] = st.toggle(
            "Read number plates",
            key="read_number_plates",
            help=ui_copy.VIDEO_PLATE_TOGGLE_HELP,
        )
        if st.session_state["read_number_plates_enabled"]:
            st.selectbox(
                "Plate display mode",
                ("Masked", "Full"),
                index=0,
                key="plate_display_mode",
            )
            st.checkbox(
                "Include plate text in exports",
                value=False,
                key="include_plate_text_in_exports",
            )
        else:
            st.session_state["plate_display_mode"] = "Masked"
            st.session_state["include_plate_text_in_exports"] = False
        image_tab.render(
            uploaded_file, selected_classes, confidence_threshold,
            get_detector, get_reliability_detectors, get_finetuned_detector,
        )
    with tab_video:
        video_tab.render()
    with tab_reliability:
        sliced = st.toggle(
            "Sliced inference",
            value=False,
            key="sliced_inference",
            help="Run each model on image tiles and merge duplicate detections.",
        )
        uploaded_file = st.session_state.get("image_upload")
        reliability_tab.render(
            uploaded_file, selected_classes, confidence_threshold, sliced,
            get_reliability_detectors,
        )
    with tab_check:
        from app.ui import check_tab

        check_tab.render(get_reliability_detectors, get_finetuned_detector)
    if len(tab_values) > 5:
        with tab_values[5]:
            evaluation_tab.render()
    with tab_history:
        history_tab.render()


if __name__ == "__main__":
    main()
