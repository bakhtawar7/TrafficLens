"""TrafficLens Streamlit entry point.

Builds the global settings and five-tab shell, then delegates each tab to its renderer. The detector is cached with
``st.cache_resource`` so moving the confidence slider never reloads the model.

Run from the project root with: ``streamlit run app/main.py``.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

# Ensure the project root is importable no matter how Streamlit is launched.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from core import dataset, evaluation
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
                    "* The optional fine-tuned rickshaw detector is a one-class pilot, "
                    "not a replacement for pretrained vehicle counts; its training-data "
                    "licence and citation were not provided.",
                    "* The fine-tuned detector overlaps with part of the test set; "
                    "overlapping images are excluded from its evaluation.",
                    "* Video tracking may assign duplicate or switched IDs, especially during "
                    "occlusion; video crossing totals can therefore be wrong.",
                    "* Plate reading is opt-in and runs locally only on media the user uploads "
                    "or selects. It uses no lookups, watchlists, registries, or cross-run "
                    "vehicle matching; plate text is limited to the current run.",
                    "* Plate reading needs frontal or rear views at sufficient resolution and "
                    "fails on distant, top-down, blurred, or night footage. Default models "
                    "were built for other regions' plates and may misread local formats and "
                    "scripts. A displayed plate may be wrong, is not evidence of identity, "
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
                    "* Results come from pretrained models applied to public Dhaka road "
                    "imagery; model outputs are not ground truth.",
                    "* Some dataset labels and annotation-referenced analyses are provisional "
                    "and unverified.",
                    "* Reliability signals are measured, but are not shown to predict error "
                    "unless the evaluation demonstrates that relationship.",
                    "* Only models from one architecture family are compared, so agreement "
                    "between them is weaker evidence of reliability than agreement across "
                    "families.",
                ]
            )
        )


def _render_pilot_context() -> None:
    """Keep provenance, human-pass consistency, and fine-tuned status visible."""
    try:
        labels = evaluation.load_labels(config.LABELS_CSV)
        paired = [
            (item, data)
            for item, data in labels.items()
            if data.get("pass1") is not None and data.get("pass2") is not None
        ]
        sources = {
            dataset.parse_item_number(row.get("item_id", "")): row
            for row in csv.DictReader(
                config.SOURCES_CSV.open(encoding="utf-8-sig", newline="")
            )
        }
        differences = [
            (
                abs(
                    sum(int(data["pass1"].get(name, 0)) for name in config.LABEL_CLASS_NAMES)
                    - sum(int(data["pass2"].get(name, 0)) for name in config.LABEL_CLASS_NAMES)
                ),
                str(sources.get(item, {}).get("scene") or item),
            )
            for item, data in paired
        ]
        if differences:
            values = [value for value, _ in differences]
            scenes = [scene for _, scene in differences]
            consistency_ci = evaluation.cluster_bootstrap_ci(
                values, scenes, samples=2000, seed=config.SEED
            )
            consistency = (
                f"Human pass consistency: mean absolute total-count difference "
                f"{sum(values) / len(values):.2f} vehicles across {len(values)} paired "
                f"images ({len(set(scenes))} scenes); 95% scene-bootstrap interval "
                f"[{consistency_ci[0]:.2f}, {consistency_ci[1]:.2f}]."
            )
        else:
            consistency = "Human pass consistency is not available from the current labels."
        fine_summary_path = config.RESULTS_DIR / "finetuned_summary.json"
        if fine_summary_path.is_file():
            fine_summary = json.loads(fine_summary_path.read_text(encoding="utf-8"))
            contamination = fine_summary.get("contamination", {})
            evaluation_status = (
                f"The optional fine-tuned model has a separate pilot evaluation "
                f"(n={fine_summary.get('evaluation_first_pass_n', 'unknown')} labelled "
                f"evaluation images); {contamination.get('overlap_count', 'unknown')} of "
                f"{contamination.get('test_image_count', 'unknown')} test images overlap "
                "training data and are excluded."
            )
        else:
            evaluation_status = (
                "The optional fine-tuned model is separate; its pilot evaluation and "
                "contamination status are unavailable until results are generated."
            )
    except (OSError, ValueError, KeyError) as error:
        consistency = f"Human pass consistency could not be loaded ({error})."
        evaluation_status = "Fine-tuned pilot evaluation and contamination status unavailable."
    st.caption(
        "Results are a pilot on Dhaka imagery. "
        + consistency
        + " "
        + evaluation_status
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

    tab_image, tab_video, tab_reliability, tab_evaluation, tab_history = st.tabs(
        ["Image", "Video", "Reliability", "Evaluation", "History"]
    )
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
    with tab_evaluation:
        evaluation_tab.render()
    with tab_history:
        history_tab.render()


if __name__ == "__main__":
    main()
