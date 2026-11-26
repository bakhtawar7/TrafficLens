"""Browsable local history of image counts and reliability runs."""
from __future__ import annotations

import io
import json

import pandas as pd
import streamlit as st

from core import config, history

def _open_check_tab(run_id: str, kind: str) -> None:
    selected_source = f"{kind}:{run_id}"
    st.session_state["check_selected_source"] = selected_source
    st.session_state["check_source_selector"] = selected_source
    st.session_state["check_source_user_selected"] = True
    st.session_state["trafficlens_dashboard_tabs"] = "Check a count"


def _render_run_detail(run: dict) -> None:
    st.markdown("#### Run details")
    st.write(
        {
            "Run": run["id"],
            "Timestamp (UTC)": run["timestamp_utc"],
            "Filename": run["input_filename"],
            "Image SHA-256": run["image_sha256"],
            "Dimensions": f"{run['width']} x {run['height']}",
            "Settings SHA-256": run["settings_sha256"],
            "Mode": run["mode"],
            "Classes": ", ".join(json.loads(run["selected_classes"])),
            "Threshold": run["threshold"],
            "Rickshaw-aware mode": "On" if run["rickshaw_mode"] else "Off",
        }
    )
    results = run.get("model_results", [])
    if results:
        rows = []
        for result in results:
            rows.append(
                {
                    "Model": result["model"],
                    "Total": result["total_count"],
                    "Counts by class": json.loads(result["counts_by_class"]),
                    "Inference (ms)": result["inference_ms"],
                    "Weights SHA-256": result["weights_sha256"],
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    if run.get("flag_status") is not None:
        st.write(
            {
                "Count range": (
                    None if run["count_range_min"] is None
                    else f"{run['count_range_min']}-{run['count_range_max']}"
                ),
                "Count agreement": run["agreement_count"],
                "Box agreement": run["agreement_box"],
                "Flag": run["flag_status"],
                "Flag source": run["flag_source"],
                "Predicted error": run["predicted_error"],
            }
        )


def _render_history_browser() -> None:
    st.markdown("#### Stored runs")
    left, right = st.columns(2)
    input_filter = left.text_input("Filter by filename", key="history_filename_filter")
    model_filter = right.text_input("Filter by model", key="history_model_filter")
    try:
        runs = history.list_runs(input_filter=input_filter, model_filter=model_filter)
    except history.HistoryStoreError as error:
        st.warning(
            f"History is unavailable ({error}). Counting remains available; check "
            "database permissions and close other database users."
        )
        return

    if not runs:
        st.info("No matching image runs are stored yet.")
    else:
        table = pd.DataFrame(
            [
                {
                    "Timestamp (UTC)": run["timestamp_utc"],
                    "Filename": run["input_filename"],
                    "Mode": run["mode"],
                    "Rickshaw mode": "On" if run["rickshaw_mode"] else "Off",
                    "Flag": run["flag_status"] or "not recorded",
                    "Run ID": run["id"],
                }
                for run in runs
            ]
        )
        st.dataframe(table, width="stretch", hide_index=True)
        for run in runs:
            st.button(
                "Check count",
                key=f"history_check_image_{run['id']}",
                on_click=_open_check_tab,
                args=(run["id"], "image"),
            )
        selected_id = st.selectbox(
            "View run details",
            options=[run["id"] for run in runs],
            key="history_view_run_id",
            format_func=lambda value: next(
                f"{item['timestamp_utc']} | {item['input_filename']} | {value[:8]}"
                for item in runs if item["id"] == value
            ),
        )
        if selected_id:
            try:
                selected = history.get_run(selected_id)
                if selected is not None:
                    _render_run_detail(selected)
            except history.HistoryStoreError as error:
                st.warning(f"The selected run could not be loaded: {error}")

        try:
            export_rows = history.export_rows()
            buffer = io.StringIO(newline="")
            if export_rows:
                pd.DataFrame(export_rows).to_csv(buffer, index=False)
            st.download_button(
                "Export history as CSV",
                data=buffer.getvalue().encode("utf-8"),
                file_name="trafficlens_history.csv",
                mime="text/csv",
                width="content",
            )
        except history.HistoryStoreError as error:
            st.warning(f"History export is unavailable: {error}")

        st.markdown("#### Delete history")
        delete_id = st.selectbox(
            "Select a run to delete",
            options=[run["id"] for run in runs],
            key="history_delete_id",
            format_func=lambda value: next(
                f"{item['input_filename']} | {value[:8]}"
                for item in runs if item["id"] == value
            ),
        )
        confirm_delete = st.checkbox(
            "Confirm deletion of the selected run", key="history_confirm_delete"
        )
        if st.button("Delete selected run", disabled=not confirm_delete):
            try:
                history.delete_run(delete_id)
                st.session_state["history_confirm_delete"] = False
                st.rerun()
            except history.HistoryStoreError as error:
                st.error(f"Could not delete the run: {error}")

    st.markdown("#### Stored video runs")
    try:
        video_runs = history.list_video_runs()
    except history.HistoryStoreError as error:
        st.warning(f"Video history is unavailable: {error}")
        video_runs = []
    if video_runs:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Timestamp (UTC)": run["timestamp_utc"],
                        "Filename": run["input_filename"],
                        "Run ID": run["id"],
                    }
                    for run in video_runs
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        for run in video_runs:
            st.button(
                "Check count",
                key=f"history_check_video_{run['id']}",
                on_click=_open_check_tab,
                args=(run["id"], "video"),
            )
    else:
        st.info("No video runs are stored yet.")

    confirm_clear = st.checkbox(
        "Confirm that all local run history should be permanently cleared",
        key="history_confirm_clear",
    )
    if st.button("Clear history", disabled=not confirm_clear):
        try:
            history.clear_history()
            st.session_state["history_confirm_clear"] = False
            st.rerun()
        except history.HistoryStoreError as error:
            st.error(f"Could not clear history: {error}")


def render() -> None:
    """Render run history and navigation to user checks."""
    st.markdown("### History")
    st.caption(
        "Local history stores uploaded filenames and run metadata. "
        "Image bytes are never stored."
    )
    st.caption(f"Database file: `{config.HISTORY_DB.name}`")
    _render_history_browser()
