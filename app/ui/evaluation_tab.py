"""Evaluation dashboard backed by the saved evaluation reports."""
from __future__ import annotations

import json
import re

import pandas as pd
import plotly.express as px
import streamlit as st

from core import config

from . import copy as ui_copy, components


_VISIBLE_COLUMNS = (
    "Item",
    "Condition",
    "Ground Truth",
    "YOLOv8n",
    "YOLOv8s",
    "Sliced Count",
    "Count Range",
    "Agreement",
    "Actual Error",
)
_COLUMN_LABELS = {
    "Item": ui_copy.EVALUATION_IMAGE,
    "Condition": ui_copy.EVALUATION_CONDITIONS,
    "Ground Truth": ui_copy.EVALUATION_COUNTED_BY_HAND,
    "Sliced Count": ui_copy.EVALUATION_WITH_SLICING,
    "Count Range": ui_copy.EVALUATION_RANGE,
    "Actual Error": ui_copy.EVALUATION_MIDPOINT_ERROR,
    "Scene": ui_copy.EVALUATION_SCENE,
    "All Vehicles Ground Truth": ui_copy.EVALUATION_ALL_VEHICLES,
    "YOLOv8n Covered Signed Error": ui_copy.EVALUATION_YOLOV8N_SIGNED_ERROR,
    "YOLOv8s Covered Signed Error": ui_copy.EVALUATION_YOLOV8S_SIGNED_ERROR,
    "YOLOv8n All Vehicles Signed Error": ui_copy.EVALUATION_YOLOV8N_ALL_SIGNED_ERROR,
    "YOLOv8s All Vehicles Signed Error": ui_copy.EVALUATION_YOLOV8S_ALL_SIGNED_ERROR,
    "Exploratory Conditions": ui_copy.EVALUATION_EXPLORATORY_CONDITIONS,
}


def _read_json(path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _read_hypothesis_statuses() -> list[tuple[str, str]]:
    path = config.RESULTS_DIR / "week3_summary.md"
    try:
        report = path.read_text(encoding="utf-8")
    except OSError:
        return []
    statuses = []
    for line in report.splitlines():
        match = re.match(
            r"^\s*-\s*(H\d+):\s*(Not tested|Not testable|Descriptive only)\b",
            line,
            flags=re.IGNORECASE,
        )
        if match:
            status = {
                "not tested": "Not tested",
                "not testable": "Not testable",
                "descriptive only": "Descriptive only",
            }[match.group(2).casefold()]
            statuses.append((match.group(1), status))
    return statuses


def _format_value(value, places: int = 1) -> str:
    if value is None or pd.isna(value):
        return ui_copy.EVALUATION_NOT_AVAILABLE
    try:
        return f"{float(value):.{places}f}"
    except (TypeError, ValueError):
        return str(value)


def _visible_table(table: pd.DataFrame, more_columns: bool) -> pd.DataFrame:
    columns = [
        column for column in _VISIBLE_COLUMNS
        if column in table.columns
    ]
    if more_columns:
        columns.extend(
            column for column in table.columns
            if column not in columns
        )
    display = table.loc[:, columns].rename(columns=_COLUMN_LABELS)
    if ui_copy.EVALUATION_CONDITIONS in display.columns:
        display[ui_copy.EVALUATION_CONDITIONS] = (
            display[ui_copy.EVALUATION_CONDITIONS]
            .fillna("")
            .astype(str)
            .str.replace(r"\s*;\s*", " · ", regex=True)
        )
    return display


def _table_column_config(table: pd.DataFrame) -> dict:
    config_map = {}
    source_by_label = {label: source for source, label in _COLUMN_LABELS.items()}
    for column in table.columns:
        source = source_by_label.get(column, column)
        if source in {"Agreement", "Actual Error"}:
            config_map[column] = st.column_config.NumberColumn(
                column,
                help=(
                    ui_copy.EVALUATION_MIDPOINT_ERROR_HELP
                    if source == "Actual Error" else None
                ),
                format="%.1f",
                width="small",
            )
        elif source in {"Ground Truth", "YOLOv8n", "YOLOv8s", "Sliced Count"} or (
            "Error" in source or source == "All Vehicles Ground Truth"
        ):
            config_map[column] = st.column_config.NumberColumn(
                column,
                format="%.1f" if "Error" in source else "%d",
                width="small",
            )
        else:
            config_map[column] = st.column_config.TextColumn(
                column,
                width="small",
            )
    return config_map


def _render_model_cards(summary: dict, table: pd.DataFrame) -> None:
    model_stats = summary.get("model_mae") or {}
    if not model_stats:
        st.caption(ui_copy.EVALUATION_NOT_AVAILABLE)
        return
    scene_count = (
        int(table["Scene"].dropna().nunique())
        if "Scene" in table.columns else None
    )
    columns = st.columns(len(model_stats))
    for column, (model, targets) in zip(columns, model_stats.items()):
        covered = (targets or {}).get("covered") or {}
        interval = covered.get("ci95")
        with column:
            with st.container(border=True):
                st.markdown(f"**{model}**")
                st.metric(
                    ui_copy.EVALUATION_MEAN_ABSOLUTE_ERROR,
                    _format_value(covered.get("mae")),
                )
                stats = st.columns(3)
                stats[0].metric(ui_copy.EVALUATION_BIAS, _format_value(covered.get("bias")))
                stats[1].metric(
                    ui_copy.EVALUATION_IMAGES,
                    str(covered.get("n", ui_copy.EVALUATION_NOT_AVAILABLE)),
                )
                stats[2].metric(
                    ui_copy.EVALUATION_SCENES,
                    str(scene_count if scene_count is not None else ui_copy.EVALUATION_NOT_AVAILABLE),
                )
                if interval and len(interval) == 2 and interval[0] is not None:
                    st.caption(
                        f"{ui_copy.EVALUATION_INTERVAL}: "
                        f"{_format_value(interval[0])}–{_format_value(interval[1])}"
                    )


def _condition_frame(summary: dict) -> pd.DataFrame:
    rows = []
    detail = summary.get("condition_detail") or {}
    for condition, models in (summary.get("condition_mae") or {}).items():
        image_count = (detail.get(condition) or {}).get("n_images")
        for model, stats in models.items():
            rows.append({
                ui_copy.EVALUATION_CONDITIONS: condition,
                ui_copy.EVALUATION_MODEL: model,
                ui_copy.EVALUATION_MAE: stats.get("mae"),
                ui_copy.EVALUATION_IMAGES: image_count or stats.get("n"),
                ui_copy.EVALUATION_COUNT_LABEL: (
                    f"{image_count or stats.get('n')} {ui_copy.EVALUATION_IMAGES.lower()}"
                    if image_count is not None or stats.get("n") is not None
                    else ui_copy.EVALUATION_NOT_AVAILABLE
                ),
            })
    return pd.DataFrame(rows)


def _is_exploratory(summary: dict, condition: str, count: int) -> bool:
    detail = (summary.get("condition_detail") or {}).get(condition) or {}
    flag = detail.get("exploratory")
    if isinstance(flag, bool):
        return flag
    threshold = summary.get("exploratory_min_images")
    return isinstance(threshold, (int, float)) and count < threshold


def _render_condition_chart(summary: dict) -> None:
    frame = _condition_frame(summary)
    if frame.empty:
        st.caption(ui_copy.EVALUATION_NOT_AVAILABLE)
        return
    counts = frame.groupby(ui_copy.EVALUATION_CONDITIONS)[ui_copy.EVALUATION_IMAGES].first()
    for condition, count in counts.items():
        condition_col, status_col = st.columns([0.78, 0.22])
        condition_col.markdown(f"**{condition}** · {count} {ui_copy.EVALUATION_IMAGES.lower()}")
        if _is_exploratory(summary, condition, count):
            status_col.markdown(
                f'<span class="tl-status-chip tl-status-chip--warning">'
                f'{ui_copy.EVALUATION_EXPLORATORY}</span>',
                unsafe_allow_html=True,
            )
    figure = px.bar(
        frame,
        x=ui_copy.EVALUATION_MAE,
        y=ui_copy.EVALUATION_CONDITIONS,
        color=ui_copy.EVALUATION_MODEL,
        barmode="group",
        orientation="h",
        text=ui_copy.EVALUATION_COUNT_LABEL,
        custom_data=[ui_copy.EVALUATION_IMAGES],
    )
    figure.update_traces(
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y}<br>%{fullData.name}: %{x:.1f}<br>%{customdata[0]} images<extra></extra>",
    )
    figure.update_layout(
        height=max(240, len(counts) * 62),
        margin={"l": 8, "r": 90, "t": 8, "b": 12},
        xaxis_title=ui_copy.EVALUATION_MEAN_ABSOLUTE_ERROR,
        yaxis_title=None,
        legend_title=None,
    )
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


def _render_labeller_card(summary: dict) -> None:
    labeller = summary.get("labeller_passes") or {}
    value = labeller.get("covered_mean_abs_difference")
    interval = labeller.get("covered_ci95")
    if value is None:
        st.caption(ui_copy.EVALUATION_NOT_AVAILABLE)
        return
    with st.container(border=True):
        st.markdown(f"**{ui_copy.EVALUATION_LABELLER_CONSISTENCY}**")
        st.metric(
            ui_copy.EVALUATION_MEAN_ABSOLUTE_DIFFERENCE,
            _format_value(value),
            help=ui_copy.EVALUATION_LABELLER_HELP,
        )
        if interval and len(interval) == 2 and interval[0] is not None:
            st.caption(
                f"{ui_copy.EVALUATION_INTERVAL}: "
                f"{_format_value(interval[0])}–{_format_value(interval[1])}"
            )
        st.write(ui_copy.EVALUATION_LABELLER_EXPLANATION.format(
            images=labeller.get("items_both_passes", ui_copy.EVALUATION_NOT_AVAILABLE)
        ))


def _render_hypotheses() -> None:
    statuses = _read_hypothesis_statuses()
    if not statuses:
        st.caption(ui_copy.EVALUATION_NOT_AVAILABLE)
        return
    columns = st.columns(len(statuses))
    for column, (hypothesis, status) in zip(columns, statuses):
        with column:
            components.status_chip(f"{hypothesis} · {status}", "warning")


def _render_development_section() -> None:
    report = _read_json(config.RESULTS_DIR / "finetuned_summary.json")
    development = report.get("development_first_pass") or {}
    if not development:
        return
    with st.expander(ui_copy.EVALUATION_DEVELOPMENT_TITLE, expanded=False):
        st.caption(ui_copy.EVALUATION_DEVELOPMENT_NOTE)
        columns = st.columns(len(development))
        for column, (model, result) in zip(columns, development.items()):
            covered = ((result or {}).get("metrics") or {}).get("covered_total") or {}
            absolute = covered.get("absolute_error") or {}
            signed = covered.get("signed_error") or {}
            with column:
                with st.container(border=True):
                    st.markdown(f"**{model}**")
                    st.metric(
                        ui_copy.EVALUATION_MEAN_ABSOLUTE_ERROR,
                        _format_value(absolute.get("mean")),
                    )
                    st.caption(
                        f"{ui_copy.EVALUATION_BIAS}: {_format_value(signed.get('mean'))} · "
                        f"{absolute.get('n_images', ui_copy.EVALUATION_NOT_AVAILABLE)} "
                        f"{ui_copy.EVALUATION_IMAGES.lower()}"
                    )


def render() -> None:
    table_path = config.EVALUATION_TABLE_CSV
    table_summary = _read_json(config.EVALUATION_SUMMARY_JSON)
    try:
        table = pd.read_csv(table_path) if table_path.exists() else pd.DataFrame()
    except (OSError, pd.errors.ParserError):
        table = pd.DataFrame()
    if table.empty or not table_summary:
        st.write(ui_copy.EVALUATION_EMPTY)
        return

    items = table_summary.get("items") or {}
    evaluated = items.get("evaluated", len(table))
    labelled = items.get("labelled_outside_development")
    minimum_match = re.search(
        r"fewer than\s+(\d+)",
        str(table_summary.get("warning") or ""),
        flags=re.IGNORECASE,
    )
    provisional_minimum = int(minimum_match.group(1)) if minimum_match else None
    provisional = ""
    if (
        labelled is not None
        and provisional_minimum is not None
        and labelled < provisional_minimum
    ):
        provisional = ui_copy.EVALUATION_PROVISIONAL
    banner = ui_copy.EVALUATION_BANNER.format(
        images=evaluated,
        provisional=provisional,
    )
    components.banner(banner, "warning")

    st.markdown(f"### {ui_copy.EVALUATION_ERROR_BY_MODEL}")
    _render_model_cards(table_summary, table)

    left, right = st.columns([1, 1])
    with left:
        _render_labeller_card(table_summary)
    with right:
        with st.container(border=True):
            st.markdown(f"**{ui_copy.EVALUATION_HYPOTHESES}**")
            _render_hypotheses()

    with st.container(border=True):
        st.markdown(f"**{ui_copy.EVALUATION_ERROR_BY_CONDITION}**")
        _render_condition_chart(table_summary)

    with st.expander(ui_copy.EVALUATION_DETAILS_TITLE, expanded=False):
        more_columns = st.toggle(
            ui_copy.EVALUATION_MORE_COLUMNS,
            value=False,
            key="evaluation_more_columns",
        )
        display_table = _visible_table(table, more_columns)
        csv_table = table.rename(columns=_COLUMN_LABELS)
        st.download_button(
            ui_copy.EVALUATION_DOWNLOAD_CSV,
            data=csv_table.to_csv(index=False).encode("utf-8"),
            file_name=ui_copy.EVALUATION_CSV_FILE,
            mime="text/csv",
            key="evaluation_download_csv",
        )
        st.dataframe(
            display_table,
            width="stretch",
            height=420,
            hide_index=True,
            column_config=_table_column_config(
                _visible_table(table, more_columns)
            ),
        )

    _render_development_section()
