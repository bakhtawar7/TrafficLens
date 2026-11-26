"""Blind, user-reported count checks for image and video runs."""
from __future__ import annotations

import hashlib
import io
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import pandas as pd
import plotly.express as px
import streamlit as st

from core import annotate, config, counting, history, settings, validation
from core.checks import CHECK_CATEGORIES, aggregate_checks, compare_counts
from core.video_counting import (
    VideoProcessingError,
    load_pipeline_model_key,
    validate_video_file,
)

from . import components, copy as ui_copy


def _source_token(kind: str, run_id: str) -> str:
    return f"{kind}:{run_id}"


def _source_label(token: str, sources: dict[str, dict[str, Any]]) -> str:
    if token == "latest":
        return ui_copy.CHECK_LATEST_SOURCE
    if token == "new_image":
        return ui_copy.CHECK_NEW_IMAGE_SOURCE
    source = sources[token]
    return f"{source['input_filename']} · {source['timestamp_utc']}"


def _mark_source_selection() -> None:
    st.session_state["check_source_user_selected"] = True


def _history_sources() -> dict[str, dict[str, Any]]:
    sources: dict[str, dict[str, Any]] = {}
    try:
        for kind, runs in (
            ("image", history.list_runs()),
            ("video", history.list_video_runs()),
        ):
            for run in runs:
                token = _source_token(kind, run["id"])
                sources[token] = {
                    "id": run["id"],
                    "timestamp_utc": run["timestamp_utc"],
                    "input_filename": run["input_filename"],
                    "kind": kind,
                }
    except history.HistoryStoreError as error:
        st.error(f"Saved runs could not be loaded: {error}")
    return sources


def _check_settings(rickshaw_mode: bool) -> tuple[dict[str, Any], str]:
    frozen = settings.load_settings(config.FINAL_SETTINGS_JSON)
    digest_parts = [
        config.FINAL_SETTINGS_JSON.read_bytes(),
        config.PIPELINE_MODELS_JSON.read_bytes(),
    ]
    if rickshaw_mode:
        digest_parts.append(config.FINETUNED_SETTINGS_JSON.read_bytes())
    digest = hashlib.sha256(b"|".join(digest_parts)).hexdigest()
    return frozen, digest


def _run_image_models(
    image_bgr,
    get_detectors: Callable[[], list],
    get_finetuned_detector: Callable[[], Any],
    *,
    rickshaw_mode: bool,
) -> tuple[list[dict[str, Any]], list]:
    frozen, _ = _check_settings(rickshaw_mode)
    enabled_keys = config.load_enabled_model_keys()
    enabled = {key: config.MODEL_REGISTRY[key] for key in enabled_keys}
    models = {
        model.name: model
        for model in get_detectors()
        if any(spec.display_name == model.name for spec in enabled.values())
    }
    results: list[dict[str, Any]] = []
    detections = []
    for model_key in enabled_keys:
        spec = enabled[model_key]
        model = models.get(spec.display_name)
        if model is None:
            raise RuntimeError(f"The enabled detector {spec.display_name} is unavailable.")
        model_settings = frozen.get("models", {}).get(model_key)
        if not model_settings:
            raise ValueError(f"Frozen settings do not include {model_key}.")
        threshold = float(model_settings["confidence"])
        started = time.perf_counter()
        try:
            raw = model.detect(
                image_bgr,
                threshold,
                input_size=model_settings.get("input_size"),
                nms_iou=(
                    model_settings.get("nms_iou")
                    if model_settings.get("uses_nms")
                    else None
                ),
            )
        except Exception as error:
            raise RuntimeError(
                f"{spec.display_name} could not process this image: {error}"
            ) from error
        counts = counting.count_by_class(
            counting.filter_by_classes(raw, list(config.TARGET_CLASS_NAMES)),
            list(config.TARGET_CLASS_NAMES),
        )
        results.append(
            {
                "model": spec.display_name,
                "counts_by_class": counts,
                "rickshaw_only": False,
                "inference_ms": (time.perf_counter() - started) * 1000.0,
            }
        )
        detections.extend(raw)

    if rickshaw_mode:
        fine_settings = json.loads(
            config.FINETUNED_SETTINGS_JSON.read_text(encoding="utf-8")
        )
        model = get_finetuned_detector()
        started = time.perf_counter()
        try:
            fine_detections = model.detect(
                image_bgr,
                float(fine_settings["confidence"]),
                input_size=int(fine_settings["input_size"]),
                nms_iou=(
                    float(fine_settings["nms_iou"])
                    if fine_settings.get("uses_nms")
                    else None
                ),
            )
        except Exception as error:
            raise RuntimeError(
                f"{config.FINETUNED_MODEL_DISPLAY_NAME} could not process this image: "
                f"{error}"
            ) from error
        counts = counting.count_by_class(
            counting.filter_by_classes(fine_detections, ["rickshaw"]),
            ["rickshaw"],
        )
        results.append(
            {
                "model": config.FINETUNED_MODEL_DISPLAY_NAME,
                "counts_by_class": counts,
                "rickshaw_only": True,
                "inference_ms": (time.perf_counter() - started) * 1000.0,
            }
        )
        detections.extend(fine_detections)
    return results, detections


def _record_check_run(
    filename: str,
    image_bytes: bytes,
    image_bgr,
    model_results: list[dict[str, Any]],
    rickshaw_mode: bool,
    settings_hash: str,
) -> str:
    write = history.record_run(
        {
            "input_filename": filename,
            "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
            "width": int(image_bgr.shape[1]),
            "height": int(image_bgr.shape[0]),
            "settings_sha256": settings_hash,
            "mode": "check",
            "selected_classes": list(CHECK_CATEGORIES),
            "threshold": config.DEFAULT_CONFIDENCE,
            "rickshaw_mode": rickshaw_mode,
        },
        [
            {
                "model": item["model"],
                "weights_sha256": next(
                    (
                        spec.weights_sha256
                        for spec in config.MODEL_REGISTRY.values()
                        if spec.display_name == item["model"]
                    ),
                    None,
                ),
                "total_count": sum(item["counts_by_class"].values()),
                "counts_by_class": item["counts_by_class"],
                "inference_ms": float(item.get("inference_ms", 0.0)),
            }
            for item in model_results
        ],
    )
    return write.run_id


def _video_frame(data: bytes, filename: str, start_s: float):
    with tempfile.TemporaryDirectory(prefix="trafficlens_check_") as folder:
        path = Path(folder) / Path(filename).name
        path.write_bytes(data)
        validate_video_file(path)
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise validation.TrafficLensInputError(
                "The uploaded video could not be opened."
            )
        try:
            capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, start_s) * 1000)
            ok, frame = capture.read()
        finally:
            capture.release()
    if not ok or frame is None:
        raise validation.TrafficLensInputError(
            "A representative frame could not be read from this video."
        )
    return frame


def _load_saved_source(
    token: str,
    metadata: dict[str, Any],
    get_detectors: Callable[[], list],
) -> dict[str, Any] | None:
    kind, run_id = token.split(":", maxsplit=1)
    try:
        source = history.get_check_run(run_id, kind)
    except history.HistoryStoreError as error:
        st.error(f"The selected run could not be loaded: {error}")
        return None
    if source is None:
        st.error("The selected run is no longer available.")
        return None
    if not source["model_results"]:
        st.info(ui_copy.CHECK_OLD_VIDEO_COUNTS)
        return None
    upload_label = (
        ui_copy.CHECK_IMAGE_UPLOAD
        if kind == "image"
        else ui_copy.CHECK_VIDEO_UPLOAD
    )
    upload_types = (
        list(config.ALLOWED_EXTENSIONS)
        if kind == "image"
        else [extension.lstrip(".") for extension in config.ALLOWED_VIDEO_EXTENSIONS]
    )
    upload = st.file_uploader(
        upload_label,
        type=upload_types,
        max_upload_size=(
            config.MAX_UPLOAD_BYTES
            if kind == "image"
            else config.MAX_VIDEO_UPLOAD_BYTES
        ) // (1024 * 1024),
        key=f"check_saved_upload_{kind}_{run_id}",
    )
    if upload is None:
        st.info(ui_copy.CHECK_MEDIA_UNAVAILABLE)
        return None
    data = upload.getvalue()
    if hashlib.sha256(data).hexdigest() != source["media_sha256"]:
        st.error(ui_copy.CHECK_SOURCE_MISMATCH)
        return None
    try:
        if kind == "image":
            validation.validate_image_input(upload.name, data)
            image_bgr = validation.decode_image(data)
            detections = []
        else:
            image_bgr = _video_frame(
                data, upload.name, float(source.get("start_s") or 0.0)
            )
            detections = []
    except (
        validation.TrafficLensInputError,
        VideoProcessingError,
        OSError,
    ) as error:
        st.error(f"The uploaded media could not be read: {error}")
        return None
    return {
        **source,
        "frame_bgr": image_bgr,
        "detections": detections,
        "metadata": metadata,
        "get_detectors": get_detectors,
    }


def _load_new_image(
    upload,
    get_detectors: Callable[[], list],
    get_finetuned_detector: Callable[[], Any],
    *,
    rickshaw_mode: bool,
) -> dict[str, Any] | None:
    if upload is None:
        return None
    data = upload.getvalue()
    run_id = None
    try:
        validation.validate_image_input(upload.name, data)
        image_bgr = validation.decode_image(data)
        model_results, detections = _run_image_models(
            image_bgr,
            get_detectors,
            get_finetuned_detector,
            rickshaw_mode=rickshaw_mode,
        )
        _, settings_hash = _check_settings(rickshaw_mode)
    except (
        validation.TrafficLensInputError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as error:
        st.error(f"The image could not be processed: {error}")
        return None
    try:
        run_id = _record_check_run(
            upload.name,
            data,
            image_bgr,
            model_results,
            rickshaw_mode,
            settings_hash,
        )
    except history.HistoryStoreError as error:
        st.error(f"The image was processed, but its run could not be saved: {error}")
    return {
        "id": run_id,
        "kind": "image",
        "run_id": run_id,
        "input_filename": upload.name,
        "media_sha256": hashlib.sha256(data).hexdigest(),
        "frame_bgr": image_bgr,
        "model_results": model_results,
        "detections": detections,
        "rickshaw_mode": rickshaw_mode,
    }


def _load_latest_source(
    latest: dict[str, Any],
    get_detectors: Callable[[], list],
) -> dict[str, Any] | None:
    source = dict(latest)
    source["id"] = source.get("run_id") or "latest"
    if source.get("frame_bgr") is None:
        upload = st.file_uploader(
            ui_copy.CHECK_VIDEO_UPLOAD,
            type=[
                extension.lstrip(".")
                for extension in config.ALLOWED_VIDEO_EXTENSIONS
            ],
            key=f"check_latest_video_{source.get('media_sha256', 'latest')}",
        )
        if upload is None:
            st.info(ui_copy.CHECK_MEDIA_UNAVAILABLE)
            return None
        data = upload.getvalue()
        if hashlib.sha256(data).hexdigest() != source["media_sha256"]:
            st.error(ui_copy.CHECK_SOURCE_MISMATCH)
            return None
        try:
            source["frame_bgr"] = _video_frame(
                data, upload.name, float(source.get("start_s") or 0.0)
            )
        except (VideoProcessingError, OSError) as error:
            st.error(f"The uploaded video could not be read: {error}")
            return None
    source["get_detectors"] = get_detectors
    return source


def _image_for_display(source: dict[str, Any], show_detections: bool):
    image_bgr = source["frame_bgr"]
    detections = source.get("detections") or []
    if show_detections and not detections:
        try:
            if source["kind"] == "video":
                model_key = load_pipeline_model_key()
                model = next(
                    item
                    for item in source["get_detectors"]()
                    if item.name == config.MODEL_REGISTRY[model_key].display_name
                )
                model_settings = settings.load_settings(
                    config.FINAL_SETTINGS_JSON
                )["models"][model_key]
                detections = model.detect(
                    image_bgr,
                    float(model_settings["confidence"]),
                    input_size=model_settings.get("input_size"),
                    nms_iou=(
                        model_settings.get("nms_iou")
                        if model_settings.get("uses_nms")
                        else None
                    ),
                )
            else:
                _, detections = _run_image_models(
                    image_bgr,
                    source["get_detectors"],
                    lambda: None,
                    rickshaw_mode=False,
                )
        except Exception as error:
            st.error(f"Detections could not be displayed: {error}")
            return image_bgr
    return annotate.annotate(image_bgr, detections) if show_detections else image_bgr


def _format_difference(value: int | None) -> str:
    return "" if value is None else f"{value:+d}"


def _comparison_table(comparison: dict[str, Any]) -> pd.DataFrame:
    model_names = [
        item["model"] for item in comparison["totals"]["models"]
    ]
    columns = ["Category", ui_copy.CHECK_YOUR_COUNT, *model_names]
    columns.extend(f"{name} {ui_copy.CHECK_DIFFERENCE}" for name in model_names)
    rows = []
    for category in comparison["categories"]:
        row = {
            "Category": category["category"].title(),
            ui_copy.CHECK_YOUR_COUNT: (
                category["your_count"]
            ),
        }
        for model in model_names:
            row[model] = category.get(model, 0)
            row[f"{model} {ui_copy.CHECK_DIFFERENCE}"] = _format_difference(
                category.get(f"{model} difference")
            )
        rows.append(row)
    for key, label in (
        ("covered", ui_copy.CHECK_COVERED_TOTAL),
        ("all", ui_copy.CHECK_ALL_TOTAL),
    ):
        totals = comparison["totals"][key]
        row = {
            "Category": label,
            ui_copy.CHECK_YOUR_COUNT: totals["your_count"],
        }
        for item in comparison["totals"]["models"]:
            row[item["model"]] = item[
                "covered_count" if key == "covered" else "all_count"
            ]
            row[f"{item['model']} {ui_copy.CHECK_DIFFERENCE}"] = _format_difference(
                item["covered_difference"] if key == "covered"
                else item["all_difference"]
            )
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def _render_comparison(comparison: dict[str, Any]) -> None:
    st.dataframe(
        _comparison_table(comparison),
        width="stretch",
        hide_index=True,
    )
    if not comparison["answered_categories"]:
        st.info("Enter a count that is not marked Not sure to compare totals.")
        return
    for item in comparison["totals"]["models"]:
        difference = item["all_difference"]
        if difference < 0:
            sentence = (
                f"{item['model']} counted {abs(difference)} fewer vehicles than you."
            )
        elif difference > 0:
            sentence = (
                f"{item['model']} counted {difference} more vehicles than you."
            )
        else:
            sentence = f"{item['model']} counted the same number of vehicles as you."
        st.write(sentence)
    range_result = comparison["range"]
    if range_result["inside"] is not None:
        st.write(
            ui_copy.CHECK_RANGE_INSIDE
            if range_result["inside"]
            else ui_copy.CHECK_RANGE_OUTSIDE
        )
    elif len(comparison["totals"]["models"]) >= 2:
        st.caption(ui_copy.CHECK_RANGE_INCOMPLETE)
    else:
        st.caption(ui_copy.CHECK_RANGE_UNAVAILABLE)

    chart_rows = [
        {"Model": item["model"], "Difference": item["all_difference"]}
        for item in comparison["totals"]["models"]
    ]
    if chart_rows:
        figure = px.bar(
            pd.DataFrame(chart_rows),
            x="Difference",
            y="Model",
            orientation="h",
            color="Difference",
            color_continuous_scale=["#4FC3F7", "#F5A623", "#FF8A65"],
        )
        figure.add_vline(x=0, line_color="#E8EEF7", line_width=1)
        figure.update_layout(
            height=max(120, 48 * len(chart_rows)),
            margin=dict(l=8, r=8, t=8, b=8),
            coloraxis_showscale=False,
            paper_bgcolor="#102A4C",
            plot_bgcolor="#102A4C",
            font_color="#E8EEF7",
        )
        st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


def _comparison_signature(counts: dict[str, int | None], not_sure: dict[str, bool]):
    return json.dumps(
        {"counts": counts, "not_sure": not_sure},
        sort_keys=True,
        separators=(",", ":"),
    )


def _render_check_form(source: dict[str, Any]) -> None:
    source_id = str(source.get("run_id") or source["id"])
    input_counts: dict[str, int | None] = {}
    not_sure: dict[str, bool] = {}
    if source.get("kind") == "video":
        st.caption(ui_copy.CHECK_VIDEO_COUNT_HELP)
    columns = st.columns(3)
    for index, name in enumerate(CHECK_CATEGORIES):
        with columns[index % len(columns)]:
            input_counts[name] = st.number_input(
                name.capitalize(),
                min_value=0,
                value=None,
                step=1,
                key=f"check_count_{source_id}_{name}",
                help=ui_copy.CHECK_COUNT_HELP,
            )
            not_sure[name] = st.checkbox(
                ui_copy.CHECK_NOT_SURE,
                key=f"check_not_sure_{source_id}_{name}",
            )
    compare_key = f"check_comparison_{source_id}"
    entered_any = any(value is not None for value in input_counts.values())
    if st.button(
        ui_copy.CHECK_COMPARE,
        type="primary",
        disabled=not entered_any,
        key=f"check_compare_button_{source_id}",
    ):
        st.session_state[compare_key] = {
            "signature": _comparison_signature(input_counts, not_sure),
            "counts": input_counts,
            "not_sure": not_sure,
        }
        st.rerun()

    saved = st.session_state.get(compare_key)
    signature = _comparison_signature(input_counts, not_sure)
    if not saved or saved["signature"] != signature:
        return

    comparison = compare_counts(
        input_counts,
        not_sure,
        source["model_results"],
    )
    _render_comparison(comparison)
    if source.get("run_id") and comparison["answered_categories"]:
        if st.button(ui_copy.CHECK_SAVE, key=f"save_check_{source_id}"):
            try:
                history.save_check(
                    source["run_id"],
                    input_counts,
                    not_sure,
                )
                st.session_state["check_saved_confirmation"] = source_id
                st.success(ui_copy.CHECK_SAVED)
            except (history.HistoryStoreError, ValueError) as error:
                st.error(f"The check was not saved: {error}")
    elif not source.get("run_id"):
        st.info("This result is not stored in history, so it cannot be saved yet.")


def _check_export_rows(checks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for check in checks:
        comparison = compare_counts(
            check["counts"], check["not_sure"], check["model_results"]
        )
        row: dict[str, Any] = {
            "Timestamp (UTC)": check["timestamp_utc"],
            "Filename": check["input_filename"],
        }
        for name in CHECK_CATEGORIES:
            row[name] = check["counts"].get(name)
            row[f"{name} not sure"] = check["not_sure"].get(name, False)
        for model in comparison["totals"]["models"]:
            row[f"{model['model']} total difference"] = model["all_difference"]
        rows.append(row)
    return rows


def _render_saved_checks() -> None:
    st.markdown(f"### {ui_copy.CHECK_YOUR_CHECKS}")
    try:
        checks = history.list_checks()
    except history.HistoryStoreError as error:
        st.error(f"Saved checks could not be loaded: {error}")
        return
    if not checks:
        st.write(ui_copy.CHECK_NO_CHECKS)
        return

    table_rows = []
    for check in checks:
        comparison = compare_counts(
            check["counts"], check["not_sure"], check["model_results"]
        )
        row = {
            "Date": check["timestamp_utc"],
            "File name": check["input_filename"],
        }
        row.update(
            {
                f"{item['model']} total difference": _format_difference(
                    item["all_difference"]
                )
                for item in comparison["totals"]["models"]
            }
        )
        table_rows.append(row)
    export = io.StringIO(newline="")
    pd.DataFrame(_check_export_rows(checks)).to_csv(export, index=False)
    st.download_button(
        ui_copy.CHECK_EXPORT,
        data=export.getvalue().encode("utf-8"),
        file_name="trafficlens_checks.csv",
        mime="text/csv",
        key="export_user_checks",
    )
    for row, check in zip(table_rows, checks):
        with st.container(border=True):
            left, right = st.columns([8, 1])
            with left:
                st.dataframe(
                    pd.DataFrame([row]),
                    width="stretch",
                    hide_index=True,
                )
            with right:
                if st.button(
                    ui_copy.CHECK_DELETE,
                    key=f"delete_check_{check['id']}",
                ):
                    try:
                        history.delete_check(int(check["id"]))
                        st.rerun()
                    except history.HistoryStoreError as error:
                        st.error(f"The check could not be deleted: {error}")

    aggregates = aggregate_checks(checks)
    st.markdown(
        f"#### {ui_copy.CHECK_AVERAGES.format(count=len(checks))}"
    )
    if aggregates:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Model": item["model"],
                        ui_copy.CHECK_AVERAGE_ABSOLUTE: round(
                            item["mean_absolute_difference"], 1
                        ),
                        ui_copy.CHECK_AVERAGE_SIGNED: round(
                            item["mean_signed_difference"], 1
                        ),
                    }
                    for item in aggregates
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    if len(checks) < 3:
        st.caption(ui_copy.CHECK_STEADIER_AVERAGE)


def render(
    get_detectors: Callable[[], list],
    get_finetuned_detector: Callable[[], Any],
) -> None:
    """Render a blind form, comparison and the user's saved checks."""
    st.markdown("### Check a count")
    latest = st.session_state.get("check_latest_source")
    sources = _history_sources()
    options = []
    if latest:
        options.append("latest")
    options.extend(sources)
    options.append("new_image")
    default_token = st.session_state.get(
        "check_selected_source",
        "latest" if latest else "new_image",
    )
    if latest and not st.session_state.get("check_source_user_selected", False):
        default_token = "latest"
        st.session_state["check_selected_source"] = default_token
        st.session_state["check_source_selector"] = default_token
    if default_token not in options:
        default_token = "latest" if latest else "new_image"
    selected = st.selectbox(
        ui_copy.CHECK_SOURCE_LABEL,
        options=options,
        index=options.index(default_token),
        format_func=lambda token: _source_label(token, sources),
        key="check_source_selector",
        on_change=_mark_source_selection,
    )
    st.session_state["check_selected_source"] = selected

    source = None
    if selected == "latest" and latest:
        source = _load_latest_source(latest, get_detectors)
    elif selected == "new_image":
        upload = st.file_uploader(
            ui_copy.CHECK_NEW_IMAGE_UPLOAD,
            type=list(config.ALLOWED_EXTENSIONS),
            max_upload_size=config.MAX_UPLOAD_BYTES // (1024 * 1024),
            key="check_new_image_upload",
        )
        if upload is not None:
            upload_hash = hashlib.sha256(upload.getvalue()).hexdigest()
            fine_available = (
                config.FINETUNED_MODEL_WEIGHTS.is_file()
                and config.FINETUNED_MODEL_KEY in config.MODEL_REGISTRY
            )
            mode = (
                st.checkbox(
                    "Include the rickshaw-aware result",
                    key="check_new_rickshaw_mode",
                    disabled=not fine_available,
                )
                if fine_available
                else False
            )
            cached = st.session_state.get("check_processed_upload")
            if not cached or cached["hash"] != upload_hash or cached["mode"] != mode:
                processed = _load_new_image(
                    upload,
                    get_detectors,
                    get_finetuned_detector,
                    rickshaw_mode=mode,
                )
                if processed is not None:
                    st.session_state["check_processed_upload"] = {
                        "hash": upload_hash,
                        "mode": mode,
                        "source": processed,
                    }
            source = (
                st.session_state.get("check_processed_upload", {}).get("source")
            )
    else:
        source = _load_saved_source(selected, sources[selected], get_detectors)

    if source is not None:
        if not source["model_results"]:
            st.info(ui_copy.CHECK_OLD_VIDEO_COUNTS)
            _render_saved_checks()
            return
        st.caption(source["input_filename"])
        compared_key = f"check_comparison_{source.get('run_id') or source['id']}"
        has_comparison = compared_key in st.session_state
        show_detections = False
        if has_comparison:
            show_detections = st.toggle(
                ui_copy.CHECK_SHOW_DETECTIONS,
                value=False,
                key=f"check_show_detections_{source.get('run_id') or source['id']}",
            )
        image = _image_for_display(source, show_detections)
        fitted, _ = components.fit_frame(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), "16:9")
        st.image(fitted, width="stretch")
        _render_check_form(source)

    _render_saved_checks()
