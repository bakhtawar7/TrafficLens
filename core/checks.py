"""Comparison helpers for counts reported by TrafficLens users."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import fmean
from typing import Any


CHECK_CATEGORIES: tuple[str, ...] = (
    "car",
    "bus",
    "truck",
    "motorcycle",
    "rickshaw",
    "other",
)
COVERED_CATEGORIES: tuple[str, ...] = (
    "car",
    "bus",
    "truck",
    "motorcycle",
)


def _category_counts(counts: Mapping[str, Any]) -> dict[str, int]:
    result = {
        name: int(counts.get(name, 0) or 0)
        for name in CHECK_CATEGORIES
    }
    result["rickshaw"] += int(counts.get("loader_rickshaw", 0) or 0)
    return result


def compare_counts(
    entered_counts: Mapping[str, int | None],
    not_sure: Mapping[str, bool],
    model_results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare entered categories with stored counts, excluding unknown fields."""
    answered = {
        name
        for name in CHECK_CATEGORIES
        if not not_sure.get(name, False)
        and entered_counts.get(name) is not None
    }
    user_counts = {
        name: int(entered_counts[name])
        for name in answered
    }
    category_rows = []
    for name in CHECK_CATEGORIES:
        value = user_counts.get(name)
        row: dict[str, Any] = {
            "category": name,
            "your_count": value,
            "not_sure": bool(not_sure.get(name, False)),
        }
        for model in model_results:
            model_name = str(model["model"])
            model_counts = _category_counts(model.get("counts_by_class") or {})
            model_value = model_counts[name]
            row[model_name] = model_value
            row[f"{model_name} difference"] = (
                model_value - value if value is not None else None
            )
        category_rows.append(row)

    covered_categories = answered.intersection(COVERED_CATEGORIES)
    totals: dict[str, Any] = {
        "covered": {
            "your_count": sum(user_counts[name] for name in covered_categories),
            "categories": sorted(covered_categories),
        },
        "all": {
            "your_count": sum(user_counts.values()),
            "categories": sorted(answered),
        },
    }
    model_totals = []
    for model in model_results:
        model_name = str(model["model"])
        counts = _category_counts(model.get("counts_by_class") or {})
        model_covered = sum(counts[name] for name in covered_categories)
        model_all = sum(counts[name] for name in answered)
        covered_difference = model_covered - totals["covered"]["your_count"]
        all_difference = model_all - totals["all"]["your_count"]
        model_totals.append(
            {
                "model": model_name,
                "covered_count": model_covered,
                "covered_difference": covered_difference,
                "all_count": model_all,
                "all_difference": all_difference,
                "rickshaw_only": bool(model.get("rickshaw_only", False)),
            }
        )
    totals["models"] = model_totals

    standard_totals = [
        sum(
            _category_counts(model.get("counts_by_class") or {}).get(name, 0)
            for name in COVERED_CATEGORIES
        )
        for model in model_results
        if not model.get("rickshaw_only", False)
    ]
    range_result: dict[str, Any] = {
        "low": None,
        "high": None,
        "inside": None,
    }
    if len(standard_totals) >= 2:
        low, high = min(standard_totals), max(standard_totals)
        full_covered_total = (
            all(name in answered for name in COVERED_CATEGORIES)
        )
        range_result = {
            "low": low,
            "high": high,
            "inside": (
                low <= totals["covered"]["your_count"] <= high
                if full_covered_total
                else None
            ),
        }

    return {
        "answered_categories": sorted(answered),
        "categories": category_rows,
        "totals": totals,
        "range": range_result,
    }


def aggregate_checks(checks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compute per-model signed and absolute mean differences over saved checks."""
    differences: dict[str, list[int]] = {}
    for check in checks:
        comparison = compare_counts(
            check.get("counts") or {},
            check.get("not_sure") or {},
            check.get("model_results") or (),
        )
        for item in comparison["totals"]["models"]:
            differences.setdefault(item["model"], []).append(
                int(item["all_difference"])
            )
    return [
        {
            "model": model,
            "mean_absolute_difference": fmean(abs(value) for value in values),
            "mean_signed_difference": fmean(values),
            "check_count": len(values),
        }
        for model, values in differences.items()
        if values
    ]
