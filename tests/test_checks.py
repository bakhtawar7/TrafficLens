from __future__ import annotations

from core.checks import CHECK_CATEGORIES, aggregate_checks, compare_counts


def _counts(**values):
    return {name: values.get(name) for name in CHECK_CATEGORIES}


def _not_sure(*names):
    return {name: name in names for name in CHECK_CATEGORIES}


def test_comparison_excludes_not_sure_fields_and_calculates_category_totals():
    models = [
        {
            "model": "YOLOv8n",
            "counts_by_class": {
                "car": 2,
                "bus": 1,
                "truck": 0,
                "motorcycle": 3,
                "rickshaw": 2,
                "other": 1,
            },
        },
        {
            "model": "YOLOv8s",
            "counts_by_class": {
                "car": 4,
                "bus": 0,
                "truck": 2,
                "motorcycle": 1,
                "rickshaw": 1,
                "other": 1,
            },
        },
    ]

    comparison = compare_counts(
        _counts(car=3, bus=7, truck=4, motorcycle=1, rickshaw=5, other=9),
        _not_sure("bus", "other"),
        models,
    )

    rows = {row["category"]: row for row in comparison["categories"]}
    assert rows["car"]["YOLOv8n difference"] == -1
    assert rows["car"]["YOLOv8s difference"] == 1
    assert rows["bus"]["your_count"] is None
    assert rows["bus"]["YOLOv8n difference"] is None
    assert rows["truck"]["YOLOv8s difference"] == -2
    assert rows["motorcycle"]["YOLOv8n difference"] == 2
    assert rows["rickshaw"]["YOLOv8n difference"] == -3
    assert rows["other"]["your_count"] is None
    assert comparison["totals"]["covered"]["your_count"] == 8
    assert comparison["totals"]["all"]["your_count"] == 13
    totals = {
        model["model"]: model
        for model in comparison["totals"]["models"]
    }
    assert totals["YOLOv8n"]["covered_difference"] == -3
    assert totals["YOLOv8s"]["covered_difference"] == -1
    assert comparison["range"] == {"low": 6, "high": 7, "inside": None}


def test_check_averages_use_only_the_saved_records_provided():
    checks = [
        {
            "counts": _counts(car=3, bus=2, truck=1, motorcycle=2, rickshaw=1, other=0),
            "not_sure": _not_sure(),
            "model_results": [
                {
                    "model": "YOLOv8n",
                    "counts_by_class": {
                        "car": 2,
                        "bus": 2,
                        "truck": 1,
                        "motorcycle": 2,
                        "rickshaw": 1,
                        "other": 0,
                    },
                }
            ],
        },
        {
            "counts": _counts(car=1, bus=1, truck=1, motorcycle=1, rickshaw=1, other=1),
            "not_sure": _not_sure(),
            "model_results": [
                {
                    "model": "YOLOv8n",
                    "counts_by_class": {
                        "car": 3,
                        "bus": 1,
                        "truck": 1,
                        "motorcycle": 1,
                        "rickshaw": 1,
                        "other": 1,
                    },
                }
            ],
        },
    ]

    averages = aggregate_checks(checks)

    assert averages == [
        {
            "model": "YOLOv8n",
            "mean_absolute_difference": 1.5,
            "mean_signed_difference": 0.5,
            "check_count": 2,
        }
    ]
