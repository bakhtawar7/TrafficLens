from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np

from core import config
from scripts import run_benchmark


def test_default_pipeline_excludes_but_retains_rtdetr_registry_entry(tmp_path):
    assert config.load_enabled_model_keys() == ("yolov8n", "yolov8s")
    assert config.MODEL_REGISTRY["rtdetr-l"].status == "excluded"

    invalid = tmp_path / "pipeline.json"
    invalid.write_text(json.dumps({
        "enabled_models": ["yolov8n", "rtdetr-l"],
    }), encoding="utf-8")
    try:
        config.load_enabled_model_keys(invalid)
    except ValueError as error:
        assert "excluded model" in str(error)
    else:
        raise AssertionError("an excluded model was accepted into the default pipeline")


def test_three_model_archive_files_match_their_recorded_hashes():
    archive = config.RESULTS_DIR / "archive_three_model"
    note = (archive / "ARCHIVE_NOTE.md").read_text(encoding="utf-8")
    recorded = dict(re.findall(r"\| `([^`]+)` \| `([0-9a-f]{64})` \|", note))
    assert recorded
    for filename, expected_hash in recorded.items():
        archived_file = archive / filename
        assert archived_file.is_file()
        assert hashlib.sha256(archived_file.read_bytes()).hexdigest() == expected_hash
    assert "predictor_report.json" in note
    assert "were not present to archive" in note


def test_benchmark_default_uses_only_enabled_models(tmp_path, monkeypatch):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    ok, encoded = cv2.imencode(
        ".jpg", np.full((16, 16, 3), 90, dtype=np.uint8)
    )
    assert ok
    encoded.tofile(str(image_dir / "tl0001_sample.jpg"))

    loaded: list[str] = []

    class StubDetector:
        name = "stub"
        load_seconds = 0.01

        def warmup(self):
            pass

        def detect(self, image, confidence_threshold, **kwargs):
            return []

    def build(key):
        loaded.append(key)
        return StubDetector()

    monkeypatch.setattr(run_benchmark, "build_detector", build)
    monkeypatch.setattr(
        run_benchmark, "SlicedDetector", lambda model, **kwargs: model
    )
    output = tmp_path / "cache.jsonl"

    result = run_benchmark.main([
        "--images-dir", str(image_dir),
        "--output", str(output),
    ])

    assert result == 0
    assert loaded == list(config.load_enabled_model_keys())
    entries = [
        json.loads(line)
        for line in output.read_text(encoding="utf-8").splitlines()
    ]
    assert {entry["model"] for entry in entries} == set(
        config.load_enabled_model_keys()
    )
    assert {entry["mode"] for entry in entries} == {"standard", "sliced"}
