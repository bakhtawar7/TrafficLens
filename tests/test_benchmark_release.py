import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
BENCHMARK = ROOT / "benchmark"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_benchmark_release_metadata_is_complete():
    image_rows = _read_csv(BENCHMARK / "image_ids.csv")
    count_rows = _read_csv(BENCHMARK / "audited_counts.csv")
    image_ids = {row["item_id"] for row in image_rows}

    assert image_ids
    assert len(image_ids) == len(image_rows)
    assert image_ids == {row["item_id"] for row in count_rows}
    for row in image_rows:
        assert row["original_dataset_filename"]
        assert row["original_dataset_split"]
        assert row["overlaps_finetune_training"] in {"true", "false", "unknown"}


def test_benchmark_release_verifier_passes():
    result = subprocess.run(
        [sys.executable, str(BENCHMARK / "verify.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_benchmark_class_mapping_has_no_machine_local_path():
    mapping = json.loads((BENCHMARK / "class_mapping.json").read_text(encoding="utf-8"))
    assert mapping["source_label_to_category"]
    assert "dataset_path" not in mapping
