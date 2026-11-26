"""Verify the image-free benchmark release package.

The checksum manifest covers every release file except itself. The verifier checks the
manifest, metadata consistency, and that no image files are present.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path, PurePosixPath

BENCHMARK_DIR = Path(__file__).resolve().parent
MANIFEST_NAME = "checksums.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tiff", ".tif"}
COUNT_COLUMNS = tuple(
    f"{pass_name}_{category}"
    for pass_name in ("pass1", "pass2")
    for category in ("car", "bus", "truck", "motorcycle", "rickshaw", "loader_rickshaw", "other")
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    if not path.is_file():
        return [], [f"{path.name} not found"]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream)), []


def check_no_image_files() -> list[str]:
    errors = []
    for path in BENCHMARK_DIR.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            errors.append(f"Image file found: {path.relative_to(BENCHMARK_DIR).as_posix()}")
    return errors


def check_release_checksums() -> list[str]:
    manifest_path = BENCHMARK_DIR / MANIFEST_NAME
    if not manifest_path.is_file():
        return [f"{MANIFEST_NAME} not found"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        return [f"{MANIFEST_NAME} is not valid JSON: {error}"]
    if not isinstance(manifest, dict) or not all(
        isinstance(name, str) and isinstance(digest, str)
        for name, digest in manifest.items()
    ):
        return [f"{MANIFEST_NAME} must map relative file names to SHA-256 strings"]

    errors: list[str] = []
    listed: set[str] = set()
    for name, expected in manifest.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name:
            errors.append(f"Unsafe manifest path: {name!r}")
            continue
        path = BENCHMARK_DIR.joinpath(*relative.parts)
        listed.add(name)
        if not path.is_file():
            errors.append(f"Manifest file is missing: {name}")
        elif len(expected) != 64 or _sha256(path) != expected:
            errors.append(f"SHA-256 mismatch: {name}")

    actual = {
        path.relative_to(BENCHMARK_DIR).as_posix()
        for path in BENCHMARK_DIR.rglob("*")
        if path.is_file() and path.name != MANIFEST_NAME and "__pycache__" not in path.parts
    }
    for name in sorted(actual - listed):
        errors.append(f"Release file is not checksummed: {name}")
    for name in sorted(listed - actual):
        errors.append(f"Manifest contains an unexpected file: {name}")
    return errors


def check_metadata() -> list[str]:
    ids, errors = _read_csv(BENCHMARK_DIR / "image_ids.csv")
    counts, count_errors = _read_csv(BENCHMARK_DIR / "audited_counts.csv")
    errors.extend(count_errors)
    if not ids:
        return errors

    required_id_columns = {
        "item_id",
        "original_dataset_filename",
        "original_dataset_split",
        "condition_tags",
        "scene_id",
        "overlaps_finetune_training",
    }
    missing = required_id_columns - set(ids[0])
    if missing:
        errors.append(f"image_ids.csv is missing columns: {', '.join(sorted(missing))}")
    id_values = [row.get("item_id", "") for row in ids]
    if "" in id_values or len(id_values) != len(set(id_values)):
        errors.append("image_ids.csv contains blank or duplicate item IDs")
    if any(not row.get("original_dataset_filename") or not row.get("original_dataset_split") for row in ids):
        errors.append("image_ids.csv contains a blank original filename or split")
    if any(row.get("overlaps_finetune_training") not in {"true", "false", "unknown"} for row in ids):
        errors.append("image_ids.csv contains an invalid fine-tuning overlap value")

    count_ids = [row.get("item_id", "") for row in counts]
    if len(count_ids) != len(set(count_ids)) or set(count_ids) != set(id_values):
        errors.append("audited_counts.csv IDs do not match image_ids.csv")
    for column in COUNT_COLUMNS:
        if counts and column not in counts[0]:
            errors.append(f"audited_counts.csv is missing column: {column}")
            continue
        for row in counts:
            value = row.get(column, "")
            if not value:
                continue
            try:
                if int(value) < 0:
                    raise ValueError
            except ValueError:
                errors.append(f"{row.get('item_id')}: {column} must be a non-negative integer or blank")

    mapping_path = BENCHMARK_DIR / "class_mapping.json"
    if not mapping_path.is_file():
        errors.append("class_mapping.json not found")
    else:
        try:
            mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
            if not isinstance(mapping.get("source_label_to_category"), dict):
                errors.append("class_mapping.json is missing source_label_to_category")
            if "dataset_path" in mapping:
                errors.append("class_mapping.json contains a machine-local dataset path")
        except (json.JSONDecodeError, AttributeError) as error:
            errors.append(f"class_mapping.json is invalid: {error}")
    return errors


def main() -> None:
    checks = (
        ("No image files", check_no_image_files),
        ("Release SHA-256 manifest", check_release_checksums),
        ("Metadata and class mapping", check_metadata),
    )
    errors: list[str] = []
    for label, check in checks:
        found = check()
        print(f"  {'PASS' if not found else f'FAIL ({len(found)} error(s))'}  {label}")
        errors.extend(found)
    if errors:
        print(f"\n{len(errors)} error(s) found:")
        for error in errors:
            print(f"  - {error}")
        sys.exit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
