# TrafficLens pilot annotation benchmark

This directory contains the metadata for a pilot annotation set of 75 Dhaka street
images drawn from the Dhaka-AI annotated dataset. It is **not** a production benchmark
and must be treated as a pilot annotation set with the limitations described below.

No image files are included. The package contains metadata, annotations, the protocol,
and reproducibility materials only. `benchmark/verify.py` checks the package checksums
and confirms that no image files are present.

---

## Purpose

The benchmark supports offline evaluation of the TrafficLens vehicle counter against
human-labelled counts. It records image identifiers, their original dataset filenames and
splits, scene identifiers, condition tags, labeller-assigned vehicle counts, and the
labelling consistency measured between two independent passes.

The evaluation workflow is in `core/evaluation.py`; the benchmark scripts are in
`scripts/`. The benchmark is a pilot: it uses a small set from one city, one labeller
(with a subset reviewed twice), and one dataset with an unverified licence. See
the Limitations section.

---

## Seeded selection rule

Images were drawn from the Dhaka-AI annotated archive using a three-stage pipeline:

1. **Clean** (`scripts/clean_dataset.py`): drop unreadable, unannotated, and near-duplicate
   images. Near-duplicates are defined as pairs with pHash distance ≤ 10.
2. **Tag** (`scripts/tag_dataset.py`): assign condition tags (day, night, glare, dense,
   sparse, distant) using quartile cut-offs computed from the cleaned pool and frozen
   before any sampling. Cut-offs are stored in `configs/tag_cutoffs.json` and are never
   recomputed after the first run.
3. **Build and expand** (`scripts/build_testset.py`, then
   `scripts/expand_testset.py`): preserve the seeded 45-item base selection, then append
   items to reach 75 total (65 evaluation and 10 development). The expansion uses a
   per-scene cap selected from 3, 4, or 5, at least 8 images per condition tag, and a
   target of at least 15 images carrying a rickshaw or CNG annotation.

**Seed**: 20261028. Stored in `configs/testset_plan.json` and `core/config.py`.

The 75-item selection uses a 5-per-scene cap. The seeded build is append-only: the base
items and the 10 development items are preserved in the expansion. No model detection
enters any selection decision.

`image_ids.csv` records the source archive filename and source split for each selected
image. Those names were matched to the local source inventory by the selected image's
perceptual hash; no image bytes are included in this package.

To rebuild the test set from a local copy of the archive, run:

    python benchmark/rebuild_testset.py --source "<dataset directory>"

The script runs the clean, tag, base-build, and expansion stages using the recorded
seed and selection constraints. Rebuilt images go to the project's test-set directory,
not this image-free package. Then verify the rebuilt set and release:

    python scripts/check_testset.py
    python benchmark/verify.py

---

## Labelling procedure

Vehicle counts were assigned by one main labeller following the released
`labelling_protocol.md`. The key rules are:

* Seven categories: car, bus, truck, motorcycle, rickshaw, loader_rickshaw, other.
* Count vehicles as objects, not occupants. Partially visible vehicles are counted when
  their category can be determined with confidence.
* Minimum visible size: 12 pixels in the longest dimension. Vehicles smaller than this
  are treated as background detail.
* Parked and stationary vehicles on the road or roadside are counted.
* `other` category catches ambulances, construction plant, tractors, and other road
  vehicles that fit no primary category.
* The pretrained COCO detectors have no rickshaw class. Rickshaws are labelled as ground
  truth for evaluation purposes.

The images were counted without model detections visible to the labeller.

---

## Labeller consistency

A seeded random 20% of the evaluation set (13 images in 7 scenes) was relabelled in a
second independent pass. The seed for the second-pass selection is 20261028.

**Consistency figure**: mean absolute total-count difference between pass 1 and pass 2
is **1.62 vehicles per image**. 95% scene-bootstrap interval: **0.67 to 2.46 vehicles**.
Computed from 13 paired images, 7 scenes, 2000 bootstrap samples.

This interval describes within-labeller variability, not model error. The bootstrap
clusters by scene so that the interval is not falsely narrow from repeated images in
the same location.

The figure is sourced from `results/eval_labelling_pack/final_evaluation_report.md` and
is computed by `core/evaluation.py`.

---

## Class mapping

The mapping from source dataset category names to TrafficLens categories is in
`benchmark/class_mapping.json`. It records the existing annotation mapping; it does not
change detector labels or settings. Unlisted source labels use the project's `other`
fallback.

A note on COCO pretrained detectors: the pretrained models map COCO class 2 → car,
class 3 → motorcycle, class 5 → bus, and class 7 → truck. They have no rickshaw or
loader_rickshaw class. The fine-tuned rickshaw detector uses a one-class YOLO model
trained on a user-supplied archive; it is evaluated separately.

---

## Package contents

| File | Description |
|---|---|
| `README.md` | This datasheet |
| `image_ids.csv` | Item IDs, original dataset filenames and source split names, conditions, scenes, set role, second-pass status, and fine-tuning overlap |
| `audited_counts.csv` | Human-entered pass 1 and pass 2 counts and notes; blank values indicate no label |
| `class_mapping.json` | Existing annotation label mapping, without local paths or source-archive totals |
| `labelling_protocol.md` | Standalone copy of the counting rules used for this pilot |
| `checksums.json` | SHA-256 for each released file except the manifest itself |
| `rebuild_testset.py` | Script to rebuild the test set from the original archive |
| `verify.py` | Verifies checksums, metadata consistency, and absence of images |

The checksum manifest covers every file in this directory except `checksums.json`, whose
own hash cannot be embedded in itself.

---

## Limitations

* **Small size**: 75 images, 65 evaluation images. This is a pilot; it is not large enough
  for reliable condition-stratified statistics. Any per-condition result with fewer than 15
  images is marked exploratory.
* **Single location**: all images are from Dhaka, Bangladesh. Results do not generalise to
  other cities without further evaluation.
* **One main labeller**: all pass-1 labels come from one labeller. The 1.62-vehicle
  consistency figure is within-labeller, not between-labeller.
* **Pilot annotation**: counts for the development subset were used for tuning decisions
  (`configs/final_settings.json`). Development images are excluded from every reported
  evaluation statistic.
* **Fine-tuning overlap**: the contamination check found overlap for 49 of the 75
  selected items. The fine-tuned model's results exclude 43 overlapping evaluation
  images and 6 overlapping development images.
* **Unverified licence**: the Dhaka-AI dataset licence is listed inconsistently across
  mirrors. One mirror records CC0 1.0; another records GNU GPL 2.0. The licence must be
  confirmed at the original source before the benchmark is used in any publication or
  redistributed. `data/testset/SOURCES.csv` records the licence field as "UNVERIFIED".
* **Rickshaw and CNG count mix**: the archive labels both auto rickshaws and CNG three-
  wheelers as the same category; both are mapped to `rickshaw` in this project.

---

## Source dataset citation

Dhaka-AI annotated dataset. The archive was supplied for this project; its original
creator, publication date, canonical URL, and formal citation were not included with the
archive and must be confirmed at the original source before publication.

Suggested citation record to complete after source confirmation: *Dhaka-AI annotated
dataset* [original creator, publication date, canonical title, and source URL to verify].

The dataset licence is listed inconsistently across mirrors: CC0 1.0 on one page and
GNU GPL 2.0 on another. The correct licence must be confirmed at the original source.
The original URL is not recorded in the supplied materials.

COCO pretrained model weights: Ultralytics YOLOv8 and RT-DETR are trained on
Microsoft COCO 2017 (CC BY 4.0). See `https://cocodataset.org` for the licence.

---

## Licence for these annotations

**[PLACEHOLDER — choose and confirm a licence for these annotations before redistribution.]**
