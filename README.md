# TrafficLens

## Overview

TrafficLens is a vehicle-counting system for uploaded images and videos. It runs
pretrained object detectors over supplied inputs, filters detections to the vehicle
classes of interest, and produces per-class counts with annotated outputs. The
application also includes model comparison, sliced inference, reliability measures,
an offline benchmark available in the author-only Benchmark tab, a user-owned
“Check a count” workflow, and local or PostgreSQL-backed run history.

The system deliberately exposes its own uncertainty. Counting is only useful when the
operator understands how far that count can be trusted, so every screen carries honest
limitations and later weeks add reliability scoring on top of the raw count.

## Features

Status legend: **Built** means the feature or workflow is implemented in the repository.
This describes implementation status, not a claim that every feature has passed
real-world accuracy evaluation or has complete production validation.

| Feature | Status |
| --- | --- |
| Image vehicle counting (default YOLOv8n) | Built |
| Per class counts (car, motorcycle, bus, truck) | Built |
| Confidence threshold control (0.05 to 0.95) | Built |
| Annotated image output | Built |
| JSON and CSV export | Built |
| Input validation with clear errors | Built |
| Archive indexing, screening, and review sheets | Built |
| Dataset cleaning with logged drops (unreadable, unannotated, near duplicates) | Built |
| Quartile condition tagging with cut offs pinned before sampling | Built |
| Seeded stratified test set build with audit overlays and sampling plan | Built |
| Dashboard shell with custom theme | Built |
| Model registry (YOLOv8n, YOLOv8s enabled; RT-DETR-L retained but excluded) | Built |
| Optional one-class fine-tuned rickshaw pilot, isolated from pretrained counts | Built |
| Sliced (tiled) inference with class-aware merge | Built |
| H2 agreement measures (count disagreement, class-aware box agreement) | Built |
| Reliability tab: per model counts, count range, both agreement scores, sliced toggle | Built |
| Check a count: blind entry, comparison, saved user checks | Built |
| Author-only Benchmark tab: existing benchmark results and details | Built |
| Warmup separated from load and inference timing | Built |
| Threshold sweep derived from one low-threshold run | Built |
| Detector comparison report (run_detectors) | Built |
| Local road scene benchmark runner with detection cache | Built |
| Settings provenance: defaults file hashed into the summary | Built |
| Development-only read guard for tuning (dev_guard) | Built |
| Signed error, bias, and scene-level cluster bootstrap intervals | Built |
| Blind manual count audit app (label_app) with atomic saves | Built |
| Local run history with SQLite, filters, details, CSV export, and deletion | Built |
| User checks with append-only records, averages, CSV export, and deletion | Built |
| Label-free reliability feature table (build_features) | Built |
| Metrics reference with every formula (`docs/metrics.md`) | Built |
| Provenance-gated ByteTrack video line counting | Built |
| Video upload: direct mp4/mov/m4v/avi/mkv/webm upload, no provenance required | Built |
| Video: live line preview, direction naming, presets, time range, frame stride | Built |
| Video: view check on 3 sample frames | Built |
| Video: per-class crossing counts, track count, ID fragment count | Built |
| Video: browser playback with H.264 and bounded in-app replay fallback | Built |
| Video: result cache by content hash and settings | Built |
| Video: partial result on stop | Built |
| Video: responsive live video and right-side traffic panel | Built |
| Video: presentation render at source frame rate | Built |
| Opt-in local number-plate reading for uploaded/selected media | Built |
| Plate-reading privacy controls and export opt-ins | Built |
| Synthetic-only plate-check pilot script | Built |
| Learned error predictor and reliability score | Built |
| Needs review flag | Built |
| Shared navy-and-amber interface theme and responsive dashboard cards | Built |

## Installation

TrafficLens targets Python 3.10 or newer. Its standard counting and reliability workflows
use pretrained models; the optional rickshaw-aware result is separate from those counts.
See `docs/rickshaw_model.md` for details about that model.
Create a clean virtual environment and install the pinned requirements.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The pretrained weights download automatically on first use and are cached in the project
directory: `yolov8n.pt` and `yolov8s.pt` for the enabled YOLO detectors and `rtdetr-l.pt`
for the retained RT-DETR-L implementation. They are excluded from version control by
`.gitignore`.

The two sizes expose sensitivity to model capacity; they do not provide architectural
independence. RT-DETR-L was evaluated and excluded by the owner decision because of its
pilot count results and sparse cache coverage. The pilot does not show a significant
difference that can be generalized beyond the small samples. See [`docs/model_exclusion.md`](docs/model_exclusion.md) for the aggregate
evidence, archived outputs, and consequences.

## Running the app

From the project root:

```powershell
streamlit run app/main.py
```

The browser opens the dashboard on `http://localhost:8501`. Upload an image, choose the
classes to count, adjust the confidence slider, and the Image tab shows the annotated
result, counts, and export downloads. To compare a result with your own count, open
**Check a count**, select the latest result or a saved History run (or upload a new image),
and enter the categories you counted. Leave uncertain fields empty or mark **Not sure**.
Press **Compare** to reveal the model outputs and differences; **Show detections** is
available after that comparison. **Save this check** adds your report to **Your checks**,
where it can be exported or deleted. These records do not change a model, setting, or
benchmark data.

The optional rickshaw-aware result is a separate model output. It does not replace the
pretrained counts. For the image/video pipeline and related options, see the user guides
linked below.
The dashboard uses a shared navy-and-amber visual theme; the Video tab presents one
fixed-ratio stage beside its traffic panel, with a temporary replay fallback when needed.
The design references and annotated screen layouts are in
[`docs/design/`](docs/design/) and [`docs/wireframe.md`](docs/wireframe.md).
History stores run metadata, filenames, hashes, counts, and user checks; it never stores
image bytes. By default, history is stored in the ignored local `data/history.db`. When
`DATABASE_URL` is configured, the same history interface uses PostgreSQL instead. See
`docs/database_schema.md` for the schema.

The **Benchmark** tab is hidden by default. To expose it for a local author session, set
`TRAFFICLENS_AUTHOR=1` before starting Streamlit:

```powershell
$env:TRAFFICLENS_AUTHOR = "1"
streamlit run app/main.py
```

The tab reads the existing benchmark result files at runtime. Start the app without that
environment variable to use the standard user-facing tabs.

### Density view and run summary

The Image and Video tabs offer **Density view** under **Options**. On images it overlays
detected-box concentration; on video it aggregates tracked boxes across processed frames.
It is a bounded, descriptive visualization, not a measurement. Video density is kept only
for the current session and is not added to history.

The Image tab's **Download run summary (HTML)** provides the current run's filename,
content hash, settings hashes, available per-model class counts, rickshaw-mode state,
timestamp, and experimental comparison fields. Comparison values are shown only when
available for that run. The report contains no evaluation figures, plate text, or image
bytes.

### User-facing copy rule

Keep benchmark and project-status details out of the user-facing tabs. `app/ui/copy.py` is
the central review point for screen text. Benchmark details belong in the author-only
Benchmark tab; limitations and credits belong in the About dialog or project documentation.
New UI copy should describe an action, result, helper, or error rather than implementation
status.

## Optional local plate reading

The Image tab's **Read number plates** toggle is off by default. In the Video
tab, plate reading defaults on when both local plate models are available and can be
turned off in **Options**. Video panel text is full on screen until **Mask plates** is
enabled. Plate inference runs only on an image or video the user uploads or selects.
Media and recognized plate text are processed locally; the app does not send footage or OCR
requests to a remote service, perform lookups, use watchlists or registries, or match a
vehicle across videos or sessions. The default ONNX models are downloaded from their
maintainers on first use and cached outside the repository; model download traffic
contains no user footage. Plate text is held only for the current run.

The pinned adapter stack is FastALPR 0.4.0, fast-plate-ocr 1.1.0,
open-image-models 0.5.1, and ONNX Runtime 1.32.0. Their upstream project licenses are
MIT; the operator authorized proceeding on the assumption that the default model
artifacts are licensed for this use. The installed package metadata does not declare
artifact-specific terms, so verify those terms for any deployment or redistribution.
Attribution and SHA-256 hashes for the default detector, OCR model, and OCR config are
recorded in [configs/plate_model_hashes.json](configs/plate_model_hashes.json). Default
models are `yolo-v9-t-384-license-plate-end2end` from
[Open Image Models](https://github.com/ankandrew/open-image-models) and
`cct-xs-v2-global-model` from
[fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr), called through
[FastALPR](https://github.com/ankandrew/fast-alpr). The plate-format list starts empty
in `configs/plate_formats.json`.

### Video encoding credits

[`imageio-ffmpeg`](https://github.com/imageio/imageio-ffmpeg) 0.6.0 is included as a
fallback source for its bundled FFmpeg executable. The Python wrapper is licensed under
BSD-2-Clause; the bundled Windows executable inspected for this release identifies
itself as FFmpeg 7.1
(`essentials_build-www.gyan.dev`) and reports GNU GPL version 3 or later through
`ffmpeg -L`. Preserve the wrapper's BSD notice and comply with the executable's GPL
terms when redistributing a build that includes it. FFmpeg and its contributors are
credited at [ffmpeg.org](https://ffmpeg.org/).

The Image tab defaults to masked display. The Video panel defaults to full display when
plate reading is available; **Mask plates** immediately masks on-screen text and crops.
Crossing CSV and summary JSON omit plate text unless **Include plate text in exports**
is selected. Plate crops and text are omitted from composite video unless
**Burn plates into the exported video** is selected; the video follows the current mask.
Plate images and text are never written to history. Tesseract is optional; the interface
reports whether its executable and Python wrapper are installed.

The pre-registered reader samples tracked vehicles at most once per five source frames,
only within an approach band around the counting line or for the configured window
after a crossing, and only above the minimum vehicle size. It skips undersized or
unusable crops, keeps at most eight readings per track, and stops after a confident
read. A plate must be at least 60 pixels wide and have combined detector/OCR confidence
of at least 0.5. Unqualified readings are never shown as text; the panel records not
detected, too small, or low confidence. These settings are fixed defaults, not tuned
on evaluation images. The enlarged picture shows only what the camera captured and is
blurry when the plate is small. See [the schedule and local timing notes](docs/plate_performance.md).

## Project structure

```text
trafficlens/
  app/            Streamlit entry point and per tab renderers
    main.py       Application entry point
    ui/           Tab renderers (image, video, reliability, evaluation, history)
  core/           Detector registry, counting, annotation, export, validation, dataset,
                  curation, reliability (sweep and agreement), evaluation, settings
                  provenance, development read guard, label free features, config
  configs/        Reviewed class mapping, quartile tag cut offs, sampling plan (seed,
                  subsets), default settings, and plate model metadata
  data/           Test set media (the 75 curated images are versioned), inventory and logs
  docs/           Problem statement, hypotheses, protocol, architecture, wireframe,
                  design references, plate privacy and pilot-check instructions
  results/        Generated artefacts (curation log, overlays, audit sheet, raw detection
                  cache, evaluation table, summary, feature table); untracked
  scripts/        Indexing, cleaning, tagging, test set build, expansion and checks, tag
                  proposals, review sheets, blind labelling app (label_app), detector
                  comparison (run_detectors), benchmark runner (run_benchmark), feature
                  table (build_features), and plate pilot check (check_plates)
  tests/          pytest suite
  .streamlit/     Theme configuration
  requirements.txt
  README.md
```

## Test set

`data/testset/` holds the local road scene benchmark: 75 Dhaka street images (65
evaluation, 10 development) drawn by a seeded, stratified, byte-for-byte reproducible
selection. The chosen images are committed, so a fresh clone can be checked and scored
without the archive. TrafficLens never fabricates or downloads footage; the media comes
from an annotated archive supplied by the operator, whose usage rights are recorded as
UNVERIFIED until confirmed.
`docs/test_set_guide.md` states the collection rules, `docs/labelling_protocol.md` states
the counting rules, and `docs/testset_workflow.md` states the mechanics.

The build is a three stage pipeline; every stage reads the archive and writes only inside
this project, and running any stage twice with the same inputs gives identical output:

```powershell
python scripts/clean_dataset.py --source "C:/path/to/archive"          # drop unreadable, unannotated, and near duplicate images
python scripts/tag_dataset.py --source "C:/path/to/archive"            # quartile cut offs, written before any sampling
python scripts/build_testset.py --source "C:/path/to/archive" --apply  # seeded draw, copies images, writes artefacts
python scripts/check_testset.py                                        # validate the folder
```

What the pipeline guarantees, and where each result lives:

* Sampling quotas, all stored in `core/config.py` with seed 20261028: the original build
  targeted 45 images, at least 8 per condition tag, at least 15 carrying a rickshaw or CNG
  annotation, and at most 3 per apparent scene. The target of 60 was not reachable under
  that scene cap for this archive; the build reports shortfalls honestly and pads nothing.
* `scripts/expand_testset.py` then grew the set from 45 to 75 items under a pre-registered
  cap rule: take the smallest per-scene cap in {3, 4, 5} that yields at least 100 evaluation
  images with at least 15 per tag; no cap qualified, so cap 5 was used for the maximum
  feasible 65 evaluation images, with the shortfall reported and nothing padded. The
  expansion is append-only: the original 45 items and the same 10 development images are
  preserved verbatim, selection reuses the frozen seed and cut offs, and no model detection
  enters any selection decision. Evaluation per tag after expansion: day 22, night 19,
  glare 19, dense 32, sparse 16, distant 21, with 283 rickshaw or CNG boxes across 54 images.
* `configs/tag_cutoffs.json`: the quartile cut offs proposed from the cleaned pool, fixed
  before any sampling happens.
* `configs/testset_plan.json`: the full draw, the 10 image development subset, and the
  seeded random 20 percent (13 items) marked for a second labelling pass.
* `data/testset/SOURCES.csv`: provenance per item (dataset, split, scene, source, licence,
  url, condition tags), plus `tag_source` and `tag_confirmed` recording how each tag was
  assigned and whether the labeller has confirmed it.
* `scripts/tag_proposal.py` handles items the frozen cut-offs left tagless: it recomputes
  the screening features, re-applies the same cut-offs without changing them, writes only
  the tags the rule supports (a mid-band image may honestly carry none), and records
  `tag_source` as `auto_proposed` with review images under `results/tag_review/`.
  `scripts/check_testset.py` accepts these rows while printing how many tags remain
  unconfirmed.
* `data/testset/annotation_counts.csv`: counts derived from the archive annotations only,
  never from a detector; they are a draft for the labeller, not ground truth.
* `results/audit_overlays/` and `results/audit_sheet.csv`: every chosen image with its
  annotation boxes drawn, and a counting sheet whose `my_` columns are blank for the
  labeller. Both are generated outputs and stay untracked.
* `LABELS.csv` is human ground truth and the build never writes it. The auto derived draft
  that once filled it described a different, earlier selection, so it now sits in the
  untracked `results/draft_auto_labels.csv` and `LABELS.csv` is a header only scaffold
  waiting for the first labelling pass. The evaluator refuses any row whose notes still
  record the counts as auto derived, so no error statistic can be built from unverified
  numbers.
* `scripts/label_app.py` is the blind counting app for the labelling passes: it shows the
  image only, never a model detection or count, saves each row atomically with a
  timestamped backup, requires explicit confirmation before overwriting a saved row, and
  lets the labeller confirm condition tags after counting.

The older manual workflow (`select_testset.py`, `make_review_sheet.py`, `apply_review.py`)
remains available for hand picking a different archive, but rerunning it would overwrite
the current `SOURCES.csv` and `LABELS.csv`.

## Detector comparison and benchmark

Week 2 added a model registry, sliced inference, the reliability agreement measures, and the
ground-truth evaluation; Week 4 added settings provenance and the development read guard on
top. Each piece is a `core/` module with its own tests and runs from a command line script.
The pieces are:

* `core.detector.build_detector(key)` returns any registry model behind one `Detector`
  protocol, with weights load time and warmup reported separately from inference time.
  `SlicedDetector` wraps any detector in overlapping-tile inference merged with
  class-aware non-max suppression.
* `core.reliability` sweeps one low-threshold run to derive higher thresholds by
  confidence filtering, and computes the H2 agreement measures (normalised per class
  count disagreement and class-aware box agreement at IoU 0.5).
* `core.evaluation` joins `LABELS.csv`, `SOURCES.csv`, and the detection cache to score
  covered and all-vehicle ground truth, excluding the development subset. It reports mean
  absolute error, signed error and bias, undercount/overcount/exact tallies, and mean
  relative error; every interval is a scene-level cluster bootstrap, and any condition
  with fewer than 15 evaluation images is marked exploratory.
* `core.settings` loads the settings file a run was produced under (default
  `configs/default_settings.json`, which records the current per-model confidence, input
  size, sliced mode, tile settings, and NMS IoU). The benchmark stamps every cached entry
  with the file's SHA-256 plus the input size and NMS fields, and the evaluator records the
  same provenance in `results/summary.json`, so every statistic stays traceable to its
  configuration. The loader only reads; it selects nothing.
* `core.dev_guard` is the leakage guard for tuning: it returns only the seeded development
  subset ids and raises `DevelopmentOnlyError` before any bytes are read when code asks for
  a non-development image.
* `core.features` computes label-free reliability features per image from the cached
  standard-mode detections and the pixels alone: confidence statistics, threshold
  sensitivity, the H2 agreement pairs and family aggregates, scene statistics, and box
  geometry. `scripts/build_features.py` writes `results/features.csv` stamped with the
  settings hash, reuses the table until that hash changes, and prints only aggregate
  summaries (feature means, ranges, missing counts). It reads no label or annotation file,
  so the table can be built before labelling and cannot leak a label into a feature.
* `docs/metrics.md` defines every reported formula (the three ranges, both agreement scores,
  mean absolute and signed error, bias, relative error, and the cluster bootstrap interval)
  so each number is reproducible.

On the dashboard, the Reliability tab shows enabled-model counts, their count range, and
within-family agreement for the uploaded image, with a tab control to switch the models
between full-frame and sliced inference. Cross-family agreement is shown as
"not available (single family)" and exported as null, not zero. Every figure is labelled as
measured between the models. The Check a count tab hides model outputs until Compare,
then shows differences against the user's entered values. Its Your checks section uses only
saved checks for the displayed averages. Benchmark results remain available in the
author-only Benchmark tab when `TRAFFICLENS_AUTHOR=1`.

```powershell
python scripts/run_detectors.py                     # per-image counts and timings for enabled models
python scripts/run_benchmark.py --dev               # cache raw detections for the development subset
python scripts/run_benchmark.py                     # full test set, standard and sliced modes
python scripts/run_benchmark.py --settings configs/default_settings.json   # explicit settings file
python scripts/tune_on_dev.py                       # guarded coarse grid and frozen final settings
python scripts/run_benchmark.py --evaluation-only --settings configs/final_settings.json --configured-confidence
python -c "from core.config import FINAL_SETTINGS_JSON; from core.evaluation import evaluate; evaluate(settings_json=FINAL_SETTINGS_JSON)"
```

The benchmark writes one line per (image, model, mode) to `results/raw_detections.jsonl`
and skips entries already cached for the selected settings fingerprint, so reruns only do
the missing work. `scripts/tune_on_dev.py` evaluates standard inference only on the guarded
development images, writes its per-setting metrics to `results/tune_dev_table.csv`, and
selects a read-only `configs/final_settings.json`. Pass that file to the evaluation-only
benchmark and evaluator to keep the final cache and `results/summary.json` tied to the
frozen settings hash. The sliced benchmark arm reuses the selected model settings with
the default tile configuration. A missing settings file stops a run rather than letting
it proceed without provenance.
Evaluation over that cache produces `results/evaluation_table.csv` and `results/summary.json`;
run the full benchmark first, because the development subset is excluded from every reported
statistic and only cached detections can be scored.

## Limitations

* Occlusion and overlap between vehicles cause undercounting.
* Night scenes and glare degrade detection quality.
* Small and distant vehicles are frequently missed.
* Only models from one architecture family are compared, so agreement between them is weaker evidence of reliability than agreement across families.
* The pretrained COCO detectors have no rickshaw class and may miss or mislabel local
  vehicle types. The optional one-class fine-tuned rickshaw pilot is separate, cannot
  detect other categories, and is not a validated replacement.
* Video tracking may assign duplicate or switched IDs. Occlusion can interrupt or merge
  tracks, so virtual-line inbound/outbound counts are not guaranteed to match unique vehicles.
  Video results are outside the evaluation and carry no accuracy claim.
* The Video tab uses a fitted 16:9, 4:3, or 21:9 stage beside the Traffic panel, with the
  panel below the stage on narrow screens. **Render presentation video** uses the source
  frame rate. A mask change requires rendering again before that render can be previewed
  or downloaded.
* Plate reading needs frontal or rear views at sufficient resolution and fails on distant,
  top-down, blurred, or night footage. Default models were built for other regions' plates
  and may misread local formats and scripts. A displayed plate may be wrong, is not
  evidence of identity, and must only be read with permission. The enlarged picture shows
  only what the camera captured and is blurry when the plate is small.
* Dashboard counts come from pretrained models and are not yet checked against ground
  truth in the app; `core.evaluation` computes that comparison offline, but its numbers
  are only as good as the human labelling pass they depend on.
* The test set counts derived from archive annotations still require a human labelling
  pass, and the licence of the supplied archive is unverified.

## Roadmap

* **Week 1 (delivered):** image counter, exports, validation, dashboard shell,
  documentation, test set scaffold.
* **Week 2 (delivered):** model registry retaining three pretrained implementations, with
  YOLOv8n and YOLOv8s enabled in the default pipeline and RT-DETR-L excluded by the owner
  decision; warmup and load
  timing, threshold sweep, detector comparison, and sliced inference, all behind one
  `Detector` protocol and covered by the test suite; plus the Reliability tab showing per
  model counts, the count range, and the two H2 agreement measures (count disagreement and
  class-aware box agreement) with a Reliability-tab sliced toggle.
  The two YOLO sizes expose model-capacity sensitivity, not architectural independence.
  See [`docs/model_exclusion.md`](docs/model_exclusion.md).
* **Week 3 (delivered):** video counting with a virtual line and ByteTrack is built. The Video
  tab accepts direct uploads (mp4, mov, m4v, avi, mkv, webm) without a provenance row; the user
  accepts responsibility via an in-tab notice. Sample clips stored in `data/samples/video/`
  still require a PROVENANCE.csv row. The tab provides a responsive live video/right-panel
  view, line presets and direction naming, a time range and frame stride, a three-frame view
  check, Stop for partial results, an optional source/licence note, per-class crossing counts,
  track and fragment counts, and a presentation-video render at source frame rate. The
  app prefers H.264 output and uses a bounded temporary JPEG replay when the browser cannot
  play the encoded result; the alternate MP4 is download-only. A crossing CSV includes time,
  class, and source-note metadata; results are cached by content hash and settings.
  History stores video filename, content hash, settings and counts, and the optional note only;
  video bytes are not stored. Uploaded files are processed on this computer and are not kept
  after processing. Video results are a demonstration and are never part of the evaluation.
* **Week 4 (implementation delivered):** stratified test-set build and audit artefacts,
  benchmark runner, ground-truth evaluation module, author-only Benchmark tab, blind
  labelling app, settings provenance, development read guard, learned error-prediction
  workflow, needs-review flagging, and SQLite run history are implemented. The user count
  check workflow and PostgreSQL history backend are also implemented.
  The remaining work is validation, not feature scaffolding: complete the required audited
  first-pass labels, run the predictor on the real evaluation set, assess its results, and
  verify the deployed database and application end to end.
