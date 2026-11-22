# Wireframe and visual target

This document describes the TrafficLens dashboard screens and their current visual
target. The five supplied mockups are in [`docs/design/`](design/); their sample values
are invented examples, not project results.

## Shared visual system

The page uses a navy background (`#0B1F3A`), a darker top bar (`#081528`), navy cards
(`#102A4C`), amber emphasis (`#F5A623`), and high-contrast light text. Cards have a
12-pixel radius and 16-pixel padding. The active tab and primary action use amber.
Vehicle colors stay consistent across labels and counts: car blue, bus coral, truck
purple, motorcycle green, rickshaw amber, and other gray, with the class name always
shown. The sidebar is collapsed initially and holds shared controls for the non-Video
tabs. Styles are loaded once from `app/ui/theme.css` through `app/ui/theme.py`.

## Overall frame

```text
+------------------------------------------------------------------------------------+
| TrafficLens                                                                          |
| Vehicle counting from a single image, with honest limits.                            |
+---------------------+----------------------------------------------------------------+
| SIDEBAR (collapsed) |  [ Image ] [ Video ] [ Reliability ] [ Evaluation ] [ History ] |
|                     +----------------------------------------------------------------+
| Global settings     |                                                                 |
|  [ Upload image  ]  |                   SELECTED TAB CONTENT                          |
|                     |                                                                 |
| Classes to count    |                                                                 |
|  [x] car            |                                                                 |
|  [x] motorcycle     |                                                                 |
|  [x] bus            |                                                                 |
|  [x] truck          |                                                                 |
|                     |                                                                 |
| Confidence [0.25]   |                                                                 |
|                     |                                                                 |
| Model: YOLOv8n      |                                                                 |
|                     |                                                                 |
| (o) Sliced inference|  (toggles the Reliability tab between full-frame and tiled)    |
|                     |                                                                 |
| [ Limitations v ]   |                                                                 |
+---------------------+----------------------------------------------------------------+
```

## Sidebar (live)

| Control | Behaviour |
| --- | --- |
| Upload image | Accepts JPG, JPEG, PNG, WEBP up to 15 MB. Invalid inputs raise a clear message in the Image and Reliability tabs. |
| Classes to count | Multiselect of car, motorcycle, bus, truck. All four selected by default. |
| Confidence | Slider from 0.05 to 0.95, default 0.25, step 0.05. Does not reload the model. |
| Model indicator | Static label showing YOLOv8n, the Image tab detector. The Reliability tab compares all registry models. |
| Sliced inference | Toggle, off by default. When on, the Reliability tab runs each model inside the tiled wrapper. No effect on the Image tab. |
| Limitations | Persistent expander listing the honest caveats. |

## Image tab (live)

The screen presents the original and annotated image, detection metrics, detections
table, and a traffic/plate summary. The existing sidebar supplies the image upload and
shared class and confidence controls; the upload empty state points the user there.

```text
+--------------------------------- 70% ----------------+ +-- 30% --+
| Original image               | Annotated image       | | Traffic |
|                              |                       | | panel   |
| Total · class counts · inference time                | | vehicle |
| Detection table                                        | | counts  |
|                                                        | | plates  |
|                                                       | | JSON/CSV|
+--------------------------------------------------------+ +---------+
```

* Before an upload, the tab shows a prompt to choose an image.
* Boxes use a consistent colour per class, and labels stay readable on dark and bright
  scenes.

## Reliability tab (live)

Compares the enabled default-pipeline models against each other on the uploaded image. The
current pipeline contains YOLOv8n and YOLOv8s. Every figure is
labelled "measured from the models" and carries no verdict about correctness.

```text
+-----------------------------------------------------------------------------+
| banner: numbers are measured between the models, not against real traffic   |
| caption: confidence, mode (standard or sliced), enabled model count, classes|
|                                                                             |
| Per model counts (measured from the models)                                 |
| +-------------------------------------------------------------------------+ |
| | Model | Total | car | motorcycle | bus | truck                          | |
| +-------------------------------------------------------------------------+ |
| [Lowest model total] [Highest model total] [Count range]        metrics    |
|                                                                             |
| Model agreement (measured from the models)                                  |
| +-------------------------------------------------------------------------+ |
| | Pair | Relation | Count disagreement | Box agreement                     | |
| +-------------------------------------------------------------------------+ |
| [Within: count disagreement] [Within: box agreement]                        |
| [Cross: not available (single family)]                              metrics|
+-----------------------------------------------------------------------------+
```

* Before an upload, the tab prompts for an image and shows no metrics.
* Count disagreement is the mean normalised per-class difference in [0, 1]; box agreement is
  class-aware IoU matching at 0.5. Definitions live in `docs/metrics.md`.
* Needs-review inputs are limited to within-family agreement and image/detection features.
  Cross-family agreement is undefined, not zero; H2 is not testable with the current models.
* The sidebar Sliced inference toggle reruns every model in tiled mode; the tables and
  metrics keep the same shape.

## Evaluation tab (live when the benchmark has been run)

If `results/evaluation_table.csv` does not exist, the tab keeps the honest "Planned for
Week 4" placeholder. Once `core.evaluation` has produced it, the tab shows the scored table,
the error by condition as a Plotly chart, and the labelling pass agreement.

```text
+-----------------------------------------------------------------------------+
| banner: measured against human ground truth, development subset excluded     |
| Per item table (Item, Condition, Ground Truth, models, range, agreement...)  |
| [Plotly grouped bars: mean absolute error by condition, one series per model]|
| Labelling pass agreement                                                     |
| [Items labelled twice] [Covered mean abs diff] [Identical fraction] [CI95]   |
+-----------------------------------------------------------------------------+
```

* The warning that fewer than 30 labelled items exist is surfaced when the summary sets it.

## Video tab (live)

The Video tab accepts direct file uploads (mp4, mov, m4v, avi, mkv, webm up to 1 GB) without
a provenance row. Sample clips in `data/samples/video/` with a PROVENANCE.csv row appear in
a dropdown with attribution. No provenance row is required for user-uploaded files; the user
accepts responsibility via an in-tab notice.

```text
+--------------------------------------------------------------------------------------+
| VIDEO CONTROLS                                                                        |
| [Upload video] [Sample clips ▾] [Start] [Stop] [Clear]                             |
| [Counting line placement · direction labels] [Quality ▾] [Options ▾]                |
|   Options: classes · rickshaw-aware · read plates · plate boxes · trails · export    |
|   time range · frame stride · include plate text in exports · burn plates into video |
|                                                                                      |
|  Video results are a demonstration, not an evaluation.                              |
|  Your video is processed on this computer and is not kept after processing.          |
|  [resolution · frame rate · frame count · duration]                                  |
|  [first frame preview with live counting-line overlay and direction labels]          |
|  [Run view check: detections on 3 sample frames]                                     |
|                                                                                      |
|  +-------------------------------- VIDEO (68%) --------------------+ + PANEL (32%) + |
|  | colored boxes · track IDs · short trails · line/arrows · readout | |Mask plates  | |
|  | live video / rendered composite                                 | |Vehicles     | |
|  |                                                                  | |passed + split| |
|  |                                                                  | |Counts/type   | |
|  |                                                                  | |Latest vehicle| |
|  |                                                                  | |zoomed plate  | |
|  |                                                                  | |Recent list   | |
|  +------------------------------------------------------------------+ |(scroll only) | |
|  Start / Stop / Clear     progress · frames/s · estimated time       +--------------+ |
|  Render presentation video · Download composite / CSV / JSON                         |
|  Live demonstration; counts depend on detector, angle, and tracker. Not an evaluation.|
+--------------------------------------------------------------------------------------+
```

* No video bytes are stored in the history database. Video history contains the filename,
  content hash, settings hash, optional source/licence note, range, status, and counts only;
  plate history fields are limited to whether reading was enabled and the two plate totals.
* The source/licence note is included in the run summary JSON and crossing CSV metadata row
  (or in each crossing row when crossings exist).
* The right-hand panel updates with the latest crossing; delayed plate readings remain
  associated with their originating track. Only the recent-crossings list scrolls.
* Plate reading defaults on in Video when both local models are present. The screen is
  full-text by default; **Mask plates** applies immediately to the panel and must be used
  for any recording. Both plate export options remain off by default.
* **Render presentation video** uses the source frame rate. H.264 is selected through
  ffmpeg when available; otherwise the app reports its mp4v fallback.
* The result is cached by content hash, settings hash, line, selected range, and export
  options so reruns and downloads do not repeat inference.
* "Partial" is appended to the success message when the Stop button was used.

## History tab (live)

The local history tab discloses that uploaded filenames are stored and that image bytes
are not. It provides filename and model filters, a run table, a model-results detail view,
CSV export, per-run deletion, and clear-history confirmation. SQLite database errors are
shown without disabling image counting. The right-hand Review queue card provides a blind queue,
exact-image re-upload check, seven category count inputs, a reveal step, append-only
correction save, per-model signed-error and range comparison, a descriptive flagged/
unflagged aggregate, and correction CSV export. Corrections are user reported, never
written to `LABELS.csv`, and never used to change a model or setting.

```text
+--------------------------------------------------------------------------+
| Pilot, Dhaka imagery; human pass consistency; fine-tuned pilot and overlap|
| +--------------------------- 60% ----------------+ +----- 40% ----------+|
| | Run table, filters, details, export, clear     | | Review queue card  ||
| |                                               | | image + count form ||
| +-----------------------------------------------+ +--------------------+|
+--------------------------------------------------------------------------+
```

On narrow screens the two-column layouts collapse to one column and the right-side
panel moves below the primary content. Keyboard focus is outlined in amber; controls
retain visible labels and minimum touch-target sizing.
