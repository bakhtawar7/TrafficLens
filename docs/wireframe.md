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

The page header contains only the TrafficLens name and an About link. Project status is
not repeated in tab headers or footers. User counts are checked in the Check a count tab.
Benchmark details are isolated from the user-facing tabs; known limitations, privacy,
licences and credits live in the About dialog.
Video uses one 16:9, 4:3 or 21:9 stage, preserving source aspect ratio with dark bars.
The right panel shares the stage row; at narrow widths it moves below the stage.

## Overall frame

```text
+------------------------------------------------------------------------------------+
| TrafficLens                                                        [About]           |
+---------------------+----------------------------------------------------------------+
| SIDEBAR (collapsed) | [ Image ] [ Video ] [ Reliability ] [ Check a count ] [ History ] |
|                     +----------------------------------------------------------------+
| Global settings     |                                                                 |
|                     |                   SELECTED TAB CONTENT                          |
|                     |                                                                 |
| Classes to count    |                                                                 |
|  [x] car            |                                                                 |
|  [x] motorcycle     |                                                                 |
|  [x] bus            |                                                                 |
|  [x] truck          |                                                                 |
|                     |                                                                 |
| Confidence [0.25]   |                                                                 |
|                     |                                                                 |
+---------------------+----------------------------------------------------------------+
```

## Sidebar (live)

| Control | Behaviour |
| --- | --- |
| Classes to count | Multiselect of car, motorcycle, bus, truck. All four selected by default. |
| Confidence | Slider from 0.05 to 0.95, default 0.25, step 0.05. Does not reload the model. |
| Other controls | Image upload and plate settings live on Image; sliced inference lives on Reliability; Video controls live on Video. |

## Image tab (live)

The screen presents the image uploader, image plate controls, original and annotated
image, detection metrics, detections table, and a traffic/plate summary. Shared class
and confidence controls remain in the sidebar.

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
current pipeline contains YOLOv8n and YOLOv8s. Range and agreement values describe differences between the enabled models.

```text
+-----------------------------------------------------------------------------+
| Upload comparison image · Sliced inference · confidence · classes           |
|                                                                             |
| Per model counts (measured from the models)                                 |
| +-------------------------------------------------------------------------+ |
| | Model | Total | car | motorcycle | bus | truck                          | |
| +-------------------------------------------------------------------------+ |
| [Lowest model total] [Highest model total] [Count range]                 |
|                                                                             |
| Model agreement (measured from the models)                                  |
| +-------------------------------------------------------------------------+ |
| | Pair | Relation | Count disagreement | Box agreement                     | |
| +-------------------------------------------------------------------------+ |
| [Within: count disagreement] [Within: box agreement]                        |
| [Cross: Not available]                                                 |
| [Needs review: Not available]                                          |
+-----------------------------------------------------------------------------+
```

* Before an upload, the tab prompts for an image and shows no metrics.
* Count disagreement is the mean normalised per-class difference in [0, 1]; box agreement is
  class-aware IoU matching at 0.5. Definitions live in `docs/metrics.md`.
* Needs-review inputs are limited to within-family agreement and image/detection features.
  Cross-family agreement is undefined, not zero; H2 is not testable with the current models.
* The Sliced inference toggle on this tab reruns every model in tiled mode; the tables and
  metrics keep the same shape.

## Check a count tab

The default source is the latest result in this session. A selector also offers saved
image/video runs from History and a new image upload. Saved media must be uploaded again
because History does not retain image or video bytes. A video uses a representative frame;
the entered categories are the vehicles that crossed the line.

```text
+-----------------------------------------------------------------------------+
| Choose what to check · fixed-ratio image/frame (boxes hidden)               |
| Car [       ] Not sure · Bus [       ] Not sure · ...                        |
| Motorcycle [ ] · Rickshaw [ ] · Other [ ]                                    |
| [Compare, disabled until a count is entered]                                 |
| After Compare: Your count | each model | signed difference | total rows     |
| One sentence per model · count-range statement · horizontal differences     |
| [Show detections, initially off] · [Save this check]                         |
| Your checks · date · file · total differences · Export CSV · Delete          |
| From your saved checks · average absolute and signed differences             |
+-----------------------------------------------------------------------------+
```

* No model output or comparison is shown before Compare.
* Each category starts empty and has a Not sure flag. Not sure values do not enter
  differences or totals; only entered, known fields contribute to comparison totals.
* Saved checks append the run reference, timestamp, entered fields, and flags to History.
  They do not update labels, model outputs, or settings.
* The empty Your checks state is one line: "No checks yet. Process an image, then enter
  your count."

## Benchmark tab (author-only)

The former benchmark Evaluation content remains available only when
`TRAFFICLENS_AUTHOR=1` is set before launching the app. It reads the saved results at
runtime and contains error by model, labeller consistency, hypotheses, error by condition,
and per-image details. Its "Actual Error" source column is displayed as "Range midpoint
error" with a formula tooltip; see `docs/metrics.md`.

## Video tab (live)

The Video tab accepts direct file uploads (mp4, mov, m4v, avi, mkv, webm up to 1 GB) without
a provenance row. Sample clips in `data/samples/video/` with a PROVENANCE.csv row appear in
a dropdown with attribution. No provenance row is required for user-uploaded files; the user
accepts responsibility via an in-tab notice.

```text
+--------------------------------------------------------------------------------------+
| VIDEO CONTROLS                                                                        |
| [Upload video] [Sample clips ▾] [Start] [Stop] [Clear]                             |
| [Quality ▾] [Options ▾: Frame ratio · classes · rickshaw-aware · plates · mask]    |
|   Options: plate frames · trails · time range · frame stride · export choices         |
| [Counting line placement · direction labels]                                        |
|                                                                                      |
|  Your video is processed on this computer and is not kept after processing.          |
|  [resolution · frame rate · frame count · duration]                                  |
|  [one state: uploaded preview · live annotated frames · processed result]             |
|                                                                                      |
|  +-------------------------------- VIDEO (68%) --------------------+ + PANEL (32%) + |
|  | colored boxes · track IDs · short trails · line/arrows · readout | |Traffic      | |
|  | fixed-ratio fitted stage                                         | |Vehicles     | |
|  |                                                                  | |passed + split| |
|  |                                                                  | |Counts/type   | |
|  |                                                                  | |Latest vehicle| |
|  |                                                                  | |zoomed plate  | |
|  |                                                                  | |Recent list   | |
|  +------------------------------------------------------------------+ |(scroll only) | |
|  Start / Stop / Clear · progress                    Download video / CSV / JSON       |
|  Render presentation video                                                              |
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
* The screen has one active stage. On playback fallback it uses a capped temporary JPEG
  replay with Play/Pause and a position slider; the encoded file is offered only for
  download. Temporary files are cleaned on Clear and when a new source is selected.
* **Render presentation video** uses the selected stage ratio and source frame rate.
* The result is cached by content hash, settings hash, line, selected range, and export
  options so reruns and downloads do not repeat inference.
* "Partial" is appended to the success message when the Stop button was used.

## History tab (live)

The local history tab discloses that uploaded filenames are stored and that image bytes
are not. It provides filename and model filters, a run table, a model-results detail view,
CSV export, per-run deletion, clear-history confirmation, and a **Check count** button for
each saved image or video run. The button opens Check a count with that run selected.
Saved checks live in the Check a count tab. Older review records are migrated and remain
available there.

```text
+--------------------------------------------------------------------------+
| +--------------------------- 60% ----------------+ +----- 40% ----------+|
| | Run table, filters, details, export, clear     | | Check count buttons||
| +-----------------------------------------------+ +--------------------+|
+--------------------------------------------------------------------------+
```

On narrow screens the two-column layouts collapse to one column and the Video panel
moves below the stage. Keyboard focus is outlined in amber; controls retain visible
labels and minimum touch-target sizing. Benchmark details remain outside the user task
workflow.
