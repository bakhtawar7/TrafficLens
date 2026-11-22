# TrafficLens project document

TrafficLens counts vehicles in user-supplied images and video. Image counts and
experimental live/video crossings are demonstrations, not evaluation results. The
detector, view angle, and tracker affect the output; ID fragments can cause double
counts or misses. No accuracy percentage is reported for live or video demonstrations.

## Default model pipeline

The default comparison enables YOLOv8n and YOLOv8s. Comparing two sizes exposes
sensitivity to model capacity; it does not provide architectural independence. RT-DETR-L
remains in the registry and its code and weights loader are retained, but it is excluded
from default execution by the owner decision. **Excluded by owner decision; the pilot
data does not show a significant difference** that can be generalized beyond the small
samples; the RT-DETR-L cache is sparse. Aggregate evidence and archived results are in
[`docs/model_exclusion.md`](docs/model_exclusion.md).

## Interface

The Streamlit dashboard uses a shared navy-and-amber theme and reusable cards across the
Image, Video, Reliability, Evaluation, and History screens. The Video view places the
live video beside its traffic panel; the other tabs retain their existing inputs and
workflow. Reference mockups and the current screen wireframe are in
[`docs/design/`](docs/design/) and [`docs/wireframe.md`](docs/wireframe.md).

## Optional number-plate reading

Plate reading runs only on a user-uploaded image or a video the user uploads or selects.
It is off by default in the Image tab. In the Video tab it defaults on only when both
local plate models are available and can be disabled in Options. Inference is local; no footage or OCR request is sent
to a remote service. Default model files are downloaded from their maintainers on first
use and cached outside the repository. The models are not used for lookups, watchlists,
registries, or matching vehicles across videos or sessions. Recognized text exists only
for the current run.

FastALPR 0.4.0 wraps the default detector from Open Image Models 0.5.1 and OCR model
from fast-plate-ocr 1.1.0; ONNX Runtime 1.32.0 runs both. Upstream project licenses are
MIT. The operator authorized implementation on the assumption that the default model
artifacts are licensed for this use; artifact-specific terms were not independently
verified and must be checked before deployment or redistribution. Model names,
attributions, source URLs, and SHA-256 hashes are in
`configs/plate_model_hashes.json`. Tesseract is an optional local fallback when its
executable and Python wrapper are installed; the app reports its availability.

The pre-registered pipeline runs plate detection only on tracked vehicles that meet the
minimum vehicle-size limits and are inside the band around the counting line. It samples
at most every five source frames and retains at most eight readings per track. A reading
must have a detected plate at least 60 pixels wide and combined detector/OCR confidence
at least 0.5. The displayed plate is selected by confidence-weighted voting over
qualifying readings. These defaults are not tuned on evaluation images. If no reading
qualifies, the interface says “plate not legible” and records not detected, too small,
or low confidence; it never guesses.

The adaptive schedule skips undersized/unusable vehicle crops, samples within the
approach band and post-crossing window, and stops after a confident read. The zoomed
picture uses a 6% crop margin and cubic resizing without sharpening or denoising; it
shows only what the camera captured and is blurry when the original plate is small.
Local synthetic-only timing is recorded in [`docs/plate_performance.md`](docs/plate_performance.md).

`configs/plate_formats.json` starts empty. A configured regular expression can add a
“matches expected format” status, but never changes recognized text.

## Ethics and privacy

Every safeguard implemented for plate reading:

1. Plate reading is disabled by default and requires an explicit user toggle.
2. It is limited to images and videos the user uploads or selects and has permission to
   use; the UI presents the privacy notice when enabled.
3. Inference and OCR run locally. User media is not transmitted; model weights may be
   downloaded from their maintainers on first use, with no user media in those requests.
4. There are no lookups, watchlists, registries, external plate searches, or
   cross-video/session vehicle matching.
5. Plate text and plate crops are kept in memory only. They are not written to the
   repository, data folders, temporary files, or history database.
6. History does not store plate text or crops. Crossing CSV and summary JSON omit plate
   text by default. Text is included in those exports only after the explicit export
   opt-in.
7. Composite video omits plate crops and text unless **Burn plates into the exported
   video** is explicitly selected. The **Mask plates** switch controls the live panel
   and the plate display in any rendered composite.
8. The Video panel shows full text locally by default when plate reading is available;
   the **Mask plates** switch immediately masks the middle characters and plate crops.
9. A plate with insufficient width or confidence is not shown as text. No format rule
   rewrites recognized text.
10. Clear and source replacement release in-memory plate observations, crops, and
    result buffers. Plate observations are cleared when the run finalizes. The plate pilot check accepts user data outside the repository and
    writes only aggregate counts, widths, and character error rate.
11. No model is trained or fine-tuned for plate reading.

## Honest limits

Plate reading needs frontal or rear views at sufficient resolution and fails on distant,
top-down, blurred, or night footage. Default models were built for other regions' plates
and may misread local formats and scripts. A displayed plate may be wrong. A plate is
not evidence of identity. The enlarged picture shows only what the camera captured and
is blurry when the plate is small. Use plate reading only with permission.

## Plate pilot check

See `docs/plate_check.md` for the template, command, report fields, and decision guide.
Use only footage and plate crops you have the right to use. The pilot is descriptive and
does not change model settings or train a model.
