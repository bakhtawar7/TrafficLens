# Plate-reader timing and adaptive schedule

## Adaptive schedule

Plate inference is opt-in. The tracker skips vehicles below the configured vehicle
width/height minimum and samples only while the vehicle is within the configured
approach band around the counting line or during the configured post-crossing window.
It samples at most once per five source frames by default, keeps at most eight plate
readings per track, and stops sampling a track after a reading passes the plate-width
and combined-confidence thresholds. Candidate plates under 60 pixels wide are not
sent to OCR. Missing, too-small, and low-confidence candidates are not guessed or
carried to another track.

The display zoom helper crops with a 6% margin and resizes to 260 pixels wide using
cubic interpolation while preserving aspect ratio. It does not sharpen, denoise, or
alter characters. It marks crops under 60 original pixels as low resolution and
returns a placeholder for an unavailable crop.

## Local timing

Measured 2026-11-22 on Windows 11 Pro, Intel Core i5-1145G7, 7.7 GiB RAM. The local
ONNX Runtime selected its CPU execution provider. Model files were already cached; all
three SHA-256 values matched `configs/plate_model_hashes.json`. Tesseract's Python
wrapper is installed, but its executable is not, so the Tesseract fallback is
unavailable on this machine.

| Measurement | Result |
| --- | ---: |
| Plate detector per synthetic vehicle crop | 72.348 ms |
| OCR per synthetic plate crop | 10.617 ms |
| Video pipeline, plate reading off | 149.46 frames/s median |
| Video pipeline, plate reading on | 121.56 frames/s median |

Detector and OCR timings are the mean of 20 calls after three warm-ups on synthetic
OpenCV crops containing only generated rectangles and the text `SYNTH42`. Pipeline
timings are the median of three runs per mode on a generated 60-frame clip; the plate
reader used the local ONNX models, while the vehicle detector and tracker were
deterministic test doubles. These timings isolate the incremental plate work and are
not end-to-end performance claims for real traffic footage. The short synthetic runs
are machine- and codec-dependent.

## Video quality preset throughput

Measured on the same machine with a 30-frame, 1280 × 720 synthetic MP4 containing only
OpenCV-drawn rectangles and the generated text `SYNTH42`. Each row is the median of
three runs. The benchmark used a deterministic synthetic vehicle detector and tracker
plus the locally cached ONNX plate detector when plate reading was enabled. It measures
the live counting loop, including frame decode, tracking, live-panel composition, and
video writes; it does not measure Streamlit network/render overhead or the final H.264
transcode. The synthetic scene did not produce a readable plate, so this is not a
real-footage speed prediction.

| Quality preset | Max inference dimension | Frame stride | Plates off (processed frames/s) | Plates on (processed frames/s) |
| --- | ---: | ---: | ---: | ---: |
| Fast | 640 px | 2 | 19.66 | 16.72 |
| Balanced | 960 px | 1 | 16.52 | 12.32 |
| Full | Original size | 1 | 16.13 | 15.92 |

These are synthetic pipeline measurements, not guaranteed rates for enabled vehicle
models or real footage. The live UI updates at about ten refreshes per second regardless
of the measured processing throughput.

No real footage or real plate image was used. These timings are not an evaluation of
recognition quality.
