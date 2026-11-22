# Plate-reading pilot check

This pilot evaluates pretrained plate reading on cropped plate images supplied by the
operator. Use only footage and plate crops you have the right to use. Keep the image
folder and the true-text CSV outside this repository; the checker refuses repository
paths for both inputs. Never add real plate crops, plate text, or the CSV to Git or
`data/`.

The CSV needs one row per crop with the exact basename and the true text entered by the
operator. Start from [`plate_check_template.csv`](plate_check_template.csv). Supported
image types are JPG, JPEG, PNG, and WEBP.

Run from the project root:

```powershell
.\.venv\Scripts\python.exe scripts\check_plates.py `
  --images "C:\private\plate-crops" `
  --labels "C:\private\plate-truth.csv" `
  --footage-type "describe the footage" `
  --output results\plate_check.json
```

The script uses the configured default local plate reader and writes only aggregate
counts, median detected/crop widths, and the character error rate for legible
misreads. It does not write image bytes, true text, or recognized text. The JSON label
has the form `pilot, n=<N>, footage type: <type>`. Counts use `n`, never a percentage
headline. Character error rate is the total edit distance divided by the total number
of true-text characters in the legible-but-misread group; it is a decimal value, not a
percentage.

The four mutually exclusive groups are:

* **plates present but not detected** — a supplied plate crop produced no plate box.
* **detected but not legible** — a box was found but was too small or failed the
  pre-registered confidence/text requirements.
* **legible but misread** — recognized text passed the requirements but differs from
  the operator-entered true text.
* **read exactly right** — recognized text equals the operator-entered true text.

Each group includes its count and median detected plate width in pixels; the median is
null when no width is available or the group is empty. A missing or unreadable image,
duplicate label, or filename mismatch stops the run.

## Decision guide

* Mostly not legible means the footage is the limit and training will not help.
* Plates often not detected means the detector is the weak part.
* Legible plates often misread means the text reader is the weak part.
* Mostly correct means leave it alone.

This is a pilot description, not an evaluation result or model-training workflow. Do
not train or fine-tune anything from this report.
