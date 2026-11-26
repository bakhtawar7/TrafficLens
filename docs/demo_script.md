# Demo script

A 3–5 minute run sheet for demonstrating TrafficLens to a first-time audience.
Timestamps are approximate; adjust to your machine's speed.

Describe only the result and controls visible in the app. Do not make quality
claims about model outputs or a participant's count.

---

## Pre-demo checklist

- [ ] Virtual environment activated: `.venv\Scripts\Activate.ps1` (Windows) or
  `source .venv/bin/activate` (Linux/macOS)
- [ ] App running: `streamlit run app/main.py` — browser open at `http://localhost:8501`
- [ ] Sample images ready: copies of `data/samples/` images (or any street images) on
  the desktop or in Downloads
- [ ] A short video clip (≤ 60 s, street-level, ideally with crossing traffic) on the
  desktop — footage you have the right to show, such as your own footage or a CC0 clip
- [ ] If recording the demonstration, keep **Mask plates** on throughout the recording
- [ ] Fallback: screenshots in `docs/screenshots.md` and cached results in
  `data/history.db` if live processing is slow

---

## Segment 1 — Normal image count and range (0:00–1:00)

1. Open the **Image** tab.  Show the empty state: "Upload a JPG, JPEG, PNG, or WEBP
   image in the sidebar."
2. Upload a **day, medium-density** sample image from the desktop.
3. Point out: original image on the left, annotated image on the right, metric tiles
   below.  Read the total vehicle count and per-class breakdown aloud.
4. Move to the **Reliability** tab. Point out the count range and within-family
   agreement for YOLOv8n and YOLOv8s. Say: "These are measured between two sizes
   in one model family, not against ground truth. Cross-family agreement is not
   available."
5. Show the available needs-review signal. Say: "This signal reflects model
   agreement and does not change the displayed count."

---

## Segment 2 — Threshold change (1:00–1:30)

1. Return to the sidebar.  Move the confidence threshold from 0.25 to 0.50.
2. Watch the count update. Explain: "Changing the threshold changes which
   detections are included, so the count may change."

---

## Segment 3 — High-disagreement case and reliability status (1:30–2:00)

1. Upload a **dense or night** sample image.
2. On the Reliability tab, compare the two enabled YOLO sizes.
3. Say: "The models disagree more on this image. The needs-review signal
   reflects that difference."

---

## Segment 4 — Rickshaw-aware toggle (2:00–2:30)

1. Upload a **rickshaw scene** sample image (or any image).
2. On the Image tab, scroll to the toggle "Rickshaw aware mode (fine tuned)" and
   turn it on.
3. Point out the separate rickshaw detection box and the `Rickshaw count (fine tuned)`
   metric. Say: "This is a separate rickshaw result. It does not change the other
   displayed model counts."
4. Turn the toggle off.  Confirm the pretrained counts are unchanged.

---

## Segment 5 — Video upload, line placement, and totals (2:30–3:30)

1. Click the **Video** tab.
2. Explain that video counts describe crossings observed during this run.
3. Click "Upload a video file" and upload your demo clip. The local-processing/permission
   notice appears; optionally enter a source or licence note to include in run metadata
   and exports.
   Use only footage you have permission to show. If recording the demo, turn on
   **Mask plates** first and keep it on.
4. The tab shows resolution, frame rate, frame count, and duration.
5. Under **Counting line**, select the "Horizontal mid-frame" preset.  The first frame
   appears with the yellow line overlaid.  Optionally rename the directions.
6. In **Options**, point out that the enabled plate models default to on, that plate
   export options are off, and that **Mask plates** changes the on-screen panel.
7. Click **Run view check** — the app samples 3 frames and shows how many vehicles it
   found.  If zero: explain that the angle or scene may not suit these models.
8. Click **Start**. Show the live video on the left and the right-side panel; point out
   the per-type count and latest vehicle card. Show progress with frames/s and estimated time
   remaining.
9. When done: read one vehicle-type count, the inbound/outbound totals, the track count, and the ID
   fragment count.  Say: "Identity fragments mean the tracker lost and re-acquired a
   vehicle, which can cause a double count or a miss."
10. Confirm **Mask plates** remains on before any screen recording. Use **Render
    presentation video** to create the full-frame-rate composite; explain whether it
    used H.264 or mp4v before downloading.

---

## Segment 6 — Check a count yourself (3:30–4:15)

1. Open **Check a count** and choose the latest image result.
2. Count the visible vehicles yourself, entering one number per category. Leave any
   uncertain category empty or mark **Not sure**.
3. Point out that the model counts are hidden before comparison. Click **Compare**.
4. Read the per-category differences and total comparison. Turn on **Show detections**
   only after comparing.
5. Click **Save this check** and point out the new row under **Your checks**.
   Explain that the check is stored with this run and does not change its outputs.

---

## Segment 7 — History tab (4:15–4:45)

1. Show the filterable table of runs.
2. Click **Check count** on a saved row and confirm that **Check a count** opens with
   that run selected.
3. Click **Export history as CSV**.  Say: "This exports filenames, hashes, counts,
   and reliability metadata.  No image bytes are stored."
4. If time allows, show the clear-history confirmation flow.

---

## Limitations (4:45–5:00)

Open **About** and mention: "Vehicle visibility, image quality, and tracking can affect
counts. Check the listed limits and use the privacy controls for plate reading."

---

## Fallback plan

If the app is slow or the network is unavailable:

1. Use pre-captured screenshots listed in `docs/screenshots.md`.
2. Use runs already in `data/history.db` (History tab → Run history).
3. For the video segment: show the crossing CSV from a previous run as a download.

---

## Screenshots needed

See `docs/screenshots.md` for the full list.  The minimum set for this script:

| Screenshot | Segment |
|---|---|
| Image tab with annotated output and metrics | 1 |
| Reliability tab with count range and agreement | 1 |
| Reliability tab with high-disagreement image | 3 |
| Rickshaw mode — fine-tuned box and metric | 4 |
| Video tab — first frame with line overlay | 5 |
| Video tab — progress bar during processing | 5 |
| Video tab — results with inbound/outbound metrics | 5 |
| Check a count — entered count, comparison, and saved row | 6 |
| History tab — run detail view | 7 |
