# Live view implementation progress

## Stage A — live tracking view and traffic panel

**Status:** Implemented. Automated validation passed.

- Added the live video workflow, in-place traffic panel, crossing feed, replay slider,
  composite-video/CSV/summary downloads, quality presets, and measured-throughput control.
- Added static traffic counts and detection thumbnails to the Image tab.
- Added enabled-model filtering for image comparison and video processing. RT-DETR-L
  remains excluded. Rickshaw-aware results are reconciled only when that mode is on.
- Uploaded sources and generated outputs use temporary directories. Clear, source
  replacement, processing errors, and release of session state clean up temporary data.
- Added synthetic coverage for feed ordering/filtering, tally math, crop selection,
  overlays, composite sizing, rickshaw-off result parity, partial Stop results, temp
  cleanup, replacement cleanup, and the Streamlit panels.

### Test results

- Full suite: **450 passed, 4 skipped**.
- Streamlit AppTest coverage verified the panel in the Video and Image tabs.
- Browser inspection verified the idle Video view, source controls, tally panel, and
  demonstration disclaimer. No real video was processed in the browser.

### Not verified

- Machine-specific throughput values for Fast, Balanced, and Full were not collected;
  the UI provides a local benchmark action, but it was not run against a real clip.
- Detector inference, actual crossing feed/replay, and H.264 playback were not tested
  with an uploaded or sample video.
- Cleanup on a simulated released session state is covered; the timing of cleanup on an
  actual browser disconnect was not integration-tested.
- Responsive behavior on a narrow browser viewport was not visually tested.
