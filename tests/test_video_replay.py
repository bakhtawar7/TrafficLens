from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np

from app.ui import video_tab


def test_replay_frames_are_bounded_and_downscaled(tmp_path, monkeypatch):
    source = tmp_path / "processed.avi"
    writer = cv2.VideoWriter(
        str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (1200, 600)
    )
    assert writer.isOpened()
    for index in range(5):
        frame = np.full((600, 1200, 3), index * 30, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    monkeypatch.setattr(video_tab, "_REPLAY_MAX_FRAMES", 2)
    replay_dir = tmp_path / "frames"
    replay_dir.mkdir()
    frames, frame_numbers = video_tab._create_replay_frames(source, replay_dir)

    assert len(frames) == len(frame_numbers) == 2
    assert frame_numbers == [0, 3]
    decoded = cv2.imread(str(frames[0]))
    assert decoded.shape[1] <= video_tab._REPLAY_MAX_DIMENSION
    assert decoded.shape[0] <= video_tab._REPLAY_MAX_DIMENSION


def test_stage_video_crops_composite_panel_without_scaling(tmp_path):
    source = tmp_path / "composite.avi"
    writer = cv2.VideoWriter(
        str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (400, 242)
    )
    assert writer.isOpened()
    frame = np.zeros((242, 400, 3), dtype=np.uint8)
    frame[:, :321] = (0, 180, 0)
    frame[:, 321:] = (0, 0, 220)
    writer.write(frame)
    writer.release()

    stage_bytes = video_tab._stage_video_bytes(source.read_bytes(), 321, 10.0)

    assert stage_bytes
    stage_path = tmp_path / "stage.mp4"
    stage_path.write_bytes(stage_bytes)
    capture = cv2.VideoCapture(str(stage_path))
    try:
        ok, stage = capture.read()
        assert capture.isOpened() and ok
        assert stage.shape == (242, 322, 3)
        assert float(stage[100, 200, 1]) > 120
        assert float(stage[100, 321].max()) < 50
    finally:
        capture.release()


def test_run_cleanup_removes_replay_temporary_files():
    replay_temporary = tempfile.TemporaryDirectory(prefix="trafficlens_test_replay_")
    replay_path = Path(replay_temporary.name)
    (replay_path / "frame.jpg").write_bytes(b"synthetic")
    run = {
        "stop_flag": [False],
        "thread": None,
        "updates": None,
        "replay_temporary": replay_temporary,
        "replay_frames": [replay_path / "frame.jpg"],
        "replay_frame_numbers": [0],
        "params": {},
    }

    video_tab._cleanup_run(run)

    assert not replay_path.exists()
    assert run["replay_frames"] == []
    assert run["replay_frame_numbers"] == []


def test_processing_exception_removes_output_temporary_directory(monkeypatch, tmp_path):
    def fail_processing(*_args, **_kwargs):
        raise RuntimeError("synthetic processing failure")

    monkeypatch.setattr(video_tab, "process_video_upload", fail_processing)
    params = {
        "cache_key": "synthetic",
        "path": tmp_path / "input.mp4",
        "detector": object(),
        "line_start": (0, 0),
        "line_end": (1, 1),
        "start_s": 0.0,
        "end_s": 1.0,
        "frame_stride": 1,
        "inbound_label": "Inbound",
        "outbound_label": "Outbound",
        "source_note": "",
        "trail_length": 12,
        "trails_enabled": True,
        "max_dimension": 1280,
        "quality_preset": "Balanced",
        "rickshaw_detector": None,
    }

    run = video_tab._start_live_run(params)
    run["thread"].join(timeout=5)

    assert run["done"]
    assert "synthetic processing failure" in run["error"]
    assert not Path(run["temporary"].name).exists()


def test_snapshot_is_png_and_masks_plate_crop_and_text(monkeypatch):
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    pattern = (np.indices((24, 60)).sum(axis=0) % 2 * 255).astype(np.uint8)
    frame[20:44, 20:80] = np.repeat(pattern[:, :, None], 3, axis=2)
    event = {
        "class": "car",
        "track_id": 7,
        "time_s": 1.5,
        "direction": "inbound",
        "frame": 45,
        "event_order": 0,
        "plate_status": "read",
        "plate_text": "SYNTH42",
        "plate_zoom_image": np.repeat(pattern[:, :, None], 3, axis=2),
    }
    state = {
        "tracks": [{"plate_xyxy": (20, 20, 80, 44)}],
        "tally": video_tab.live_panel.empty_tally(),
        "vehicles_in_view": 1,
        "elapsed_s": 1.5,
        "feed": [event],
        "plates_read": 1,
        "vehicles_crossed": 1,
    }
    observed = {}
    original_compose = video_tab.live_panel.compose_traffic_frame

    def compose(image, tally, **kwargs):
        observed["mask_plates"] = kwargs["mask_plates"]
        observed["burn_plates"] = kwargs["burn_plates"]
        observed["masked_region_variance"] = float(image[20:44, 20:80].var())
        return original_compose(image, tally, **kwargs)

    masked_text = []
    monkeypatch.setattr(video_tab.live_panel, "compose_traffic_frame", compose)
    monkeypatch.setattr(
        video_tab.plates,
        "mask_plate",
        lambda value: masked_text.append(value) or "MASKED",
    )

    data = video_tab._snapshot_png(
        {"latest": (frame, state)},
        None,
        {"plate_mode": True},
        mask_plates=True,
    )

    assert data is not None
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (
        360,
        640 + video_tab.live_panel.traffic_panel_width(640),
        3,
    )
    assert observed["mask_plates"] is True
    assert observed["burn_plates"] is True
    assert observed["masked_region_variance"] < float(frame[20:44, 20:80].var())
    assert masked_text == ["SYNTH42"]
