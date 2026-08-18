# tests/test_run_pipeline.py
# ─────────────────────────────────────────────────────────────────
# Unit tests for pipeline/run_pipeline.py — the video → JSONL CLI.
#
# `cv2.VideoCapture` is replaced by a fake that yields a fixed number of
# frames, and YOLO by the FakeYOLO fixture, so a full pipeline run happens
# in-memory with no video file decoding and no model weights.
# ─────────────────────────────────────────────────────────────────

import json

import pytest

from pipeline import run_pipeline

FPS = 10.0

INSIDE_BILLING = {"x1": 130.0, "x2": 170.0}


class FakeCapture:
    """Stand-in for cv2.VideoCapture yielding `frame_count` blank frames."""

    def __init__(self, frame_count=3, fps=FPS, opened=True):
        self._remaining = frame_count
        self.frame_count = frame_count
        self.fps = fps
        self._opened = opened
        self.released = False

    def isOpened(self):
        return self._opened

    def get(self, prop):
        import cv2
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return self.frame_count
        return 0

    def read(self):
        if self._remaining <= 0:
            return False, None
        self._remaining -= 1
        return True, f"frame-{self.frame_count - self._remaining}"

    def release(self):
        self.released = True


def _detection(track_id, x1, x2, y2=50.0, confidence=0.9):
    return {
        "bbox": [x1, 0.0, x2, y2],
        "confidence": confidence,
        "track_id": track_id,
    }


@pytest.fixture()
def video_file(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"not really a video")
    return str(path)


@pytest.fixture()
def capture(monkeypatch):
    """Patch cv2.VideoCapture; mutate `.instance` to change behaviour."""
    holder = {"instance": FakeCapture()}

    def fake_video_capture(path):
        holder["path"] = path
        return holder["instance"]

    monkeypatch.setattr(run_pipeline.cv2, "VideoCapture", fake_video_capture)
    return holder


class TestValidation:

    def test_missing_video_exits(self, tmp_path, layout_file, fake_yolo, capture):
        with pytest.raises(SystemExit) as exc_info:
            run_pipeline.run(str(tmp_path / "absent.mp4"), layout_path=layout_file)

        assert exc_info.value.code == 1

    def test_missing_layout_exits(self, tmp_path, video_file, fake_yolo, capture):
        with pytest.raises(SystemExit) as exc_info:
            run_pipeline.run(video_file, layout_path=str(tmp_path / "absent.json"))

        assert exc_info.value.code == 1

    def test_unopenable_video_exits(self, video_file, layout_file, fake_yolo, capture):
        capture["instance"] = FakeCapture(opened=False)

        with pytest.raises(SystemExit) as exc_info:
            run_pipeline.run(video_file, layout_path=layout_file)

        assert exc_info.value.code == 1


class TestRun:

    def test_events_are_written_to_jsonl(
        self, tmp_path, video_file, layout_file, fake_yolo, capture
    ):
        fake_yolo.detections = [_detection(1, **INSIDE_BILLING)]
        output = tmp_path / "out" / "events.jsonl"

        events = run_pipeline.run(
            video_file,
            layout_path=layout_file,
            output_path=str(output),
            camera_id="cam_42",
        )

        written = [json.loads(line) for line in output.read_text().splitlines()]
        assert written == events
        assert [e["event_type"] for e in events[:3]] == [
            "ENTRY", "ZONE_ENTER", "BILLING_QUEUE_JOIN",
        ]
        assert {e["camera_id"] for e in events} == {"cam_42"}
        assert {e["store_id"] for e in events} == {"store_test"}
        assert capture["instance"].released is True

    def test_visitors_still_on_screen_are_flushed_as_exit(
        self, tmp_path, video_file, layout_file, fake_yolo, capture
    ):
        fake_yolo.detections = [_detection(1, **INSIDE_BILLING)]

        events = run_pipeline.run(
            video_file,
            layout_path=layout_file,
            output_path=str(tmp_path / "events.jsonl"),
        )

        assert events[-1]["event_type"] == "EXIT"

    def test_frames_are_skipped_according_to_skip_frames(
        self, tmp_path, video_file, layout_file, fake_yolo, capture
    ):
        capture["instance"] = FakeCapture(frame_count=6)
        fake_yolo.detections = [_detection(1, **INSIDE_BILLING)]

        run_pipeline.run(
            video_file,
            layout_path=layout_file,
            output_path=str(tmp_path / "events.jsonl"),
            skip_frames=1,
        )

        assert len(fake_yolo.calls) == 3, "every other frame is processed"

    def test_empty_video_produces_no_events(
        self, tmp_path, video_file, layout_file, fake_yolo, capture
    ):
        capture["instance"] = FakeCapture(frame_count=0)
        output = tmp_path / "events.jsonl"

        events = run_pipeline.run(
            video_file, layout_path=layout_file, output_path=str(output)
        )

        assert events == []
        assert output.read_text() == ""

    def test_pos_transactions_are_loaded_from_the_given_path(
        self, tmp_path, video_file, layout_file, fake_yolo, capture, monkeypatch
    ):
        pos_path = tmp_path / "pos.json"
        pos_path.write_text(json.dumps([{"timestamp": "2026-01-01T00:00:00+00:00"}]))
        loaded = {}
        original = run_pipeline.load_pos_transactions

        def spy(path):
            loaded["path"] = path
            return original(path)

        monkeypatch.setattr(run_pipeline, "load_pos_transactions", spy)
        fake_yolo.detections = [_detection(1, **INSIDE_BILLING)]

        run_pipeline.run(
            video_file,
            layout_path=layout_file,
            output_path=str(tmp_path / "events.jsonl"),
            pos_path=str(pos_path),
        )

        assert loaded["path"] == str(pos_path)

    def test_progress_logging_does_not_break_long_runs(
        self, tmp_path, video_file, layout_file, fake_yolo, capture
    ):
        capture["instance"] = FakeCapture(frame_count=100)
        fake_yolo.detections = [_detection(1, **INSIDE_BILLING)]

        events = run_pipeline.run(
            video_file,
            layout_path=layout_file,
            output_path=str(tmp_path / "events.jsonl"),
        )

        assert len(fake_yolo.calls) == 100
        assert events[-1]["event_type"] == "EXIT"

    def test_zero_fps_video_falls_back_to_default_fps(
        self, tmp_path, video_file, layout_file, fake_yolo, capture
    ):
        capture["instance"] = FakeCapture(frame_count=2, fps=0.0)
        fake_yolo.detections = [_detection(1, **INSIDE_BILLING)]

        events = run_pipeline.run(
            video_file, layout_path=layout_file,
            output_path=str(tmp_path / "events.jsonl"),
        )

        assert events, "a 0-FPS header must not stop processing"


class TestCli:

    def test_main_forwards_arguments_to_run(self, monkeypatch, tmp_path):
        recorded = {}
        monkeypatch.setattr(run_pipeline, "run", lambda **kwargs: recorded.update(kwargs))
        monkeypatch.setattr("sys.argv", [
            "run_pipeline",
            "--video", "clip.mp4",
            "--layout", "layout.json",
            "--output", "out.jsonl",
            "--pos", "pos.json",
            "--model", "weights.pt",
            "--conf", "0.5",
            "--lost", "4",
            "--skip", "2",
            "--camera", "cam_07",
            "--staff-threshold", "60",
        ])

        run_pipeline.main()

        assert recorded == {
            "video_path": "clip.mp4",
            "layout_path": "layout.json",
            "output_path": "out.jsonl",
            "pos_path": "pos.json",
            "model_path": "weights.pt",
            "confidence": 0.5,
            "max_lost_seconds": 4.0,
            "skip_frames": 2,
            "camera_id": "cam_07",
            "staff_threshold": 60.0,
        }

    def test_main_requires_a_video(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["run_pipeline"])

        with pytest.raises(SystemExit):
            run_pipeline.main()
