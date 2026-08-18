# tests/test_detect.py
# ─────────────────────────────────────────────────────────────────
# Unit tests for pipeline/detect.py — the mode-driven CCTV pipeline
# (entrance tripwire, billing polygon, browsing zones, backoffice).
#
# Video IO and YOLO are faked: frames are blank numpy arrays so the real
# OpenCV drawing calls still run, while VideoCapture/VideoWriter and the
# model are stubs. That keeps the event state machines under test.
# ─────────────────────────────────────────────────────────────────

import json
from datetime import datetime, timezone

import numpy as np
import pytest

from pipeline import detect

WIDTH, HEIGHT = 400, 200
FPS = 10.0
LINE_Y = 80          # HEIGHT * 0.40 default line_pct

BILLING_POLYGON = [[200, 100], [400, 100], [400, 200], [200, 200]]
BROWSING_ZONES = [
    {"zone_id": "skincare", "polygon": [[0, 0], [200, 0], [200, 200], [0, 200]]},
    {"zone_id": "makeup", "polygon": [[200, 0], [400, 0], [400, 200], [200, 200]]},
]


class FakeCapture:
    def __init__(self, frame_count, fps=FPS, opened=True):
        self._remaining = frame_count
        self.frame_count = frame_count
        self.fps = fps
        self._opened = opened
        self.released = False

    def isOpened(self):
        return self._opened

    def get(self, prop):
        import cv2
        return {
            cv2.CAP_PROP_FPS: self.fps,
            cv2.CAP_PROP_FRAME_COUNT: self.frame_count,
            cv2.CAP_PROP_FRAME_WIDTH: WIDTH,
            cv2.CAP_PROP_FRAME_HEIGHT: HEIGHT,
        }.get(prop, 0)

    def read(self):
        if self._remaining <= 0:
            return False, None
        self._remaining -= 1
        return True, np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class FakeWriter:
    def __init__(self):
        self.frames = 0
        self.released = False

    def write(self, frame):
        self.frames += 1

    def release(self):
        self.released = True


class ScriptedModel:
    """
    Fake YOLO whose `track()` returns one scripted detection list per frame.

    Each script entry is a list of `(track_id, cx, foot_y)` tuples.
    """

    def __init__(self, script):
        self.script = list(script)
        self.frame = 0

    def track(self, frame, **kwargs):
        detections = self.script[self.frame] if self.frame < len(self.script) else []
        self.frame += 1
        return [_FakeResult(detections)]


class _FakeTensor:
    def __init__(self, values, dtype=float):
        self._array = np.asarray(values, dtype=dtype)

    def cpu(self):
        return self

    def numpy(self):
        return self._array


class _FakeBoxes:
    def __init__(self, detections):
        self.xyxy = _FakeTensor(
            [[cx - 10, fy - 40, cx + 10, fy] for _, cx, fy in detections]
        )
        self.id = _FakeTensor([tid for tid, _, _ in detections], dtype=int)
        self.conf = _FakeTensor([0.9] * len(detections))


class _FakeResult:
    def __init__(self, detections):
        self.boxes = _FakeBoxes(detections) if detections else None


@pytest.fixture()
def video_file(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"not really a video")
    return str(path)


def _config_file(tmp_path, cameras):
    path = tmp_path / "camera_config.json"
    path.write_text(json.dumps(cameras), encoding="utf-8")
    return str(path)


@pytest.fixture()
def video_io(monkeypatch):
    """Patch VideoCapture/VideoWriter/YOLO and expose the fakes to the test."""
    holder = {
        "capture": FakeCapture(frame_count=0),
        "writer": FakeWriter(),
        "model": ScriptedModel([]),
    }
    monkeypatch.setattr(detect.cv2, "VideoCapture", lambda path: holder["capture"])
    monkeypatch.setattr(
        detect.cv2, "VideoWriter", lambda *args, **kwargs: holder["writer"]
    )
    monkeypatch.setattr(detect, "YOLO", lambda *args, **kwargs: holder["model"])
    # headless OpenCV builds have no GUI window support
    monkeypatch.setattr(detect.cv2, "destroyAllWindows", lambda: None)
    return holder


def _run(tmp_path, video_file, video_io, cameras, camera_id, script, **kwargs):
    video_io["capture"] = FakeCapture(frame_count=len(script))
    video_io["model"] = ScriptedModel(script)
    return detect.run(
        video_path=video_file,
        output_path=str(tmp_path / "events.jsonl"),
        output_video_path=str(tmp_path / "annotated.mp4"),
        config_path=_config_file(tmp_path, cameras),
        camera_id=camera_id,
        store_id="store_test",
        **kwargs,
    )


def _types(events):
    return [e["event_type"] for e in events]


class TestHelpers:

    def test_now_iso_is_utc(self):
        assert detect._now_iso().endswith("+00:00")

    def test_frame_to_iso_is_anchored_to_video_start(self):
        assert detect._frame_to_iso(1700000000.0, 10, 10.0) == (
            datetime.fromtimestamp(1700000001.0, tz=timezone.utc).isoformat()
        )

    def test_foot_y_is_the_box_bottom(self):
        assert detect._foot_y(0, 0, 100, 250) == 250

    def test_side_of_line(self):
        assert detect._side_of_line(50, 80) == detect.SIDE_ABOVE
        assert detect._side_of_line(80, 80) == detect.SIDE_BELOW
        assert detect._side_of_line(120, 80) == detect.SIDE_BELOW

    def test_point_in_polygon(self):
        square = [[0, 0], [100, 0], [100, 100], [0, 100]]
        assert detect._is_point_in_polygon(50, 50, square) is True
        assert detect._is_point_in_polygon(150, 50, square) is False
        assert detect._is_point_in_polygon(0, 50, square) is True, "edges count"

    def test_make_event_matches_ingest_schema(self):
        event = detect._make_event(
            event_type="ZONE_DWELL",
            track_id=42,
            confidence=0.87654,
            frame_iso="2026-01-01T00:00:00+00:00",
            store_id="store_test",
            camera_id="CAM_1",
            zone_id="skincare",
            dwell_ms=1500,
        )

        assert event["visitor_id"] == "visitor_0042"
        assert event["zone_id"] == "skincare"
        assert event["dwell_ms"] == 1500
        assert event["is_staff"] is False
        assert event["confidence"] == 0.877
        assert event["metadata"] == {"track_id": 42, "source": "spatial_polygon"}

    @pytest.mark.parametrize("event_type,source", [
        ("ENTRY", "tripwire"),
        ("EXIT", "tripwire"),
        ("ZONE_ENTER", "spatial_polygon"),
    ])
    def test_make_event_records_the_detection_source(self, event_type, source):
        event = detect._make_event(
            event_type, 1, 0.5, "2026-01-01T00:00:00+00:00", "s", "c"
        )

        assert event["metadata"]["source"] == source


class TestLoadCameraConfig:

    def test_returns_the_requested_camera(self, tmp_path):
        path = _config_file(tmp_path, {
            "CAM_1": {"mode": "browsing"},
            "CAM_2": {"mode": "entrance"},
        })

        assert detect.load_camera_config(path, "CAM_2") == {"mode": "entrance"}

    def test_missing_file_exits(self, tmp_path):
        with pytest.raises(SystemExit) as exc_info:
            detect.load_camera_config(str(tmp_path / "absent.json"), "CAM_1")

        assert exc_info.value.code == 1

    def test_unknown_camera_exits(self, tmp_path):
        path = _config_file(tmp_path, {"CAM_1": {"mode": "browsing"}})

        with pytest.raises(SystemExit) as exc_info:
            detect.load_camera_config(path, "CAM_9")

        assert exc_info.value.code == 1

    def test_invalid_json_exits(self, tmp_path):
        path = tmp_path / "camera_config.json"
        path.write_text("{not json", encoding="utf-8")

        with pytest.raises(SystemExit) as exc_info:
            detect.load_camera_config(str(path), "CAM_1")

        assert exc_info.value.code == 1


class TestRunValidation:

    def test_missing_video_exits(self, tmp_path, video_io):
        with pytest.raises(SystemExit) as exc_info:
            detect.run(
                video_path=str(tmp_path / "absent.mp4"),
                config_path=_config_file(tmp_path, {"CAM_1": {"mode": "entrance"}}),
                camera_id="CAM_1",
            )

        assert exc_info.value.code == 1

    def test_unopenable_video_exits(self, tmp_path, video_file, video_io):
        video_io["capture"] = FakeCapture(frame_count=1, opened=False)

        with pytest.raises(SystemExit) as exc_info:
            detect.run(
                video_path=video_file,
                config_path=_config_file(tmp_path, {"CAM_1": {"mode": "entrance"}}),
                camera_id="CAM_1",
            )

        assert exc_info.value.code == 1

    def test_model_load_failure_exits(self, tmp_path, video_file, video_io, monkeypatch):
        def boom(*args, **kwargs):
            raise OSError("weights missing")

        monkeypatch.setattr(detect, "YOLO", boom)
        video_io["capture"] = FakeCapture(frame_count=1)

        with pytest.raises(SystemExit) as exc_info:
            detect.run(
                video_path=video_file,
                config_path=_config_file(tmp_path, {"CAM_1": {"mode": "entrance"}}),
                camera_id="CAM_1",
            )

        assert exc_info.value.code == 1


class TestEntranceMode:

    CAMERAS = {"CAM_ENTRY": {"mode": "entrance", "tripwire": True}}

    def test_crossing_downwards_emits_entry(self, tmp_path, video_file, video_io):
        script = [
            [(1, 200, LINE_Y - 20)],   # above the line
            [(1, 200, LINE_Y + 20)],   # crossed below → ENTRY
        ]

        events = _run(
            tmp_path, video_file, video_io, self.CAMERAS, "CAM_ENTRY", script
        )

        assert _types(events) == ["ENTRY"]
        assert events[0]["visitor_id"] == "visitor_0001"
        assert events[0]["zone_id"] is None

    def test_crossing_upwards_emits_exit(self, tmp_path, video_file, video_io):
        script = [
            [(1, 200, LINE_Y + 20)],
            [(1, 200, LINE_Y - 20)],
        ]

        events = _run(
            tmp_path, video_file, video_io, self.CAMERAS, "CAM_ENTRY", script
        )

        assert _types(events) == ["EXIT"]

    def test_staying_on_one_side_emits_nothing(self, tmp_path, video_file, video_io):
        script = [[(1, 200, LINE_Y - 20)]] * 3

        assert _run(
            tmp_path, video_file, video_io, self.CAMERAS, "CAM_ENTRY", script
        ) == []

    def test_line_pct_from_config_overrides_the_argument(
        self, tmp_path, video_file, video_io
    ):
        cameras = {"CAM_ENTRY": {"mode": "entrance", "tripwire": True, "line_pct": 0.9}}
        # y=100 is below the default line (80) but above 0.9 * 200 = 180
        script = [[(1, 200, 20)], [(1, 200, 100)], [(1, 200, 190)]]

        events = _run(
            tmp_path, video_file, video_io, cameras, "CAM_ENTRY", script
        )

        assert _types(events) == ["ENTRY"]

    def test_tripwire_disabled_emits_nothing(self, tmp_path, video_file, video_io):
        cameras = {"CAM_ENTRY": {"mode": "entrance", "tripwire": False}}
        script = [[(1, 200, LINE_Y - 20)], [(1, 200, LINE_Y + 20)]]

        assert _run(
            tmp_path, video_file, video_io, cameras, "CAM_ENTRY", script
        ) == []


class TestBillingMode:

    CAMERAS = {"CAM_BILL": {"mode": "billing", "polygon": BILLING_POLYGON}}

    def test_entering_and_leaving_the_polygon(self, tmp_path, video_file, video_io):
        script = [
            [(1, 100, 150)],   # outside
            [(1, 300, 150)],   # inside  → JOIN
            [(1, 300, 150)],   # still inside → nothing
            [(1, 100, 150)],   # outside → ABANDON
        ]

        events = _run(
            tmp_path, video_file, video_io, self.CAMERAS, "CAM_BILL", script
        )

        assert _types(events) == ["BILLING_QUEUE_JOIN", "BILLING_QUEUE_ABANDON"]
        assert {e["zone_id"] for e in events} == {"billing"}

    def test_first_sighting_inside_the_zone_emits_join(
        self, tmp_path, video_file, video_io
    ):
        events = _run(
            tmp_path, video_file, video_io, self.CAMERAS, "CAM_BILL",
            [[(1, 300, 150)]],
        )

        assert _types(events) == ["BILLING_QUEUE_JOIN"]

    def test_default_polygon_is_used_when_config_omits_it(
        self, tmp_path, video_file, video_io
    ):
        cameras = {"CAM_BILL": {"mode": "billing"}}
        # The built-in fallback polygon covers x>=1200, y>=700
        script = [[(1, 1500, 900)]]

        events = _run(tmp_path, video_file, video_io, cameras, "CAM_BILL", script)

        assert _types(events) == ["BILLING_QUEUE_JOIN"]


class TestBrowsingMode:

    CAMERAS = {"CAM_SHELF": {"mode": "browsing", "zones": BROWSING_ZONES}}

    def test_zone_enter_exit_and_dwell(self, tmp_path, video_file, video_io):
        script = [
            [(1, 100, 100)],   # skincare
            [(1, 100, 100)],
            [(1, 300, 100)],   # → makeup
        ]

        events = _run(
            tmp_path, video_file, video_io, self.CAMERAS, "CAM_SHELF", script
        )

        assert _types(events) == [
            "ZONE_ENTER",           # skincare
            "ZONE_ENTER",           # makeup
            "ZONE_EXIT",            # skincare
            "ZONE_DWELL",
        ]
        dwell = events[-1]
        assert dwell["zone_id"] == "skincare"
        assert dwell["dwell_ms"] == pytest.approx(200, abs=1)

    def test_staying_in_a_zone_emits_a_single_enter(
        self, tmp_path, video_file, video_io
    ):
        script = [[(1, 100, 100)], [(1, 100, 100)]]

        events = _run(
            tmp_path, video_file, video_io, self.CAMERAS, "CAM_SHELF", script
        )

        assert _types(events) == ["ZONE_ENTER"]

    def test_default_zones_are_used_when_config_omits_them(
        self, tmp_path, video_file, video_io
    ):
        cameras = {"CAM_SHELF": {"mode": "browsing"}}
        # Built-in fallback: skincare covers x<900, 200<=y<=650
        script = [[(1, 100, 400)]]

        events = _run(tmp_path, video_file, video_io, cameras, "CAM_SHELF", script)

        assert [e["zone_id"] for e in events] == ["skincare"]

    def test_visitors_outside_every_zone_emit_nothing(
        self, tmp_path, video_file, video_io
    ):
        zones = [{"zone_id": "corner", "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]]}]
        cameras = {"CAM_SHELF": {"mode": "browsing", "zones": zones}}

        assert _run(
            tmp_path, video_file, video_io, cameras, "CAM_SHELF", [[(1, 300, 150)]]
        ) == []


class TestBackofficeMode:

    def test_backoffice_emits_no_customer_events(self, tmp_path, video_file, video_io):
        cameras = {"CAM_BACK": {"mode": "backoffice"}}
        script = [[(1, 100, 100)], [(1, 300, 180)]]

        assert _run(
            tmp_path, video_file, video_io, cameras, "CAM_BACK", script
        ) == []


class TestOutputsAndRobustness:

    CAMERAS = {"CAM_BILL": {"mode": "billing", "polygon": BILLING_POLYGON}}

    def test_events_are_written_as_jsonl(self, tmp_path, video_file, video_io):
        events = _run(
            tmp_path, video_file, video_io, self.CAMERAS, "CAM_BILL",
            [[(1, 300, 150)]],
        )

        written = [
            json.loads(line)
            for line in (tmp_path / "events.jsonl").read_text().splitlines()
        ]
        assert written == events

    def test_annotated_frames_are_written_and_streams_released(
        self, tmp_path, video_file, video_io
    ):
        _run(
            tmp_path, video_file, video_io, self.CAMERAS, "CAM_BILL",
            [[(1, 300, 150)]] * 3,
        )

        assert video_io["writer"].frames == 3
        assert video_io["writer"].released is True
        assert video_io["capture"].released is True

    def test_skip_frames_processes_every_nth_frame(
        self, tmp_path, video_file, video_io
    ):
        video_io["capture"] = FakeCapture(frame_count=6)
        model = video_io["model"] = ScriptedModel([[] for _ in range(6)])

        detect.run(
            video_path=video_file,
            output_path=str(tmp_path / "events.jsonl"),
            output_video_path=str(tmp_path / "annotated.mp4"),
            config_path=_config_file(tmp_path, self.CAMERAS),
            camera_id="CAM_BILL",
            skip_frames=2,
        )

        assert model.frame == 3

    def test_detection_failures_skip_the_frame(
        self, tmp_path, video_file, video_io, monkeypatch
    ):
        class FlakyModel(ScriptedModel):
            def track(self, frame, **kwargs):
                self.frame += 1
                if self.frame == 1:
                    raise RuntimeError("CUDA hiccup")
                return [_FakeResult([(1, 300, 150)])]

        video_io["capture"] = FakeCapture(frame_count=2)
        video_io["model"] = FlakyModel([])

        events = detect.run(
            video_path=video_file,
            output_path=str(tmp_path / "events.jsonl"),
            output_video_path=str(tmp_path / "annotated.mp4"),
            config_path=_config_file(tmp_path, self.CAMERAS),
            camera_id="CAM_BILL",
        )

        assert _types(events) == ["BILLING_QUEUE_JOIN"]

    def test_frames_without_track_ids_are_ignored(
        self, tmp_path, video_file, video_io
    ):
        assert _run(
            tmp_path, video_file, video_io, self.CAMERAS, "CAM_BILL", [[], []]
        ) == []

    def test_auto_output_video_path_is_derived_from_camera_id(
        self, tmp_path, video_file, video_io, monkeypatch
    ):
        recorded = {}

        def fake_writer(path, fourcc, fps, size):
            recorded["path"] = path
            return FakeWriter()

        monkeypatch.setattr(detect.cv2, "VideoWriter", fake_writer)
        video_io["model"] = ScriptedModel([[]])
        video_io["capture"] = FakeCapture(frame_count=1)
        monkeypatch.chdir(tmp_path)

        detect.run(
            video_path=video_file,
            output_path=str(tmp_path / "events.jsonl"),
            config_path=_config_file(tmp_path, self.CAMERAS),
            camera_id="CAM_BILL",
        )

        assert recorded["path"] == "outputs/cam_bill_annotated.mp4"

    def test_no_annotated_video_when_path_is_empty(
        self, tmp_path, video_file, video_io
    ):
        video_io["model"] = ScriptedModel([[]])
        video_io["capture"] = FakeCapture(frame_count=1)

        detect.run(
            video_path=video_file,
            output_path=str(tmp_path / "events.jsonl"),
            output_video_path="",
            config_path=_config_file(tmp_path, self.CAMERAS),
            camera_id="CAM_BILL",
        )

        assert video_io["writer"].frames == 0

    def test_zero_fps_header_falls_back_to_default(
        self, tmp_path, video_file, video_io
    ):
        video_io["capture"] = FakeCapture(frame_count=1, fps=0.0)
        video_io["model"] = ScriptedModel([[(1, 300, 150)]])

        events = detect.run(
            video_path=video_file,
            output_path=str(tmp_path / "events.jsonl"),
            output_video_path=str(tmp_path / "annotated.mp4"),
            config_path=_config_file(tmp_path, self.CAMERAS),
            camera_id="CAM_BILL",
        )

        assert _types(events) == ["BILLING_QUEUE_JOIN"]


class TestCli:

    def test_main_forwards_arguments_to_run(self, monkeypatch):
        recorded = {}
        monkeypatch.setattr(detect, "run", lambda **kwargs: recorded.update(kwargs))
        monkeypatch.setattr("sys.argv", [
            "detect",
            "--video", "clip.mp4",
            "--output", "out.jsonl",
            "--out-video", "annotated.mp4",
            "--config", "cams.json",
            "--model", "weights.pt",
            "--store-id", "store_9",
            "--camera-id", "CAM_5",
            "--line-pct", "0.6",
            "--conf", "0.5",
            "--skip", "3",
        ])

        detect.main()

        assert recorded == {
            "video_path": "clip.mp4",
            "output_path": "out.jsonl",
            "output_video_path": "annotated.mp4",
            "config_path": "cams.json",
            "model_path": "weights.pt",
            "store_id": "store_9",
            "camera_id": "CAM_5",
            "line_pct": 0.6,
            "confidence": 0.5,
            "skip_frames": 3,
        }

    def test_main_requires_a_video(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["detect"])

        with pytest.raises(SystemExit):
            detect.main()
