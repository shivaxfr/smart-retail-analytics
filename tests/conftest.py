# tests/conftest.py
# ─────────────────────────────────────────────────────────────────
# Shared pytest fixtures for the Store Intelligence test suite.
#
# Root problem solved here:
#   SQLite in-memory databases are connection-scoped. When FastAPI's
#   dependency injection creates a new Session, it opens a NEW connection,
#   which sees a completely empty (tableless) database — not the one the
#   test seeded.
#
# Fix:
#   Use SQLite file-based database with a unique name per test (via tmp_path
#   or a fixed test path), so all connections share the same physical file.
#   We patch `app.database.engine` and `app.database.SessionLocal` before
#   the test runs, and restore them after.
# ─────────────────────────────────────────────────────────────────

import importlib.util
import json
import sys
import types
import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# ─────────────────────────────────────────────────────────────────
# `ultralytics` is a multi-hundred-megabyte dependency (torch) that the
# pipeline modules import at module scope only to build a YOLO model.
# Unit tests never run a real network, so when the package is absent we
# register a stub module. Tests always inject their own fake model, so a
# real ultralytics install behaves identically.
# ─────────────────────────────────────────────────────────────────
if importlib.util.find_spec("ultralytics") is None:
    _stub = types.ModuleType("ultralytics")

    class _UnavailableYOLO:  # pragma: no cover - never instantiated in tests
        def __init__(self, *args, **kwargs):
            raise RuntimeError("ultralytics is not installed")

    _stub.YOLO = _UnavailableYOLO
    sys.modules["ultralytics"] = _stub

import app.database as db_module
from app.database import Base, get_db
from app.main import app


@pytest.fixture()
def client(tmp_path):
    """
    Provides a TestClient wired to a fresh, isolated SQLite test database.

    Uses a file-based SQLite DB (in pytest's tmp_path) so that all
    connections — from the test and from FastAPI's dependency injection —
    share the same physical file and see the same tables and rows.
    """
    db_file = tmp_path / f"test_{uuid.uuid4().hex}.db"
    db_url  = f"sqlite:///{db_file}"

    test_engine = create_engine(
        db_url, connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(bind=test_engine)
    TestingSession = sessionmaker(bind=test_engine, autocommit=False, autoflush=False)

    # Patch the module-level engine and SessionLocal used by FastAPI
    original_engine        = db_module.engine
    original_session_local = db_module.SessionLocal
    db_module.engine       = test_engine
    db_module.SessionLocal = TestingSession

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as c:
        # Also give tests direct DB access via c.db_session attribute
        c.db_session = TestingSession()
        yield c
        c.db_session.close()

    # Restore everything
    app.dependency_overrides.clear()
    db_module.engine       = original_engine
    db_module.SessionLocal = original_session_local
    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


# ─────────────────────────────────────────────────────────────────
# Vision-pipeline fixtures
#
# The pipeline modules expect YOLO/ByteTrack result objects shaped like
# `result.boxes.xyxy.cpu().numpy()`. The fakes below reproduce that shape
# so tracker/detector/emitter logic can be exercised deterministically
# without weights, GPU, or video files.
# ─────────────────────────────────────────────────────────────────

class FakeTensor:
    """Minimal stand-in for a torch tensor holding detection data."""

    def __init__(self, values, dtype=float):
        self._array = np.asarray(values, dtype=dtype)

    def cpu(self):
        return self

    def numpy(self):
        return self._array


class FakeBoxes:
    """Mimics `ultralytics` Results.boxes for a list of detections."""

    def __init__(self, detections):
        self.xyxy = FakeTensor([d["bbox"] for d in detections])
        self.conf = FakeTensor([d["confidence"] for d in detections])
        ids = [d.get("track_id") for d in detections]
        self.id = None if any(i is None for i in ids) else FakeTensor(ids, dtype=int)


class FakeResult:
    """Mimics one `ultralytics` Results object."""

    def __init__(self, detections):
        self.boxes = FakeBoxes(detections) if detections else None


class FakeYOLO:
    """
    Drop-in replacement for `ultralytics.YOLO`.

    Set `model.detections` to a list of
    `{"bbox": [x1, y1, x2, y2], "confidence": float, "track_id": int}`
    dicts; the next `track()` / `predict()` call returns them.
    """

    def __init__(self, model_path="fake.pt"):
        self.model_path = model_path
        self.detections: list[dict] = []
        self.calls: list[dict] = []

    def _run(self, frame, kwargs):
        self.calls.append(kwargs)
        return [FakeResult(self.detections)]

    def track(self, frame, **kwargs):
        return self._run(frame, kwargs)

    def predict(self, frame, **kwargs):
        return self._run(frame, kwargs)


@pytest.fixture()
def fake_yolo(monkeypatch):
    """Patch YOLO in the tracker and detector modules with FakeYOLO."""
    import pipeline.detector as detector_module
    import pipeline.tracker as tracker_module

    model = FakeYOLO()
    monkeypatch.setattr(tracker_module, "YOLO", lambda *a, **k: model)
    monkeypatch.setattr(detector_module, "YOLO", lambda *a, **k: model)
    return model


@pytest.fixture()
def layout_file(tmp_path):
    """
    Write a small store layout with three non-overlapping zones plus one
    zone overlapping `skincare`, and return its path.

        (0,0)                (100,0)         (200,0)
          ┌───────skincare──────┐──billing───┐
          │      entrance       │            │
          └─────────────────────┴────────────┘
        (0,100)              (100,100)     (200,100)
    """
    layout = {
        "store_id": "store_test",
        "frame_width": 200,
        "frame_height": 100,
        "zones": [
            {
                "zone_id": "entrance",
                "zone_type": "entrance",
                "polygon": [[0, 0], [50, 0], [50, 100], [0, 100]],
            },
            {
                "zone_id": "skincare",
                "zone_type": "product",
                "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]],
            },
            {
                "zone_id": "billing",
                "zone_type": "billing",
                "polygon": [[100, 0], [200, 0], [200, 100], [100, 100]],
            },
            {
                # No zone_type on purpose — exercises the "unknown" fallback
                "zone_id": "storeroom",
                "polygon": [[150, 0], [160, 0], [160, 10], [150, 10]],
            },
        ],
    }
    path = tmp_path / "store_layout.json"
    path.write_text(json.dumps(layout), encoding="utf-8")
    return str(path)


@pytest.fixture()
def zone_manager(layout_file):
    from pipeline.zone_logic import ZoneManager

    return ZoneManager(layout_file)
