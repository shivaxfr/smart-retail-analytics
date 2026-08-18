# tests/test_event_emitter.py
# ─────────────────────────────────────────────────────────────────
# Unit tests for pipeline/event_emitter.py — the billing-aware emitter.
#
# On top of the ENTRY/EXIT/ZONE_* machine it adds:
#   BILLING_QUEUE_JOIN     when a visitor enters the billing zone
#   BILLING_QUEUE_ABANDON  when they leave it without a nearby POS txn
# plus POS timestamp correlation and JSON POS loading.
# ─────────────────────────────────────────────────────────────────

import json
from datetime import datetime, timezone

import pytest

from pipeline.event_emitter import EventEmitter, load_pos_transactions
from pipeline.tracker import PersonTracker

FRAME = "frame-placeholder"

INSIDE_BILLING = {"x1": 130.0, "x2": 170.0}
INSIDE_PRODUCT = {"x1": 0.0, "x2": 50.0}
OUTSIDE_ZONES  = {"x1": 1000.0, "x2": 1100.0}

BILLING_EPOCH = 1700000000.0


def _detection(track_id, x1, x2, y2=50.0, confidence=0.9):
    return {
        "bbox": [x1, 0.0, x2, y2],
        "confidence": confidence,
        "track_id": track_id,
    }


def _types(events):
    return [e["event_type"] for e in events]


@pytest.fixture()
def tracker(fake_yolo):
    return PersonTracker(model_path="fake.pt", max_lost_seconds=3.0)


def _emitter(zone_manager, pos_transactions=None, window=30.0):
    return EventEmitter(
        zone_manager,
        store_id="store_test",
        camera_id="cam_09",
        pos_transactions=pos_transactions,
        pos_window_seconds=window,
    )


@pytest.fixture()
def emitter(zone_manager):
    return _emitter(zone_manager)


def _step(tracker, emitter, fake_yolo, detections, timestamp):
    fake_yolo.detections = detections
    tracked, new_ids, lost_ids, reentry_ids = tracker.update(FRAME, timestamp)
    return emitter.process_frame(
        tracker, tracked, new_ids, lost_ids, reentry_ids, timestamp
    )


class TestPOSParsing:

    def test_naive_pos_timestamps_are_treated_as_utc(self, zone_manager):
        naive = _emitter(zone_manager, [{"timestamp": "2023-11-14T22:13:20"}])
        aware = _emitter(zone_manager, [{"timestamp": "2023-11-14T22:13:20+00:00"}])

        assert naive._pos_epochs == aware._pos_epochs

    def test_pos_epochs_are_sorted(self, zone_manager):
        em = _emitter(zone_manager, [
            {"timestamp": "2023-11-14T22:13:20+00:00"},
            {"timestamp": "2023-11-14T20:00:00+00:00"},
        ])

        assert em._pos_epochs == sorted(em._pos_epochs)

    def test_no_pos_data_means_no_matches(self, emitter):
        assert emitter._pos_epochs == []
        assert emitter._has_pos_match(BILLING_EPOCH) is False

    def test_match_only_inside_the_window(self, zone_manager):
        iso = datetime.fromtimestamp(BILLING_EPOCH, tz=timezone.utc).isoformat()
        em = _emitter(zone_manager, [{"timestamp": iso}], window=30.0)

        assert em._has_pos_match(BILLING_EPOCH + 29.0) is True
        assert em._has_pos_match(BILLING_EPOCH - 30.0) is True
        assert em._has_pos_match(BILLING_EPOCH + 31.0) is False


class TestLoadPOSTransactions:

    def test_missing_file_returns_empty_list(self, tmp_path):
        assert load_pos_transactions(str(tmp_path / "nope.json")) == []

    def test_existing_file_is_parsed(self, tmp_path):
        path = tmp_path / "pos.json"
        payload = [{"timestamp": "2023-11-14T22:13:20+00:00", "amount": 499.0}]
        path.write_text(json.dumps(payload), encoding="utf-8")

        assert load_pos_transactions(str(path)) == payload


class TestBillingQueue:

    def test_entering_billing_zone_emits_queue_join(
        self, tracker, emitter, fake_yolo
    ):
        events = _step(
            tracker, emitter, fake_yolo, [_detection(1, **INSIDE_BILLING)], BILLING_EPOCH
        )

        assert _types(events) == ["ENTRY", "ZONE_ENTER", "BILLING_QUEUE_JOIN"]
        assert events[2]["zone_id"] == "billing"
        assert 1 in emitter._billing_joined

    def test_non_billing_zone_does_not_emit_queue_join(
        self, tracker, emitter, fake_yolo
    ):
        events = _step(
            tracker, emitter, fake_yolo, [_detection(1, **INSIDE_PRODUCT)], BILLING_EPOCH
        )

        assert "BILLING_QUEUE_JOIN" not in _types(events)

    def test_leaving_billing_without_pos_match_emits_abandon(
        self, tracker, emitter, fake_yolo
    ):
        _step(tracker, emitter, fake_yolo, [_detection(1, **INSIDE_BILLING)], BILLING_EPOCH)

        events = _step(
            tracker, emitter, fake_yolo,
            [_detection(1, **OUTSIDE_ZONES)], BILLING_EPOCH + 5.0,
        )

        assert _types(events) == ["ZONE_EXIT", "ZONE_DWELL", "BILLING_QUEUE_ABANDON"]
        assert 1 not in emitter._billing_joined

    def test_leaving_billing_with_pos_match_is_not_abandon(
        self, tracker, zone_manager, fake_yolo
    ):
        iso = datetime.fromtimestamp(BILLING_EPOCH + 5.0, tz=timezone.utc).isoformat()
        emitter = _emitter(zone_manager, [{"timestamp": iso}])

        _step(tracker, emitter, fake_yolo, [_detection(1, **INSIDE_BILLING)], BILLING_EPOCH)
        events = _step(
            tracker, emitter, fake_yolo,
            [_detection(1, **OUTSIDE_ZONES)], BILLING_EPOCH + 5.0,
        )

        assert "BILLING_QUEUE_ABANDON" not in _types(events)

    def test_queue_join_is_emitted_again_after_leaving_and_returning(
        self, tracker, emitter, fake_yolo
    ):
        _step(tracker, emitter, fake_yolo, [_detection(1, **INSIDE_BILLING)], BILLING_EPOCH)
        _step(
            tracker, emitter, fake_yolo,
            [_detection(1, **OUTSIDE_ZONES)], BILLING_EPOCH + 1.0,
        )

        events = _step(
            tracker, emitter, fake_yolo,
            [_detection(1, **INSIDE_BILLING)], BILLING_EPOCH + 2.0,
        )

        assert _types(events) == ["ZONE_ENTER", "BILLING_QUEUE_JOIN"]

    def test_visitor_lost_inside_billing_zone_flushes_abandon_then_exit(
        self, tracker, emitter, fake_yolo
    ):
        _step(tracker, emitter, fake_yolo, [_detection(1, **INSIDE_BILLING)], BILLING_EPOCH)
        _step(
            tracker, emitter, fake_yolo,
            [_detection(1, **INSIDE_BILLING)], BILLING_EPOCH + 2.0,
        )

        events = _step(tracker, emitter, fake_yolo, [], BILLING_EPOCH + 6.0)

        assert _types(events) == [
            "ZONE_EXIT", "ZONE_DWELL", "BILLING_QUEUE_ABANDON", "EXIT",
        ]
        assert events[1]["dwell_ms"] == 2000
        assert 1 not in emitter._billing_joined


class TestEntryExitAndReentry:

    def test_entry_then_exit(self, tracker, emitter, fake_yolo):
        assert _types(
            _step(tracker, emitter, fake_yolo, [_detection(1, **OUTSIDE_ZONES)], 1000.0)
        ) == ["ENTRY"]
        assert _types(_step(tracker, emitter, fake_yolo, [], 1004.0)) == ["EXIT"]

    def test_reentry_resets_billing_state(self, tracker, emitter, fake_yolo):
        _step(tracker, emitter, fake_yolo, [_detection(1, **INSIDE_BILLING)], BILLING_EPOCH)
        emitter._billing_joined.add(1)
        _step(tracker, emitter, fake_yolo, [], BILLING_EPOCH + 10.0)

        events = _step(
            tracker, emitter, fake_yolo,
            [_detection(1, **OUTSIDE_ZONES)], BILLING_EPOCH + 20.0,
        )

        assert _types(events) == ["REENTRY"]
        assert 1 not in emitter._billing_joined

    def test_unknown_lost_track_id_is_skipped(self, tracker, emitter):
        assert emitter.process_frame(tracker, [], set(), {77}, set(), 1000.0) == []


class TestEventSchema:

    def test_event_shape_and_rounding(self, tracker, emitter, fake_yolo):
        events = _step(
            tracker, emitter, fake_yolo,
            [_detection(1, confidence=0.87654, **OUTSIDE_ZONES)], BILLING_EPOCH,
        )
        event = events[0]

        assert set(event) == {
            "event_id", "store_id", "camera_id", "visitor_id", "event_type",
            "timestamp", "zone_id", "dwell_ms", "is_staff", "confidence",
            "metadata",
        }
        assert event["confidence"] == 0.877
        assert event["timestamp"] == datetime.fromtimestamp(
            BILLING_EPOCH, tz=timezone.utc
        ).isoformat()
        assert set(event["metadata"]) == {"session_seq", "visit_count", "bbox"}

    def test_session_seq_is_monotonic_per_visitor(self, tracker, emitter, fake_yolo):
        events = _step(
            tracker, emitter, fake_yolo, [_detection(1, **INSIDE_BILLING)], BILLING_EPOCH
        )

        assert [e["metadata"]["session_seq"] for e in events] == [1, 2, 3]
