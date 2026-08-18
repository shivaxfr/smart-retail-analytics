# tests/test_emit.py
# ─────────────────────────────────────────────────────────────────
# Unit tests for pipeline/emit.py — the state machine that turns
# tracker output into schema-compliant event dicts.
#
# Covers ENTRY / REENTRY / EXIT, zone transitions with dwell timing,
# the zone flush that happens when a visitor is lost inside a zone,
# and the required event payload fields.
# ─────────────────────────────────────────────────────────────────

from datetime import datetime, timezone

import pytest

from pipeline.emit import EventEmitter, _iso
from pipeline.tracker import PersonTracker

FRAME = "frame-placeholder"

# Zone geometry comes from the `layout_file` fixture: a box whose foot
# point lands at x=25 is inside entrance+skincare, x=150 inside billing.
INSIDE_SKINCARE = {"x1": 0.0, "x2": 50.0}
INSIDE_BILLING  = {"x1": 130.0, "x2": 170.0}
OUTSIDE_ZONES   = {"x1": 1000.0, "x2": 1100.0}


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


@pytest.fixture()
def emitter(zone_manager):
    return EventEmitter(zone_manager, store_id="store_test", camera_id="cam_09")


def _step(tracker, emitter, fake_yolo, detections, timestamp):
    """Run one frame end to end and return the emitted events."""
    fake_yolo.detections = detections
    tracked, new_ids, lost_ids, reentry_ids = tracker.update(FRAME, timestamp)
    return emitter.process_frame(
        tracker, tracked, new_ids, lost_ids, reentry_ids, timestamp
    )


class TestIsoHelper:

    def test_epoch_is_rendered_as_utc_iso8601(self):
        rendered = _iso(1700000000.0)
        assert rendered == datetime.fromtimestamp(
            1700000000.0, tz=timezone.utc
        ).isoformat()
        assert rendered.endswith("+00:00")


class TestEntryAndExit:

    def test_first_frame_emits_entry(self, tracker, emitter, fake_yolo):
        events = _step(
            tracker, emitter, fake_yolo, [_detection(1, **OUTSIDE_ZONES)], 1000.0
        )

        assert _types(events) == ["ENTRY"]
        assert tracker.visitors[1].entry_emitted is True

    def test_entry_is_emitted_only_once(self, tracker, emitter, fake_yolo):
        _step(tracker, emitter, fake_yolo, [_detection(1, **OUTSIDE_ZONES)], 1000.0)
        events = _step(
            tracker, emitter, fake_yolo, [_detection(1, **OUTSIDE_ZONES)], 1001.0
        )

        assert events == []

    def test_lost_visitor_emits_exit_stamped_at_last_seen(
        self, tracker, emitter, fake_yolo
    ):
        _step(tracker, emitter, fake_yolo, [_detection(1, **OUTSIDE_ZONES)], 1000.0)

        events = _step(tracker, emitter, fake_yolo, [], 1004.0)

        assert _types(events) == ["EXIT"]
        assert events[0]["timestamp"] == _iso(1000.0)
        assert tracker.visitors[1].exit_emitted is True

    def test_returning_visitor_emits_reentry_not_entry(
        self, tracker, emitter, fake_yolo
    ):
        _step(tracker, emitter, fake_yolo, [_detection(1, **OUTSIDE_ZONES)], 1000.0)
        _step(tracker, emitter, fake_yolo, [], 1004.0)

        events = _step(
            tracker, emitter, fake_yolo, [_detection(1, **OUTSIDE_ZONES)], 1010.0
        )

        assert _types(events) == ["REENTRY"]
        assert events[0]["visitor_id"] == "visitor_0001"
        assert events[0]["metadata"]["visit_count"] == 2


class TestZoneTransitions:

    def test_entering_a_zone_emits_zone_enter(self, tracker, emitter, fake_yolo):
        events = _step(
            tracker, emitter, fake_yolo, [_detection(1, **INSIDE_BILLING)], 1000.0
        )

        assert _types(events) == ["ENTRY", "ZONE_ENTER"]
        assert events[1]["zone_id"] == "billing"
        assert tracker.visitors[1].current_zones == {"billing"}
        assert tracker.visitors[1].zone_enter_ts["billing"] == 1000.0

    def test_overlapping_zones_each_emit_their_own_event(
        self, tracker, emitter, fake_yolo
    ):
        events = _step(
            tracker, emitter, fake_yolo, [_detection(1, **INSIDE_SKINCARE)], 1000.0
        )

        zones = sorted(e["zone_id"] for e in events if e["event_type"] == "ZONE_ENTER")
        assert zones == ["entrance", "skincare"]

    def test_leaving_a_zone_emits_exit_and_dwell(self, tracker, emitter, fake_yolo):
        _step(tracker, emitter, fake_yolo, [_detection(1, **INSIDE_BILLING)], 1000.0)

        events = _step(
            tracker, emitter, fake_yolo, [_detection(1, **OUTSIDE_ZONES)], 1004.5
        )

        assert _types(events) == ["ZONE_EXIT", "ZONE_DWELL"]
        assert events[1]["dwell_ms"] == 4500
        assert events[1]["zone_id"] == "billing"
        assert tracker.visitors[1].current_zones == set()

    def test_zero_length_dwell_is_not_emitted(self, tracker, emitter, fake_yolo):
        _step(tracker, emitter, fake_yolo, [_detection(1, **INSIDE_BILLING)], 1000.0)

        events = _step(
            tracker, emitter, fake_yolo, [_detection(1, **OUTSIDE_ZONES)], 1000.0
        )

        assert _types(events) == ["ZONE_EXIT"]

    def test_staying_in_a_zone_emits_nothing(self, tracker, emitter, fake_yolo):
        _step(tracker, emitter, fake_yolo, [_detection(1, **INSIDE_BILLING)], 1000.0)

        events = _step(
            tracker, emitter, fake_yolo, [_detection(1, **INSIDE_BILLING)], 1001.0
        )

        assert events == []

    def test_lost_visitor_inside_zone_flushes_zone_events_before_exit(
        self, tracker, emitter, fake_yolo
    ):
        _step(tracker, emitter, fake_yolo, [_detection(1, **INSIDE_BILLING)], 1000.0)
        _step(tracker, emitter, fake_yolo, [_detection(1, **INSIDE_BILLING)], 1002.0)

        events = _step(tracker, emitter, fake_yolo, [], 1006.0)

        assert _types(events) == ["ZONE_EXIT", "ZONE_DWELL", "EXIT"]
        # Dwell is measured up to last_seen (1002.0), not the current frame
        assert events[1]["dwell_ms"] == 2000
        assert events[2]["timestamp"] == _iso(1002.0)
        assert tracker.visitors[1].current_zones == set()

    def test_unknown_lost_track_id_is_skipped(self, tracker, emitter):
        events = emitter.process_frame(
            tracker, [], set(), {123}, set(), 1000.0
        )

        assert events == []


class TestEventSchema:

    def test_event_contains_every_required_field(self, tracker, emitter, fake_yolo):
        events = _step(
            tracker, emitter, fake_yolo,
            [_detection(1, confidence=0.87654, **OUTSIDE_ZONES)], 1000.0,
        )
        event = events[0]

        assert set(event) == {
            "event_id", "store_id", "camera_id", "visitor_id", "event_type",
            "timestamp", "zone_id", "dwell_ms", "is_staff", "confidence",
            "metadata",
        }
        assert event["store_id"] == "store_test"
        assert event["camera_id"] == "cam_09"
        assert event["zone_id"] is None
        assert event["dwell_ms"] is None
        assert event["is_staff"] is False
        assert event["confidence"] == 0.877
        assert set(event["metadata"]) == {
            "session_seq", "visit_count", "bbox", "on_screen_s",
        }
        assert event["metadata"]["bbox"] == [1000.0, 0.0, 1100.0, 50.0]

    def test_event_ids_are_unique(self, tracker, emitter, fake_yolo):
        events = _step(
            tracker, emitter, fake_yolo, [_detection(1, **INSIDE_SKINCARE)], 1000.0
        )

        assert len({e["event_id"] for e in events}) == len(events) == 3

    def test_session_seq_increases_per_visitor(self, tracker, emitter, fake_yolo):
        events = _step(
            tracker, emitter, fake_yolo, [_detection(1, **INSIDE_SKINCARE)], 1000.0
        )

        assert [e["metadata"]["session_seq"] for e in events] == [1, 2, 3]

    def test_iso_timestamps_are_passed_through_unchanged(self, tracker, emitter):
        tracker.visitors[1] = _visitor_state(1)

        events = emitter.process_frame(
            tracker, [tracker.visitors[1]], {1}, set(), set(), "2026-01-01T10:00:00+00:00"
        )

        assert events[0]["timestamp"] == "2026-01-01T10:00:00+00:00"

    def test_staff_flag_is_propagated(self, tracker, emitter):
        visitor = _visitor_state(1, is_staff=True)
        tracker.visitors[1] = visitor

        events = emitter.process_frame(
            tracker, [visitor], {1}, set(), set(), 1000.0
        )

        assert events[0]["is_staff"] is True


def _visitor_state(track_id, **overrides):
    from pipeline.tracker import VisitorState

    defaults = dict(
        visitor_id=f"visitor_{track_id:04d}",
        track_id=track_id,
        first_seen=1000.0,
        last_seen=1000.0,
        last_bbox=[1000.0, 0.0, 1100.0, 50.0],
        last_center=[1050.0, 50.0],
        confidence=0.9,
        visit_count=1,
    )
    defaults.update(overrides)
    return VisitorState(**defaults)
