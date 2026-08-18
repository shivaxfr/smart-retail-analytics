# tests/test_tracker.py
# ─────────────────────────────────────────────────────────────────
# Unit tests for pipeline/tracker.py — stable visitor identity on top
# of ByteTrack.
#
# YOLO is replaced by the FakeYOLO fixture, so these tests exercise the
# rule-based logic only: visitor id allocation, REENTRY matching (time +
# distance windows), staff detection rules, EXIT detection and memory
# cleanup.
# ─────────────────────────────────────────────────────────────────

import pytest

from pipeline.tracker import ExitedRecord, PersonTracker

FRAME = "frame-placeholder"   # the fake model never inspects the frame


def _detection(track_id, x1=0.0, y1=0.0, x2=100.0, y2=200.0, confidence=0.9):
    return {
        "bbox": [x1, y1, x2, y2],
        "confidence": confidence,
        "track_id": track_id,
    }


@pytest.fixture()
def tracker(fake_yolo):
    return PersonTracker(
        model_path="fake.pt",
        reentry_window_seconds=120.0,
        reentry_distance_px=200.0,
        max_lost_seconds=3.0,
        staff_duration_seconds=60.0,
        staff_visit_threshold=2,
    )


class TestNewVisitors:

    def test_first_detection_creates_visitor_and_new_id(self, tracker, fake_yolo):
        fake_yolo.detections = [_detection(7)]

        tracked, new_ids, lost_ids, reentry_ids = tracker.update(FRAME, 1000.0)

        assert new_ids == {7}
        assert lost_ids == set() and reentry_ids == set()
        assert len(tracked) == 1
        visitor = tracked[0]
        assert visitor.visitor_id == "visitor_0001"
        assert visitor.track_id == 7
        assert visitor.visit_count == 1
        assert visitor.appearance_count == 1
        assert visitor.last_bbox == [0.0, 0.0, 100.0, 200.0]
        # Center is the bottom-centre of the box (foot position)
        assert visitor.last_center == [50.0, 200.0]

    def test_visitor_ids_are_sequential_and_never_reused(self, tracker, fake_yolo):
        fake_yolo.detections = [_detection(1), _detection(2, x1=500, x2=600)]
        tracked, _, _, _ = tracker.update(FRAME, 1000.0)

        assert sorted(v.visitor_id for v in tracked) == [
            "visitor_0001",
            "visitor_0002",
        ]

    def test_tracking_uses_person_class_and_confidence(self, tracker, fake_yolo):
        fake_yolo.detections = [_detection(1)]
        tracker.update(FRAME, 1000.0)

        kwargs = fake_yolo.calls[-1]
        assert kwargs["classes"] == [PersonTracker.PERSON_CLASS]
        assert kwargs["conf"] == tracker.confidence
        assert kwargs["persist"] is True

    def test_frames_without_detections_are_ignored(self, tracker, fake_yolo):
        fake_yolo.detections = []
        tracked, new_ids, lost_ids, reentry_ids = tracker.update(FRAME, 1000.0)

        assert (tracked, new_ids, lost_ids, reentry_ids) == ([], set(), set(), set())
        assert tracker.visitors == {}

    def test_detections_without_track_ids_are_ignored(self, tracker, fake_yolo):
        # ByteTrack returns boxes without ids until a track is confirmed
        fake_yolo.detections = [_detection(None)]
        tracked, new_ids, _, _ = tracker.update(FRAME, 1000.0)

        assert tracked == [] and new_ids == set()


class TestKnownVisitorUpdates:

    def test_second_frame_updates_state_without_new_id(self, tracker, fake_yolo):
        fake_yolo.detections = [_detection(3)]
        tracker.update(FRAME, 1000.0)

        fake_yolo.detections = [_detection(3, x1=10, x2=110, confidence=0.5)]
        tracked, new_ids, _, _ = tracker.update(FRAME, 1002.5)

        assert new_ids == set()
        visitor = tracked[0]
        assert visitor.last_seen == 1002.5
        assert visitor.total_visible_seconds == pytest.approx(2.5)
        assert visitor.confidence == 0.5
        assert visitor.last_center == [60.0, 200.0]

    def test_backwards_timestamp_does_not_reduce_visible_time(self, tracker, fake_yolo):
        fake_yolo.detections = [_detection(3)]
        tracker.update(FRAME, 1000.0)
        tracker.update(FRAME, 1010.0)

        tracked, _, _, _ = tracker.update(FRAME, 1005.0)

        assert tracked[0].total_visible_seconds == pytest.approx(10.0)


class TestExitDetection:

    def test_visitor_is_lost_after_max_lost_seconds(self, tracker, fake_yolo):
        fake_yolo.detections = [_detection(4)]
        tracker.update(FRAME, 1000.0)

        fake_yolo.detections = []
        _, _, lost_ids, _ = tracker.update(FRAME, 1002.0)
        assert lost_ids == set(), "still inside the grace window"

        _, _, lost_ids, _ = tracker.update(FRAME, 1003.0)
        assert lost_ids == {4}
        assert tracker.visitors[4].is_active is False

    def test_lost_visitor_is_not_reported_twice(self, tracker, fake_yolo):
        fake_yolo.detections = [_detection(4)]
        tracker.update(FRAME, 1000.0)
        fake_yolo.detections = []
        tracker.update(FRAME, 1005.0)
        tracker.mark_exit_emitted(4)

        _, _, lost_ids, _ = tracker.update(FRAME, 1010.0)
        assert lost_ids == set()


class TestReentry:

    def test_same_track_id_returning_after_exit_is_reentry(self, tracker, fake_yolo):
        fake_yolo.detections = [_detection(5)]
        tracker.update(FRAME, 1000.0)
        tracker.mark_exit_emitted(5)

        tracked, new_ids, _, reentry_ids = tracker.update(FRAME, 1010.0)

        assert reentry_ids == {5} and new_ids == set()
        visitor = tracked[0]
        assert visitor.visitor_id == "visitor_0001"
        assert visitor.visit_count == 2
        assert visitor.exit_emitted is False

    def test_new_track_id_near_exit_position_reuses_visitor_id(self, tracker, fake_yolo):
        fake_yolo.detections = [_detection(5)]
        tracker.update(FRAME, 1000.0)
        tracker.mark_exit_emitted(5)

        # New ByteTrack id, same place, 10 s later → same person
        fake_yolo.detections = [_detection(9, x1=10, x2=110)]
        tracked, new_ids, _, reentry_ids = tracker.update(FRAME, 1010.0)

        assert reentry_ids == {9} and new_ids == set()
        visitor = tracked[0]
        assert visitor.visitor_id == "visitor_0001"
        assert visitor.visit_count == 2
        assert visitor.appearance_count == 2
        assert visitor.entry_emitted is True

    def test_reentry_outside_time_window_is_a_new_visitor(self, tracker, fake_yolo):
        fake_yolo.detections = [_detection(5)]
        tracker.update(FRAME, 1000.0)
        tracker.mark_exit_emitted(5)

        fake_yolo.detections = [_detection(9)]
        tracked, new_ids, _, reentry_ids = tracker.update(FRAME, 1000.0 + 121.0)

        assert new_ids == {9} and reentry_ids == set()
        assert tracker.visitors[9].visitor_id == "visitor_0002"

    def test_reentry_outside_distance_window_is_a_new_visitor(self, tracker, fake_yolo):
        fake_yolo.detections = [_detection(5)]
        tracker.update(FRAME, 1000.0)
        tracker.mark_exit_emitted(5)

        fake_yolo.detections = [_detection(9, x1=1000, x2=1100)]
        tracked, new_ids, _, reentry_ids = tracker.update(FRAME, 1010.0)

        assert new_ids == {9} and reentry_ids == set()

    def test_closest_exit_candidate_wins_and_is_consumed(self, tracker):
        tracker._exited = [
            ExitedRecord("visitor_far", 1000.0, [150.0, 200.0], 1, 5.0, 1),
            ExitedRecord("visitor_near", 1000.0, [60.0, 200.0], 3, 9.0, 2),
        ]

        match = tracker._match_reentry(50.0, 200.0, 1005.0)

        assert match is not None and match.visitor_id == "visitor_near"
        assert len(tracker._exited) == 1
        # A consumed candidate cannot match a second new track
        assert tracker._match_reentry(50.0, 200.0, 1005.0).visitor_id == "visitor_far"

    def test_no_candidates_returns_none(self, tracker):
        assert tracker._match_reentry(10.0, 10.0, 1000.0) is None


class TestStaffDetection:

    def test_duration_rule_flags_long_dwellers(self, tracker, fake_yolo):
        fake_yolo.detections = [_detection(6)]
        tracker.update(FRAME, 1000.0)
        assert tracker.visitors[6].is_staff is False

        # staff_duration_seconds is 60 s in the fixture
        tracked, _, _, _ = tracker.update(FRAME, 1061.0)
        assert tracked[0].is_staff is True

    def test_frequency_rule_flags_repeat_appearances(self, tracker, fake_yolo):
        fake_yolo.detections = [_detection(6)]
        tracker.update(FRAME, 1000.0)

        # staff_visit_threshold is 2 → the 3rd appearance flags staff
        for i, ts in enumerate((1001.0, 1002.0), start=1):
            tracker.mark_exit_emitted(6)
            tracked, _, _, _ = tracker.update(FRAME, ts)

        assert tracker.visitors[6].appearance_count == 3
        assert tracked[0].is_staff is True

    def test_normal_customer_is_not_staff(self, tracker, fake_yolo):
        fake_yolo.detections = [_detection(6)]
        tracker.update(FRAME, 1000.0)
        tracked, _, _, _ = tracker.update(FRAME, 1030.0)

        assert tracked[0].is_staff is False


class TestBookkeepingHelpers:

    def test_mark_entry_and_exit_emitted(self, tracker, fake_yolo):
        fake_yolo.detections = [_detection(8)]
        tracker.update(FRAME, 1000.0)

        tracker.mark_entry_emitted(8)
        assert tracker.visitors[8].entry_emitted is True

        tracker.mark_exit_emitted(8)
        assert tracker.visitors[8].exit_emitted is True
        assert [r.visitor_id for r in tracker._exited] == ["visitor_0001"]

    def test_mark_helpers_ignore_unknown_track_ids(self, tracker):
        tracker.mark_entry_emitted(999)
        tracker.mark_exit_emitted(999)
        assert tracker._exited == []

    def test_next_seq_increments_per_visitor(self, tracker, fake_yolo):
        fake_yolo.detections = [_detection(8)]
        tracker.update(FRAME, 1000.0)

        assert [tracker.next_seq(8) for _ in range(3)] == [1, 2, 3]
        assert tracker.next_seq(404) == 0, "unknown track ids return 0"

    def test_cleanup_old_prunes_stale_state(self, tracker, fake_yolo):
        fake_yolo.detections = [_detection(8)]
        tracker.update(FRAME, 1000.0)
        tracker.mark_exit_emitted(8)

        tracker.cleanup_old(now=1000.0 + 400.0, max_age=300.0)

        assert tracker.visitors == {}
        assert tracker._exited == [], "reentry candidate past its window"

    def test_cleanup_old_keeps_recent_state(self, tracker, fake_yolo):
        fake_yolo.detections = [_detection(8)]
        tracker.update(FRAME, 1000.0)
        tracker.mark_exit_emitted(8)

        tracker.cleanup_old(now=1010.0, max_age=300.0)

        assert 8 in tracker.visitors
        assert len(tracker._exited) == 1

    def test_cleanup_old_keeps_active_visitors(self, tracker, fake_yolo):
        fake_yolo.detections = [_detection(8)]
        tracker.update(FRAME, 1000.0)

        tracker.cleanup_old(now=1000.0 + 5000.0)

        assert 8 in tracker.visitors, "visitors without EXIT are never dropped"
