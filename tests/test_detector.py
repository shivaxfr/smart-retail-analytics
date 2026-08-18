# tests/test_detector.py
# ─────────────────────────────────────────────────────────────────
# Unit tests for pipeline/detector.py — the stateless YOLO wrapper.
# ─────────────────────────────────────────────────────────────────

from pipeline.detector import PersonDetector


class TestPersonDetector:

    def test_detect_maps_boxes_to_dicts(self, fake_yolo):
        fake_yolo.detections = [
            {"bbox": [10.0, 20.0, 30.0, 60.0], "confidence": 0.91},
            {"bbox": [0.0, 0.0, 100.0, 200.0], "confidence": 0.42},
        ]
        detector = PersonDetector()

        detections = detector.detect("frame")

        assert detections == [
            {
                "bbox": [10.0, 20.0, 30.0, 60.0],
                "center": [20.0, 40.0],
                "confidence": 0.91,
            },
            {
                "bbox": [0.0, 0.0, 100.0, 200.0],
                "center": [50.0, 100.0],
                "confidence": 0.42,
            },
        ]

    def test_detect_filters_for_the_person_class(self, fake_yolo):
        fake_yolo.detections = [{"bbox": [0.0, 0.0, 1.0, 1.0], "confidence": 0.8}]
        detector = PersonDetector(confidence=0.55)

        detector.detect("frame")

        kwargs = fake_yolo.calls[-1]
        assert kwargs["classes"] == [PersonDetector.PERSON_CLASS]
        assert kwargs["conf"] == 0.55
        assert kwargs["verbose"] is False

    def test_frame_without_boxes_yields_no_detections(self, fake_yolo):
        fake_yolo.detections = []

        assert PersonDetector().detect("frame") == []
