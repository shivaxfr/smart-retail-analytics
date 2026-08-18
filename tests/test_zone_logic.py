# tests/test_zone_logic.py
# ─────────────────────────────────────────────────────────────────
# Unit tests for pipeline/zone_logic.py — polygon zone assignment.
#
# Covers:
#   - layout loading (including defaults for missing keys)
#   - point-in-polygon ray casting (inside, outside, overlapping, concave)
#   - zone_type lookups and the entrance/billing helpers
# ─────────────────────────────────────────────────────────────────

import json

from pipeline.zone_logic import ZoneManager


class TestLayoutLoading:

    def test_loads_metadata_from_layout(self, zone_manager):
        assert zone_manager.store_id == "store_test"
        assert zone_manager.frame_width == 200
        assert zone_manager.frame_height == 100
        assert len(zone_manager.zones) == 4

    def test_missing_keys_fall_back_to_defaults(self, tmp_path):
        path = tmp_path / "empty_layout.json"
        path.write_text(json.dumps({}), encoding="utf-8")

        zm = ZoneManager(str(path))

        assert zm.store_id == "unknown_store"
        assert zm.frame_width == 1920
        assert zm.frame_height == 1080
        assert zm.zones == []
        assert zm.get_zones_for_point(10, 10) == []


class TestGetZonesForPoint:

    def test_point_inside_single_zone(self, zone_manager):
        # x=120 is only inside the billing rectangle
        assert zone_manager.get_zones_for_point(120, 50) == ["billing"]

    def test_point_inside_overlapping_zones_returns_all(self, zone_manager):
        # entrance (0-50) is fully contained in skincare (0-100)
        assert sorted(zone_manager.get_zones_for_point(25, 50)) == [
            "entrance",
            "skincare",
        ]

    def test_point_outside_every_zone(self, zone_manager):
        assert zone_manager.get_zones_for_point(500, 500) == []

    def test_point_on_edge_is_not_double_counted(self, zone_manager):
        # The shared boundary x=100 must belong to at most one of the
        # adjacent rectangles, otherwise dwell time is counted twice.
        hits = zone_manager.get_zones_for_point(100, 50)
        assert "billing" not in hits or "skincare" not in hits

    def test_concave_polygon_excludes_notch(self, tmp_path):
        # An L-shape: the (75, 75) notch is outside, (25, 25) is inside.
        layout = {
            "zones": [{
                "zone_id": "l_shape",
                "zone_type": "product",
                "polygon": [
                    [0, 0], [100, 0], [100, 50],
                    [50, 50], [50, 100], [0, 100],
                ],
            }]
        }
        path = tmp_path / "concave.json"
        path.write_text(json.dumps(layout), encoding="utf-8")
        zm = ZoneManager(str(path))

        assert zm.get_zones_for_point(25, 25) == ["l_shape"]
        assert zm.get_zones_for_point(25, 75) == ["l_shape"]
        assert zm.get_zones_for_point(75, 75) == []


class TestZoneTypeHelpers:

    def test_get_zone_type(self, zone_manager):
        assert zone_manager.get_zone_type("entrance") == "entrance"
        assert zone_manager.get_zone_type("skincare") == "product"
        assert zone_manager.get_zone_type("billing") == "billing"

    def test_zone_without_type_is_unknown(self, zone_manager):
        assert zone_manager.get_zone_type("storeroom") == "unknown"

    def test_unknown_zone_id_is_unknown(self, zone_manager):
        assert zone_manager.get_zone_type("does_not_exist") == "unknown"

    def test_is_entrance_zone(self, zone_manager):
        assert zone_manager.is_entrance_zone("entrance") is True
        assert zone_manager.is_entrance_zone("billing") is False

    def test_is_billing_zone(self, zone_manager):
        assert zone_manager.is_billing_zone("billing") is True
        assert zone_manager.is_billing_zone("skincare") is False
