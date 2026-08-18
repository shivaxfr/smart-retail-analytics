# tests/test_conversion.py
# ─────────────────────────────────────────────────────────────────
# Unit tests for app/conversion.py — POS ↔ CCTV attribution.
#
# Covers the attribution engine (time window, closest match, one txn per
# visitor, malformed inputs), the conversion metrics builder in both its
# POS-attributed and camera-proxy modes, POS analytics aggregation, and
# the two HTTP endpoints.
# ─────────────────────────────────────────────────────────────────

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from app.conversion import (
    attribute_purchases,
    compute_conversion_metrics,
    compute_pos_analytics,
)
from app.database import EventORM, POSTransactionORM

STORE = "store_test"
BASE = datetime(2026, 2, 1, 10, 0, 0, tzinfo=timezone.utc)


def _seed_event(session, event_type, visitor_id, offset_s=0, zone_id=None,
                is_staff=False, store_id=STORE):
    session.add(EventORM(
        event_id=str(uuid.uuid4()),
        store_id=store_id,
        camera_id="cam_01",
        visitor_id=visitor_id,
        event_type=event_type,
        timestamp=(BASE + timedelta(seconds=offset_s)).replace(tzinfo=None),
        zone_id=zone_id,
        is_staff=is_staff,
        confidence=0.9,
    ))
    session.commit()


def _seed_txn(session, order_id, offset_s=0, amount=100.0, store_id=STORE,
              product=None, brand=None, qty=1, tz_aware=False):
    ts = BASE + timedelta(seconds=offset_s)
    session.add(POSTransactionORM(
        order_id=order_id,
        timestamp=ts if tz_aware else ts.replace(tzinfo=None),
        store_id=store_id,
        product_name=product,
        brand_name=brand,
        qty=qty,
        total_amount=amount,
    ))
    session.commit()


def _exit(visitor_id, offset_s=0, iso=None):
    return {
        "visitor_id": visitor_id,
        "store_id": STORE,
        "timestamp": iso if iso is not None
        else (BASE + timedelta(seconds=offset_s)).replace(tzinfo=None).isoformat(),
    }


@pytest.fixture()
def session(client):
    return client.db_session


class TestAttributePurchases:

    def test_no_billing_exits_returns_empty(self, session):
        _seed_txn(session, "ORD-1")

        assert attribute_purchases(session, STORE, []) == []

    def test_no_transactions_returns_empty(self, session):
        assert attribute_purchases(session, STORE, [_exit("visitor_1")]) == []

    def test_exit_inside_window_is_attributed(self, session):
        _seed_txn(session, "ORD-1", offset_s=10, amount=249.5)

        result = attribute_purchases(session, STORE, [_exit("visitor_1")])

        assert result == [{
            "visitor_id": "visitor_1",
            "transaction_id": "ORD-1",
            "amount": 249.5,
            "matched_at": (BASE + timedelta(seconds=10))
            .replace(tzinfo=None).isoformat(),
            "delta_seconds": 10.0,
        }]

    def test_transaction_outside_window_is_not_attributed(self, session):
        _seed_txn(session, "ORD-1", offset_s=61)

        assert attribute_purchases(
            session, STORE, [_exit("visitor_1")], window_seconds=60.0
        ) == []

    def test_closest_transaction_wins(self, session):
        _seed_txn(session, "ORD-FAR", offset_s=40)
        _seed_txn(session, "ORD-NEAR", offset_s=5)

        result = attribute_purchases(session, STORE, [_exit("visitor_1")])

        assert [r["transaction_id"] for r in result] == ["ORD-NEAR"]

    def test_each_transaction_is_used_at_most_once(self, session):
        _seed_txn(session, "ORD-1", offset_s=0)

        result = attribute_purchases(
            session, STORE, [_exit("visitor_1"), _exit("visitor_2", offset_s=1)]
        )

        assert len(result) == 1
        assert result[0]["visitor_id"] == "visitor_1"

    def test_transactions_from_other_stores_are_ignored(self, session):
        _seed_txn(session, "ORD-OTHER", store_id="store_other")

        assert attribute_purchases(session, STORE, [_exit("visitor_1")]) == []

    def test_timezone_aware_transaction_timestamps_are_comparable(self, session):
        _seed_txn(session, "ORD-1", offset_s=5, tz_aware=True)

        result = attribute_purchases(
            session, STORE, [_exit("visitor_1", iso=BASE.isoformat())]
        )

        assert [r["transaction_id"] for r in result] == ["ORD-1"]

    @pytest.mark.parametrize("bad_exit", [
        {"visitor_id": "visitor_1"},                       # no timestamp
        {"timestamp": BASE.isoformat()},                   # no visitor_id
        {"visitor_id": "visitor_1", "timestamp": ""},      # empty timestamp
        {"visitor_id": "visitor_1", "timestamp": "not-a-date"},
    ])
    def test_malformed_exits_are_skipped(self, session, bad_exit):
        _seed_txn(session, "ORD-1")

        assert attribute_purchases(session, STORE, [bad_exit]) == []


class TestComputeConversionMetrics:

    def test_empty_store_has_no_divide_by_zero(self, session):
        metrics = compute_conversion_metrics(STORE, session)

        assert metrics["unique_visitors"] == 0
        assert metrics["purchases"] == 0
        assert metrics["conversion_rate_pct"] == 0.0
        assert metrics["revenue_per_visitor"] == 0.0
        assert metrics["average_basket_value"] == 0.0
        assert metrics["attributions"] == []

    def test_pos_attributed_mode(self, session):
        _seed_event(session, "ENTRY", "visitor_1")
        _seed_event(session, "ENTRY", "visitor_2")
        _seed_event(session, "ZONE_EXIT", "visitor_1", offset_s=30, zone_id="billing")
        _seed_txn(session, "ORD-1", offset_s=35, amount=400.0)

        metrics = compute_conversion_metrics(STORE, session)

        assert metrics["data_source"] == "pos_attributed"
        assert metrics["unique_visitors"] == 2
        assert metrics["purchases"] == 1
        assert metrics["unique_purchasing_visitors"] == 1
        assert metrics["conversion_rate_pct"] == 50.0
        assert metrics["total_revenue"] == 400.0
        assert metrics["average_basket_value"] == 400.0
        assert metrics["revenue_per_visitor"] == 200.0

    def test_staff_events_are_excluded(self, session):
        _seed_event(session, "ENTRY", "visitor_1")
        _seed_event(session, "ENTRY", "staff_1", is_staff=True)
        _seed_event(session, "ZONE_EXIT", "staff_1", offset_s=5,
                    zone_id="billing", is_staff=True)
        _seed_txn(session, "ORD-1", offset_s=5)

        metrics = compute_conversion_metrics(STORE, session)

        assert metrics["unique_visitors"] == 1
        assert metrics["purchases"] == 0

    def test_repeat_entries_count_one_visitor(self, session):
        _seed_event(session, "ENTRY", "visitor_1")
        _seed_event(session, "ENTRY", "visitor_1", offset_s=600)

        assert compute_conversion_metrics(STORE, session)["unique_visitors"] == 1

    def test_camera_proxy_mode_when_no_pos_data(self, session):
        _seed_event(session, "ENTRY", "visitor_1")
        _seed_event(session, "ENTRY", "visitor_2")
        _seed_event(session, "ENTRY", "visitor_3")
        _seed_event(session, "ENTRY", "visitor_4")
        for visitor in ("visitor_1", "visitor_2", "visitor_3"):
            _seed_event(session, "BILLING_QUEUE_JOIN", visitor, offset_s=20)
        _seed_event(session, "BILLING_QUEUE_ABANDON", "visitor_3", offset_s=25)

        metrics = compute_conversion_metrics(STORE, session)

        assert metrics["data_source"] == "camera_events_proxy"
        assert metrics["purchases"] == 2
        assert metrics["conversion_rate_pct"] == 50.0
        assert metrics["total_revenue"] == 0.0
        assert metrics["average_basket_value"] == 0.0

    def test_camera_proxy_never_reports_negative_purchases(self, session):
        _seed_event(session, "ENTRY", "visitor_1")
        _seed_event(session, "BILLING_QUEUE_ABANDON", "visitor_1", offset_s=10)

        assert compute_conversion_metrics(STORE, session)["purchases"] == 0

    def test_window_argument_is_reported_and_applied(self, session):
        _seed_event(session, "ENTRY", "visitor_1")
        _seed_event(session, "ZONE_EXIT", "visitor_1", offset_s=0, zone_id="billing")
        _seed_txn(session, "ORD-1", offset_s=45)

        wide = compute_conversion_metrics(STORE, session, window_seconds=60.0)
        narrow = compute_conversion_metrics(STORE, session, window_seconds=10.0)

        assert wide["purchases"] == 1
        assert wide["attribution_window_s"] == 60.0
        assert narrow["purchases"] == 0

    def test_non_billing_zone_exits_are_ignored(self, session):
        _seed_event(session, "ENTRY", "visitor_1")
        _seed_event(session, "ZONE_EXIT", "visitor_1", offset_s=5, zone_id="skincare")
        _seed_txn(session, "ORD-1", offset_s=5)

        assert compute_conversion_metrics(STORE, session)["purchases"] == 0


class TestComputePOSAnalytics:

    def test_empty_store_returns_zeros(self, session):
        assert compute_pos_analytics(STORE, session) == {
            "total_transactions": 0,
            "total_revenue": 0.0,
            "top_brands": [],
            "top_products": [],
        }

    def test_totals_count_distinct_orders(self, session):
        _seed_txn(session, "ORD-1", amount=100.0, product="Serum", brand="Acme")
        _seed_txn(session, "ORD-1", amount=50.0, product="Toner", brand="Acme")
        _seed_txn(session, "ORD-2", amount=25.0, product="Serum", brand="Globex")

        analytics = compute_pos_analytics(STORE, session)

        assert analytics["total_transactions"] == 2
        assert analytics["total_revenue"] == 175.0

    def test_top_brands_and_products_are_ranked_by_quantity(self, session):
        _seed_txn(session, "ORD-1", product="Serum", brand="Acme", qty=5)
        _seed_txn(session, "ORD-2", product="Toner", brand="Globex", qty=2)
        _seed_txn(session, "ORD-3", product="Serum", brand="Acme", qty=1)

        analytics = compute_pos_analytics(STORE, session)

        assert analytics["top_brands"] == [
            {"brand": "Acme", "qty": 6},
            {"brand": "Globex", "qty": 2},
        ]
        assert analytics["top_products"] == [
            {"product": "Serum", "qty": 6},
            {"product": "Toner", "qty": 2},
        ]

    def test_rows_without_brand_or_product_are_excluded(self, session):
        _seed_txn(session, "ORD-1", product=None, brand=None, qty=3)

        analytics = compute_pos_analytics(STORE, session)

        assert analytics["top_brands"] == []
        assert analytics["top_products"] == []
        assert analytics["total_transactions"] == 1

    def test_other_stores_are_excluded(self, session):
        _seed_txn(session, "ORD-1", store_id="store_other", amount=99.0)

        assert compute_pos_analytics(STORE, session)["total_transactions"] == 0


class TestConversionEndpoints:

    def test_conversion_endpoint_returns_metrics(self, client):
        _seed_event(client.db_session, "ENTRY", "visitor_1")
        _seed_event(client.db_session, "ZONE_EXIT", "visitor_1",
                    offset_s=10, zone_id="billing")
        _seed_txn(client.db_session, "ORD-1", offset_s=12, amount=300.0)

        resp = client.get(f"/stores/{STORE}/conversion")

        assert resp.status_code == 200
        body = resp.json()
        assert body["store_id"] == STORE
        assert body["purchases"] == 1
        assert body["total_revenue"] == 300.0
        assert body["attribution_window_s"] == 60.0

    def test_conversion_endpoint_accepts_window_query_param(self, client):
        _seed_event(client.db_session, "ENTRY", "visitor_1")
        _seed_event(client.db_session, "ZONE_EXIT", "visitor_1",
                    offset_s=0, zone_id="billing")
        _seed_txn(client.db_session, "ORD-1", offset_s=45)

        body = client.get(f"/stores/{STORE}/conversion?window=10").json()

        assert body["attribution_window_s"] == 10.0
        assert body["purchases"] == 0

    def test_pos_endpoint_returns_analytics(self, client):
        _seed_txn(client.db_session, "ORD-1", amount=120.0,
                  product="Serum", brand="Acme", qty=2)

        resp = client.get(f"/stores/{STORE}/pos")

        assert resp.status_code == 200
        assert resp.json() == {
            "store_id": STORE,
            "total_transactions": 1,
            "total_revenue": 120.0,
            "top_brands": [{"brand": "Acme", "qty": 2}],
            "top_products": [{"product": "Serum", "qty": 2}],
        }

    def test_unknown_store_returns_empty_metrics(self, client):
        body = client.get("/stores/store_unknown/conversion").json()

        assert body["unique_visitors"] == 0
        assert body["attributions"] == []
