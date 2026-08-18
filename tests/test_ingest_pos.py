# tests/test_ingest_pos.py
# ─────────────────────────────────────────────────────────────────
# Unit tests for pipeline/ingest_pos.py — POS CSV → pos_transactions.
#
# The module reads from POS_DIR and writes through app.database.SessionLocal;
# both are redirected at module level so each test gets an isolated temp
# directory and the `client` fixture's throwaway SQLite database.
# ─────────────────────────────────────────────────────────────────

import csv
from datetime import timezone

import pytest
from sqlalchemy.orm import sessionmaker

from app.database import POSTransactionORM
from pipeline import ingest_pos

HEADER = [
    "order_id", "order_date", "order_time", "store_id", "customer_number",
    "product_name", "brand_name", "qty", "GMV", "NMV", "total_amount",
]

ROW = [
    "ORD-1", "2026-02-01", "10:30:00", "store_mumbai_01", "9876543210",
    "Face Wash", "Acme", "2", "500.0", "450.0", "499.5",
]


@pytest.fixture()
def pos_dir(tmp_path, monkeypatch, client):
    """Point the ingester at a temp POS directory and the test database."""
    directory = tmp_path / "pos"
    directory.mkdir()
    monkeypatch.setattr(ingest_pos, "POS_DIR", directory)
    monkeypatch.setattr(ingest_pos, "PROCESSED_DIR", directory / "processed")
    # ingest_pos imported SessionLocal by value, so bind a fresh factory to
    # the same engine the `client` fixture created.
    monkeypatch.setattr(
        ingest_pos, "SessionLocal", sessionmaker(bind=client.db_session.get_bind())
    )
    return directory


def _write_csv(directory, rows, name="pos.csv", header=HEADER):
    path = directory / name
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def _transactions(client):
    return client.db_session.query(POSTransactionORM).all()


class TestIngestPOSData:

    def test_missing_directory_is_a_no_op(self, pos_dir, monkeypatch, client):
        monkeypatch.setattr(ingest_pos, "POS_DIR", pos_dir / "absent")

        ingest_pos.ingest_pos_data()

        assert _transactions(client) == []

    def test_directory_without_csv_files_is_a_no_op(self, pos_dir, client):
        (pos_dir / "notes.txt").write_text("not a csv", encoding="utf-8")

        ingest_pos.ingest_pos_data()

        assert _transactions(client) == []

    def test_rows_are_inserted_and_typed(self, pos_dir, client):
        _write_csv(pos_dir, [ROW])

        ingest_pos.ingest_pos_data()

        txns = _transactions(client)
        assert len(txns) == 1
        txn = txns[0]
        assert txn.order_id == "ORD-1"
        assert txn.store_id == "store_mumbai_01"
        assert txn.customer_number == "9876543210"
        assert txn.product_name == "Face Wash"
        assert txn.brand_name == "Acme"
        assert txn.qty == 2
        assert txn.gmv == 500.0
        assert txn.nmv == 450.0
        assert txn.total_amount == 499.5
        assert txn.timestamp.replace(tzinfo=timezone.utc).isoformat() == (
            "2026-02-01T10:30:00+00:00"
        )

    def test_processed_file_is_moved_out_of_the_inbox(self, pos_dir, client):
        path = _write_csv(pos_dir, [ROW])

        ingest_pos.ingest_pos_data()

        assert not path.exists()
        assert (pos_dir / "processed" / "pos.csv").exists()

    def test_reingesting_the_same_filename_overwrites_the_processed_copy(
        self, pos_dir, client
    ):
        _write_csv(pos_dir, [ROW])
        ingest_pos.ingest_pos_data()
        _write_csv(pos_dir, [ROW])

        ingest_pos.ingest_pos_data()

        assert len(_transactions(client)) == 2
        assert (pos_dir / "processed" / "pos.csv").exists()

    def test_unparseable_timestamp_falls_back_to_now(self, pos_dir, client):
        bad_row = list(ROW)
        bad_row[1], bad_row[2] = "not-a-date", "not-a-time"
        _write_csv(pos_dir, [bad_row])

        ingest_pos.ingest_pos_data()

        assert _transactions(client)[0].timestamp is not None

    def test_non_numeric_and_blank_fields_use_defaults(self, pos_dir, client):
        row = ["ORD-2", "2026-02-01", "10:30:00", "store_x", "", "", "", "abc", "", "", ""]
        _write_csv(pos_dir, [row])

        ingest_pos.ingest_pos_data()

        txn = _transactions(client)[0]
        assert txn.qty == 1
        assert (txn.gmv, txn.nmv, txn.total_amount) == (0.0, 0.0, 0.0)
        assert txn.customer_number is None
        assert txn.product_name is None
        assert txn.brand_name is None

    def test_database_error_rolls_back_and_leaves_the_file_in_place(
        self, pos_dir, client, monkeypatch
    ):
        path = _write_csv(pos_dir, [ROW])
        session = sessionmaker(bind=client.db_session.get_bind())()
        rolled_back = []
        monkeypatch.setattr(
            session, "commit", lambda: (_ for _ in ()).throw(RuntimeError("disk full"))
        )
        monkeypatch.setattr(session, "rollback", lambda: rolled_back.append(True))
        monkeypatch.setattr(ingest_pos, "SessionLocal", lambda: session)

        ingest_pos.ingest_pos_data()

        assert rolled_back == [True]
        assert path.exists(), "an un-ingested file must stay in the inbox"
        assert _transactions(client) == []

    def test_missing_store_id_column_uses_default_store(self, pos_dir, client):
        header = [c for c in HEADER if c != "store_id"]
        row = [v for c, v in zip(HEADER, ROW) if c != "store_id"]
        _write_csv(pos_dir, [row], header=header)

        ingest_pos.ingest_pos_data()

        assert _transactions(client)[0].store_id == "store_mumbai_01"
