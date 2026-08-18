# tests/test_ingest_events.py
# ─────────────────────────────────────────────────────────────────
# Unit tests for pipeline/ingest_events.py — the JSONL → API uploader.
#
# `urlopen` is patched, so no HTTP server is needed. Covers batching,
# malformed-line tolerance, missing files and both error branches.
# ─────────────────────────────────────────────────────────────────

import io
import json
from urllib.error import HTTPError, URLError

import pytest

from pipeline import ingest_events

URL = "http://testserver:8000/events/ingest"


class FakeResponse:
    """Context-manager response object like the one urlopen returns."""

    def __init__(self, payload):
        self._payload = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


@pytest.fixture()
def captured_posts(monkeypatch):
    """Patch urlopen and record every request it receives."""
    posts = []

    def fake_urlopen(request, timeout=None):
        posts.append({
            "url": request.full_url,
            "method": request.method,
            "headers": dict(request.headers),
            "body": json.loads(request.data.decode("utf-8")),
        })
        return FakeResponse({
            "status": "ok",
            "inserted_count": len(posts[-1]["body"]),
            "duplicate_count": 0,
            "invalid_count": 0,
        })

    monkeypatch.setattr(ingest_events, "urlopen", fake_urlopen)
    return posts


def _write_jsonl(tmp_path, events, extra_lines=()):
    path = tmp_path / "events.jsonl"
    lines = [json.dumps(e) for e in events]
    lines.extend(extra_lines)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class TestPostBatch:

    def test_successful_post_returns_parsed_body(self, captured_posts):
        result = ingest_events.post_batch([{"event_id": "e1"}], URL)

        assert result["inserted_count"] == 1
        assert captured_posts[0]["url"] == URL
        assert captured_posts[0]["method"] == "POST"
        assert captured_posts[0]["headers"]["Content-type"] == "application/json"
        assert captured_posts[0]["body"] == [{"event_id": "e1"}]

    def test_http_error_is_reported_without_raising(self, monkeypatch):
        def raise_http_error(request, timeout=None):
            raise HTTPError(
                URL, 422, "Unprocessable Entity", {},
                io.BytesIO(b"validation failed"),
            )

        monkeypatch.setattr(ingest_events, "urlopen", raise_http_error)

        result = ingest_events.post_batch([{"event_id": "e1"}], URL)

        assert result == {
            "error": "validation failed",
            "inserted_count": 0,
            "duplicate_count": 0,
        }

    def test_connection_error_is_reported_without_raising(self, monkeypatch):
        def raise_url_error(request, timeout=None):
            raise URLError("connection refused")

        monkeypatch.setattr(ingest_events, "urlopen", raise_url_error)

        result = ingest_events.post_batch([{"event_id": "e1"}], URL)

        assert result["inserted_count"] == 0
        assert "connection refused" in result["error"]


class TestIngest:

    def test_events_are_posted_in_batches(self, tmp_path, captured_posts):
        events = [{"event_id": f"e{i}"} for i in range(5)]
        path = _write_jsonl(tmp_path, events)

        ingest_events.ingest(
            jsonl_path=str(path), api_url="http://testserver:8000", batch_size=2
        )

        assert [len(p["body"]) for p in captured_posts] == [2, 2, 1]
        posted = [e for p in captured_posts for e in p["body"]]
        assert posted == events

    def test_trailing_slash_in_api_url_is_normalised(self, tmp_path, captured_posts):
        path = _write_jsonl(tmp_path, [{"event_id": "e1"}])

        ingest_events.ingest(
            jsonl_path=str(path), api_url="http://testserver:8000/"
        )

        assert captured_posts[0]["url"] == URL

    def test_blank_and_malformed_lines_are_skipped(self, tmp_path, captured_posts):
        path = _write_jsonl(
            tmp_path, [{"event_id": "e1"}], extra_lines=("", "   ", "{not json}")
        )

        ingest_events.ingest(jsonl_path=str(path), api_url="http://testserver:8000")

        assert captured_posts[0]["body"] == [{"event_id": "e1"}]

    def test_empty_file_posts_nothing(self, tmp_path, captured_posts):
        path = tmp_path / "events.jsonl"
        path.write_text("\n\n", encoding="utf-8")

        ingest_events.ingest(jsonl_path=str(path))

        assert captured_posts == []

    def test_missing_file_exits_with_error_code(self, tmp_path, captured_posts):
        with pytest.raises(SystemExit) as exc_info:
            ingest_events.ingest(jsonl_path=str(tmp_path / "missing.jsonl"))

        assert exc_info.value.code == 1
        assert captured_posts == []


class TestCli:

    def test_main_forwards_parsed_arguments(self, monkeypatch, tmp_path):
        recorded = {}
        monkeypatch.setattr(
            ingest_events, "ingest",
            lambda jsonl_path, api_url, batch_size: recorded.update(
                path=jsonl_path, url=api_url, size=batch_size
            ),
        )
        monkeypatch.setattr("sys.argv", [
            "ingest_events",
            "--file", str(tmp_path / "e.jsonl"),
            "--url", "http://testserver:9000",
            "--batch-size", "7",
        ])

        ingest_events.main()

        assert recorded == {
            "path": str(tmp_path / "e.jsonl"),
            "url": "http://testserver:9000",
            "size": 7,
        }

    def test_main_uses_defaults(self, monkeypatch):
        recorded = {}
        monkeypatch.setattr(
            ingest_events, "ingest",
            lambda jsonl_path, api_url, batch_size: recorded.update(
                path=jsonl_path, url=api_url, size=batch_size
            ),
        )
        monkeypatch.setattr("sys.argv", ["ingest_events"])

        ingest_events.main()

        assert recorded == {
            "path": "data/events.jsonl",
            "url": "http://localhost:8000",
            "size": 200,
        }
