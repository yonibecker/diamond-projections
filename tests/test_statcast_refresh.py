"""_fetch_url_to_cache: cached files are reused unless refresh=True; a
failed refresh keeps the old file (the daily refresh used to freeze the
current season at its first fetch)."""

from __future__ import annotations

import httpx

from diamond_projections import statcast_loader as SL


class _Client:
    def __init__(self, resp):
        self.resp, self.calls = resp, 0

    def __call__(self, *a, **k):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get(self, url):
        self.calls += 1
        return self.resp


def _resp(body: bytes, status: int = 200):
    return httpx.Response(status, content=body)


def test_cached_file_reused_without_refresh(tmp_path, monkeypatch):
    p = tmp_path / "x.csv"
    p.write_bytes(b"old" * 300)
    c = _Client(_resp(b"new" * 300))
    monkeypatch.setattr(SL.httpx, "Client", c)
    assert SL._fetch_url_to_cache("u", p) is True
    assert c.calls == 0 and p.read_bytes().startswith(b"old")


def test_refresh_redownloads(tmp_path, monkeypatch):
    p = tmp_path / "x.csv"
    p.write_bytes(b"old" * 300)
    monkeypatch.setattr(SL.httpx, "Client", _Client(_resp(b"new" * 300)))
    assert SL._fetch_url_to_cache("u", p, refresh=True) is True
    assert p.read_bytes().startswith(b"new")


def test_failed_refresh_keeps_old_file(tmp_path, monkeypatch):
    p = tmp_path / "x.csv"
    p.write_bytes(b"old" * 300)
    monkeypatch.setattr(SL.httpx, "Client", _Client(_resp(b"err", 503)))
    assert SL._fetch_url_to_cache("u", p, refresh=True) is True
    assert p.read_bytes().startswith(b"old")


def test_failed_fetch_without_cache(tmp_path, monkeypatch):
    p = tmp_path / "x.csv"
    monkeypatch.setattr(SL.httpx, "Client", _Client(_resp(b"err", 503)))
    assert SL._fetch_url_to_cache("u", p) is False and not p.exists()
