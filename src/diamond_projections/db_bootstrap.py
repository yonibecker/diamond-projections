"""Download ``data/diamond.db`` from a GitHub release at app startup.

Why: the deployed Streamlit Cloud app sees the repo without
``data/diamond.db`` (the file is gitignored — too big and changes too
often to commit). This module pulls the most recent release asset
matching the ``db-*`` tag pattern and decompresses it locally on
startup so the app has a working DB.

Local-dev fast path: if ``data/diamond.db`` already exists, nothing
happens. Only first-run / Streamlit-Cloud / fresh-clone scenarios pay
the download cost.

Auth: needs a GitHub token because the repo is private. Token sources
checked in order:
  1. ``GITHUB_TOKEN`` environment variable (preferred — works in CI,
     local dev, and if Streamlit Cloud is configured to inject env
     vars from secrets).
  2. ``st.secrets["GITHUB_TOKEN"]`` (Streamlit Cloud secrets).

If neither is available, raises a clear error rather than failing
silently downstream when the app tries to query an empty DB.
"""

from __future__ import annotations

import gzip
import logging
import os
import shutil
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# Repo coordinates (hard-coded; if the repo ever moves, change here).
_REPO = "yonibecker/diamond-projections"
_TAG_PREFIX = "db-"

# Where the bootstrap writes the DB. Mirrors the path the rest of the
# code expects (see ``config.DATA_DIR``).
_DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "diamond.db"


def _read_token() -> str | None:
    """Resolve a GitHub token from env var or Streamlit secrets.

    Streamlit's ``st.secrets`` raises if the secrets file isn't
    present (e.g., local dev without one). Catch that and fall back
    to env-only.
    """
    tok = os.environ.get("GITHUB_TOKEN")
    if tok:
        return tok
    try:
        import streamlit as st
        if "GITHUB_TOKEN" in st.secrets:
            return st.secrets["GITHUB_TOKEN"]
    except (ImportError, FileNotFoundError):
        # streamlit isn't installed (CLI-only env) or secrets.toml
        # is missing (local dev) — both expected, fall through.
        pass
    except Exception as e:  # noqa: BLE001
        # Malformed secrets.toml etc. Log so the misleading downstream
        # "no token set" error has a breadcrumb. Audit fix 2026-05-03.
        logger.warning("st.secrets resolution failed (%s); env-only", e)
    return None


def _gh_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "diamond-projections/db-bootstrap",
    }


def _latest_db_release(token: str) -> dict[str, Any]:
    """Return the most recent release whose tag starts with ``db-``.

    Uses the list-releases endpoint and filters client-side so a
    non-DB release (e.g. a code-only tag) doesn't shadow the DB
    snapshot.
    """
    with httpx.Client(timeout=30.0, headers=_gh_headers(token)) as client:
        resp = client.get(
            f"https://api.github.com/repos/{_REPO}/releases",
            params={"per_page": 30},
        )
        resp.raise_for_status()
        releases = resp.json()
    db_releases = [r for r in releases if r["tag_name"].startswith(_TAG_PREFIX)]
    if not db_releases:
        raise RuntimeError(
            f"No release with tag prefix '{_TAG_PREFIX}' found on {_REPO}. "
            f"Run `python scripts/snapshot_db.py` to publish one."
        )
    # GitHub returns releases in descending publish-date order, so the
    # first match is the most recent.
    return db_releases[0]


def _gz_asset_url(release: dict[str, Any]) -> str:
    for asset in release.get("assets", []):
        if asset["name"].endswith(".gz"):
            return asset["url"]
    raise RuntimeError(
        f"Release {release['tag_name']} has no .gz asset. "
        "Re-run snapshot_db.py to attach one."
    )


def _download_and_decompress(asset_api_url: str, token: str,
                             db_path: Path) -> None:
    """Download a release asset (private repo: must be by API URL +
    Accept: application/octet-stream) and decompress to ``db_path``."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    gz_path = db_path.with_suffix(db_path.suffix + ".gz")

    headers = _gh_headers(token)
    headers["Accept"] = "application/octet-stream"

    logger.info("Downloading DB snapshot from %s", asset_api_url)
    with httpx.Client(timeout=120.0, headers=headers,
                      follow_redirects=True) as client:
        with client.stream("GET", asset_api_url) as resp:
            resp.raise_for_status()
            with open(gz_path, "wb") as f:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    f.write(chunk)

    logger.info("Decompressing %s → %s", gz_path, db_path)
    with gzip.open(gz_path, "rb") as f_in, open(db_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    gz_path.unlink()

    # Validate the DB before declaring success — a truncated download
    # decompresses fine partway and leaves a corrupt SQLite file that
    # the app would silently trust on next launch. PRAGMA integrity_check
    # is fast (sub-second) and surfaces incomplete pages / bad b-tree
    # links. Audit fix 2026-05-03.
    _verify_db_integrity(db_path)


def _verify_db_integrity(db_path: Path) -> None:
    """Run ``PRAGMA integrity_check`` against the SQLite DB. Raises
    ``RuntimeError`` if the file isn't a valid SQLite DB or if the
    integrity check fails."""
    import sqlite3
    try:
        conn = sqlite3.connect(str(db_path))
        try:
            result = conn.execute("PRAGMA integrity_check").fetchone()
        finally:
            conn.close()
    except sqlite3.DatabaseError as e:
        # Truncated download / non-SQLite content / corrupt header —
        # SQLite raises DatabaseError before integrity_check returns.
        db_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"DB integrity check failed: not a valid SQLite database "
            f"({e}). Removed {db_path}; will re-download on next call."
        ) from e

    if not result or result[0] != "ok":
        # Delete the bad file so the next attempt re-downloads instead
        # of trusting it.
        db_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"DB integrity check failed: {result!r}. "
            f"Removed {db_path}; will re-download on next call."
        )


def ensure_db(db_path: Path | None = None) -> Path:
    """Make sure ``db_path`` (default: data/diamond.db) exists.

    If the file is already on disk, returns immediately — the local-
    dev fast path. If it's missing, fetches the most recent
    GitHub-release DB snapshot and decompresses it.

    Returns the path to the DB. Raises ``RuntimeError`` if no token
    is configured (so the app fails loudly instead of running with
    an empty DB).
    """
    db_path = db_path or _DEFAULT_DB_PATH
    if db_path.exists() and db_path.stat().st_size > 0:
        return db_path

    token = _read_token()
    if not token:
        raise RuntimeError(
            "data/diamond.db is missing and no GITHUB_TOKEN is set. "
            "Set GITHUB_TOKEN in env or .streamlit/secrets.toml so "
            "db_bootstrap can fetch the latest snapshot from "
            f"github.com/{_REPO}/releases."
        )

    release = _latest_db_release(token)
    asset_url = _gz_asset_url(release)
    logger.info("Bootstrapping DB from release %s", release["tag_name"])
    _download_and_decompress(asset_url, token, db_path)
    return db_path
