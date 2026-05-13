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


def _cache_asset_urls(release: dict[str, Any]) -> dict[str, str]:
    """Return ``{prefix: asset_api_url}`` for the feature-cache parquets
    we ship alongside the DB: ``hitter_features``, ``pitcher_features``.
    Names follow the ``{prefix}_latest.parquet`` convention used by
    snapshot_db.py. Releases predating the cache-bundling change have
    no such assets — return an empty dict.
    """
    out: dict[str, str] = {}
    for asset in release.get("assets", []):
        nm = asset["name"]
        if nm.endswith("_latest.parquet"):
            prefix = nm[: -len("_latest.parquet")]
            out[prefix] = asset["url"]
    return out


def _download_cache_parquets(
    cache_urls: dict[str, str], token: str, cache_dir: Path,
) -> None:
    """Pull each cache parquet into ``data/cache/{prefix}_latest.parquet``.
    The features module's ``_load_cache`` is content-hash-keyed, so it
    won't find these directly. ``app_data`` first calls
    ``_seed_cache_from_bootstrap`` which renames them to the expected
    versioned filename for the current cache_version. Best-effort: if
    download fails, the deployed app falls back to building features
    live (slow but correct).
    """
    if not cache_urls:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    headers = _gh_headers(token)
    headers["Accept"] = "application/octet-stream"
    with httpx.Client(timeout=120.0, headers=headers,
                      follow_redirects=True) as client:
        for prefix, url in cache_urls.items():
            dest = cache_dir / f"{prefix}_latest.parquet"
            try:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with open(dest, "wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                            f.write(chunk)
                logger.info("Downloaded cache parquet: %s", dest)
            except Exception as e:  # noqa: BLE001
                logger.warning("Failed to fetch %s_latest.parquet: %s",
                               prefix, e)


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
    """Validate the on-disk SQLite database.

    Runs ``PRAGMA integrity_check`` AND verifies the core tables are
    present. The table-presence check catches truncated downloads —
    gzip's streaming decompression silently writes a partial DB when
    the HTTP stream cuts off mid-transfer, integrity_check passes on
    a partial-but-valid SQLite file, and the deployed app crashes
    hours later at first query (audit fix 2026-05-13).
    """
    import sqlite3
    try:
        conn = sqlite3.connect(str(db_path))
        try:
            result = conn.execute("PRAGMA integrity_check").fetchone()
            present = {
                row[0] for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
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

    expected = {
        "players", "seasons", "batting_stats", "pitching_stats",
        "mlb_outcomes", "league_season_factors", "cached_prospects_table",
    }
    missing = expected - present
    if missing:
        db_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"DB integrity check passed but {len(missing)} core tables "
            f"are missing: {sorted(missing)}. Likely a truncated "
            f"snapshot download. Removed {db_path}; will re-download."
        )


def _on_disk_release_tag(stamp_file: Path) -> str | None:
    """Return the release tag the on-disk DB was bootstrapped from,
    or None if the stamp is missing / unparseable. The tag is parsed
    from the third whitespace-separated token in the stamp:
    ``YYYY-MM-DD  mode=bootstrap  release=db-YYYY-MM-DD``.
    """
    if not stamp_file.exists():
        return None
    try:
        line = stamp_file.read_text().splitlines()[0]
    except (OSError, IndexError):
        return None
    for tok in line.split():
        if tok.startswith("release="):
            return tok.split("=", 1)[1]
    return None


def ensure_db(db_path: Path | None = None) -> Path:
    """Make sure ``db_path`` (default: data/diamond.db) exists AND
    matches the latest published release.

    Local-dev fast path: a DB already on disk that wasn't bootstrapped
    from a release (no stamp written by ``ensure_db``) is treated as
    user-managed and left alone — that's the typical local-dev
    workflow. Cloud fast path: re-download only when the on-disk
    snapshot's tag is older than the latest release on GitHub. Streamlit
    Cloud's container disk persists between redeploys for the same app,
    so without this check a cloud worker keeps the first snapshot it
    ever pulled until the container is wiped.

    Returns the path to the DB. Raises ``RuntimeError`` if a download
    is needed but no token is configured.
    """
    db_path = db_path or _DEFAULT_DB_PATH
    # Stamp file sits next to the DB at ``data/refresh_stamp.txt`` —
    # ``refresh.sh`` writes it there. Previously this read
    # ``parent.parent`` which pointed at PROJECT_ROOT and never found
    # the stamp, masking on-disk-release-tag mismatches.
    stamp_file = db_path.parent / "refresh_stamp.txt"
    on_disk_tag = _on_disk_release_tag(stamp_file)

    print(
        f"[db_bootstrap] ensure_db: path={db_path} exists={db_path.exists()} "
        f"size={db_path.stat().st_size if db_path.exists() else 0} "
        f"stamp_tag={on_disk_tag}",
        flush=True,
    )

    # Fast path: DB present + no bootstrap stamp = local-dev DB the
    # user maintains via ``refresh.sh``. Validate it has the expected
    # tables before trusting it — a partial DB left over from a prior
    # truncated bootstrap should be discarded so the next call re-
    # downloads cleanly.
    if (db_path.exists() and db_path.stat().st_size > 0
            and on_disk_tag is None):
        try:
            _verify_db_integrity(db_path)
            print("[db_bootstrap] fast-path: on-disk DB verified, "
                  "no bootstrap needed", flush=True)
            return db_path
        except RuntimeError as e:
            print(f"[db_bootstrap] fast-path verify FAILED ({e}); "
                  f"falling through to bootstrap", flush=True)

    token = _read_token()
    print(f"[db_bootstrap] token resolved: {'YES' if token else 'NO'}",
          flush=True)
    if not token:
        # No-token fallback path. Verify what's on disk has the core
        # tables — if it does, serve it (CI / dev case). If it doesn't,
        # we have a partial DB and no way to re-download, so RAISE so
        # the deployed app shows a clear error rather than crashing
        # deep in the SQL layer.
        if db_path.exists() and db_path.stat().st_size > 0:
            try:
                _verify_db_integrity(db_path)
                return db_path
            except RuntimeError as e:
                raise RuntimeError(
                    f"On-disk DB is partial / corrupt and GITHUB_TOKEN "
                    f"is not set, so we can't re-download. "
                    f"({e}) Set GITHUB_TOKEN in your Streamlit Cloud "
                    f"app secrets (Settings → Secrets) to enable "
                    f"automatic bootstrap from "
                    f"github.com/{_REPO}/releases."
                ) from e
        raise RuntimeError(
            "data/diamond.db is missing and no GITHUB_TOKEN is set. "
            "Set GITHUB_TOKEN in env or .streamlit/secrets.toml so "
            "db_bootstrap can fetch the latest snapshot from "
            f"github.com/{_REPO}/releases."
        )

    release = _latest_db_release(token)
    asset_url = _gz_asset_url(release)
    tag = release["tag_name"]
    print(f"[db_bootstrap] latest release tag: {tag}", flush=True)
    if on_disk_tag == tag and db_path.exists() and db_path.stat().st_size > 0:
        # Already-at-latest fast path. Still verify the on-disk DB
        # has its core tables — a previous bootstrap that completed
        # under a truncated download would have written this same
        # stamp, and "skipping the download" would just re-serve
        # the bad DB indefinitely.
        try:
            _verify_db_integrity(db_path)
            print(f"[db_bootstrap] already at latest tag {tag}, verified",
                  flush=True)
            return db_path
        except RuntimeError as e:
            print(f"[db_bootstrap] on-disk DB matches tag {tag} but "
                  f"fails integrity ({e}); re-downloading", flush=True)

    print(f"[db_bootstrap] downloading {tag} from {asset_url}", flush=True)
    _download_and_decompress(asset_url, token, db_path)
    print(f"[db_bootstrap] download + verify OK for {tag}, "
          f"final size={db_path.stat().st_size}", flush=True)

    # Pull bundled feature parquets too (best-effort) so the deployed
    # app skips the slow live feature build on first card render.
    cache_dir = db_path.parent / "cache"
    _download_cache_parquets(_cache_asset_urls(release), token, cache_dir)

    # Write a freshness stamp the Streamlit app uses for the
    # "Data refresh hasn't run yet" sidebar warning. Local refreshes
    # write the same file via ``scripts/refresh.sh``; on the cloud
    # this is the only place it ever gets written, since the cloud
    # container ships without ``data/refresh_stamp.txt``. The leading
    # date is parsed from the release tag (e.g. ``db-2026-05-05``),
    # so the warning correctly reflects the SNAPSHOT's age — not the
    # bootstrap's wall-clock.
    snapshot_date = tag.removeprefix(_TAG_PREFIX)  # "2026-05-05"
    try:
        stamp_file.write_text(
            f"{snapshot_date}  mode=bootstrap  release={tag}\n"
        )
    except OSError as e:
        # Non-fatal — the app still works, the freshness warning will
        # just stay on. Worth surfacing in the log so a deploy that
        # can't write to its own working directory is visible.
        logger.warning("Could not write refresh stamp at %s: %s",
                       stamp_file, e)
    return db_path
