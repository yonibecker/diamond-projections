"""Snapshot ``data/diamond.db`` to a GitHub release asset.

Why this exists: ``data/diamond.db`` is gitignored (60MB, churns on every
refresh), so the Streamlit-Cloud-deployed app can't see it via the repo
checkout. Instead, we publish the DB as a release asset on each
``--offseason`` refresh; the deployed app downloads the latest snapshot
at startup via ``db_bootstrap.ensure_db()``.

WARNING: the repo is public and the full DB holds FanGraphs data. Use
``scripts/backup_db.py`` for backups instead.

Usage (local, after a refresh):

    gh auth login              # one-time setup
    python scripts/snapshot_db.py

The script:
  1. ``gzip``-compresses ``data/diamond.db`` to ``data/diamond.db.gz``
     (typically 60MB → 15-25MB).
  2. Creates a GitHub release tagged ``db-YYYY-MM-DD`` with a short
     summary derived from the current refresh stamp.
  3. Uploads the ``.gz`` as a release asset.

Idempotent on a same-day re-run: if the tag already exists, the
existing release is updated (asset replaced).

Auth: relies on ``gh`` CLI being authenticated against the repo. The
script does not handle token-based auth itself — that's the deployed
app's job (``db_bootstrap.py``).
"""

from __future__ import annotations

import argparse
import gzip
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "diamond.db"
GZ_PATH = ROOT / "data" / "diamond.db.gz"
STAMP_PATH = ROOT / "data" / "refresh_stamp.txt"
CACHE_DIR = ROOT / "data" / "cache"


def _latest_cache_parquet(prefix: str) -> Path | None:
    """Return the most-recently-modified ``data/cache/{prefix}_*.parquet``,
    or None if none exist. Used to ship the LIVE feature cache alongside
    the DB so the deployed app skips the slow feature-build path on first
    page load (the parquets are gitignored — without this, the cloud app
    rebuilds the 60k-row feature DataFrame from raw Season + BattingStats
    rows every cold-boot, ~1-2 minutes).
    """
    if not CACHE_DIR.exists():
        return None
    matches = sorted(
        CACHE_DIR.glob(f"{prefix}_*.parquet"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return matches[0] if matches else None


def _run(cmd: list[str], check: bool = True,
         capture: bool = False) -> subprocess.CompletedProcess:
    """Wrap subprocess.run with shared defaults."""
    return subprocess.run(
        cmd, check=check,
        capture_output=capture, text=capture,
    )


def _gzip_db() -> Path:
    """Compress data/diamond.db → data/diamond.db.gz. Returns the gz path."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DB not found at {DB_PATH}")
    print(f"Compressing {DB_PATH} → {GZ_PATH} ...", flush=True)
    with open(DB_PATH, "rb") as f_in, gzip.open(GZ_PATH, "wb",
                                                 compresslevel=6) as f_out:
        shutil.copyfileobj(f_in, f_out)
    in_mb = DB_PATH.stat().st_size / 1_000_000
    out_mb = GZ_PATH.stat().st_size / 1_000_000
    print(f"  {in_mb:.1f} MB → {out_mb:.1f} MB ({out_mb/in_mb:.0%})",
          flush=True)
    return GZ_PATH


def _release_tag(today: date | None = None) -> str:
    today = today or date.today()
    return f"db-{today.isoformat()}"


def _release_notes() -> str:
    """Body for the release. Pulls the most-recent refresh stamp if present."""
    if STAMP_PATH.exists():
        return (
            "DB snapshot for the Streamlit-Cloud-deployed app.\n\n"
            f"Refresh stamp: `{STAMP_PATH.read_text().strip()}`\n\n"
            "Pulled at app startup by `db_bootstrap.ensure_db()`."
        )
    return (
        "DB snapshot for the Streamlit-Cloud-deployed app.\n\n"
        "Pulled at app startup by `db_bootstrap.ensure_db()`."
    )


def _release_exists(tag: str) -> bool:
    p = _run(
        ["gh", "release", "view", tag],
        check=False, capture=True,
    )
    return p.returncode == 0


def _create_release(tag: str, notes: str) -> None:
    print(f"Creating release {tag} ...", flush=True)
    _run([
        "gh", "release", "create", tag,
        "--title", f"DB snapshot {tag}",
        "--notes", notes,
        "--latest",  # mark as latest so the bootstrap finds it
    ])


def _update_release_notes(tag: str, notes: str) -> None:
    print(f"Updating release {tag} notes ...", flush=True)
    _run([
        "gh", "release", "edit", tag,
        "--notes", notes,
        "--latest",
    ])


def _upload_asset(tag: str, asset: Path) -> None:
    print(f"Uploading {asset.name} to release {tag} ...", flush=True)
    _run([
        "gh", "release", "upload", tag,
        str(asset),
        "--clobber",  # replace existing asset on same-day re-run
    ])


def _prune_old_db_releases(keep: int) -> None:
    """Delete all but the ``keep`` most recent ``db-*`` releases.

    Each snapshot is ~24 MB; without pruning we accumulate ~9 GB / yr
    on the repo. Audit fix 2026-05-03.
    """
    proc = _run(
        ["gh", "release", "list",
         "--json", "tagName,createdAt",
         "--limit", "200"],
        check=False, capture=True,
    )
    if proc.returncode != 0:
        print(f"  (could not list releases for prune: {proc.stderr.strip()})",
              flush=True)
        return
    import json as _json
    try:
        items = _json.loads(proc.stdout)
    except _json.JSONDecodeError:
        return
    db_items = sorted(
        (i for i in items if i["tagName"].startswith("db-")),
        key=lambda i: i["createdAt"],
        reverse=True,
    )
    stale = db_items[keep:]
    if not stale:
        return
    print(f"  Pruning {len(stale)} old db-* releases (keeping {keep})",
          flush=True)
    for item in stale:
        _run(
            ["gh", "release", "delete", item["tagName"], "--yes",
             "--cleanup-tag"],
            check=False, capture=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tag", default=None,
        help="Release tag (default: db-YYYY-MM-DD).",
    )
    parser.add_argument(
        "--keep-gz", action="store_true",
        help="Keep the local .gz file after upload (default: delete).",
    )
    parser.add_argument(
        "--keep-releases", type=int, default=14,
        help="Keep this many recent db-* releases; older ones are "
             "pruned. Default 14 (~2 weeks of dailies). Set 0 to "
             "disable pruning.",
    )
    args = parser.parse_args()

    tag = args.tag or _release_tag()
    notes = _release_notes()

    gz = _gzip_db()
    try:
        if _release_exists(tag):
            _update_release_notes(tag, notes)
        else:
            _create_release(tag, notes)
        _upload_asset(tag, gz)

        # Bundle the live feature parquets so cold-boot doesn't pay the
        # feature-build cost. Released as standalone .parquet assets;
        # ``db_bootstrap`` downloads them into ``data/cache/`` if present.
        for prefix in ("hitter_features", "pitcher_features"):
            src = _latest_cache_parquet(prefix)
            if src is None:
                print(f"  (no {prefix}_*.parquet in data/cache/, skipping)",
                      flush=True)
                continue
            # Upload under a stable filename so the bootstrap can find
            # them without knowing the version hash.
            stable = ROOT / "data" / "cache" / f"{prefix}_latest.parquet"
            shutil.copyfile(src, stable)
            try:
                _upload_asset(tag, stable)
            finally:
                if stable.exists():
                    stable.unlink()
    finally:
        if not args.keep_gz and gz.exists():
            gz.unlink()

    if args.keep_releases > 0:
        _prune_old_db_releases(args.keep_releases)

    print(f"Done. Release: {tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
