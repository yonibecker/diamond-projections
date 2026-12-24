#!/usr/bin/env python
"""Back up ``data/diamond.db`` to a private folder off this Mac (iCloud Drive).

The DB holds data that can't be pulled again (hand-saved payroll pages, the
projection history), and it is gitignored. ``refresh.sh`` runs this daily.

    python scripts/backup_db.py            # skips if there is no iCloud Drive
    DIAMOND_BACKUP_DIR=/path python scripts/backup_db.py

It never uploads anywhere public: the GitHub repo is public and the DB holds
licensed FanGraphs data, so don't put it in a release.

The copy is consistent even while the DB is in use, leaves out the snapshot
tables (``build-snapshot`` rewrites them), and is checked before it replaces
anything. Keeps the 5 newest backups and the first of each of the last 6
months. Restore: ``gunzip -c diamond-YYYY-MM-DD.db.gz > data/diamond.db``,
then ``diamond build-snapshot``.
"""
from __future__ import annotations

import argparse
import gzip
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ICLOUD = Path.home() / "Library/Mobile Documents/com~apple~CloudDocs"
# Rebuilt by build-snapshot; ~60% of the DB. The projection history stays.
REBUILT = ("player_comps", "player_trajectory_points", "player_projections", "projection_snapshots")
KEEP_DAILY, KEEP_MONTHLY = 5, 6
_NAME = re.compile(r"^diamond-(\d{4}-\d{2}-\d{2})\.db\.gz$")


def backup_dir() -> Path | None:
    env = os.environ.get("DIAMOND_BACKUP_DIR")
    if env:
        return Path(env).expanduser()
    return ICLOUD / "Diamond Projections backups" if ICLOUD.is_dir() else None


def back_up(db: Path, dest: Path, today: date) -> Path:
    if not db.exists():
        raise FileNotFoundError(db)
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"diamond-{today.isoformat()}.db.gz"
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "copy.db"
        src, dst = sqlite3.connect(f"file:{db}?mode=ro", uri=True), sqlite3.connect(copy)
        src.backup(dst)
        src.close()
        have = {r[0] for r in dst.execute("select name from sqlite_master where type = 'table'")}
        for t in REBUILT:
            if t in have:
                dst.execute(f"delete from {t}")
        dst.commit()
        dst.execute("vacuum")
        ok = dst.execute("pragma integrity_check").fetchone()[0]
        dst.close()
        if ok != "ok":
            raise RuntimeError(f"backup failed its integrity check: {ok}")
        part = out.with_name(out.name + ".part")
        with open(copy, "rb") as f, gzip.open(part, "wb", compresslevel=6) as g:
            shutil.copyfileobj(f, g)
        part.replace(out)
    return out


def stale(names: list[str]) -> list[str]:
    """Backups to delete: all but the newest few and each month's first."""
    dated = sorted(n for n in names if _NAME.match(n))
    first_of_month: dict[str, str] = {}
    for n in dated:
        first_of_month.setdefault(_NAME.match(n).group(1)[:7], n)
    keep = set(dated[-KEEP_DAILY:]) | set(list(first_of_month.values())[-KEEP_MONTHLY:])
    return [n for n in dated if n not in keep]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", type=Path, default=ROOT / "data" / "diamond.db")
    a = ap.parse_args()
    dest = backup_dir()
    if dest is None:
        print("backup_db: no iCloud Drive folder; set DIAMOND_BACKUP_DIR to back up", file=sys.stderr)
        return 1
    out = back_up(a.db, dest, date.today())
    print(f"Backed up to {out} ({out.stat().st_size / 1e6:.0f} MB)")
    for n in stale([p.name for p in dest.iterdir()]):
        (dest / n).unlink()
        print(f"  removed old backup {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
