"""Write a read-only API database holding only the current snapshot.

The full pipeline DB is ~270 MB; the API reads just the four snapshot
tables for ``is_current``, which come to ~56 MB, plus the (small)
projection history table, copied whole.

    python scripts/build_api_db.py OUT.db [--db data/diamond.db]
"""

import argparse
import sqlite3
from pathlib import Path

TABLES = ("projection_snapshots", "player_projections",
          "player_trajectory_points", "player_comps")
# Copied whole: it spans snapshots (only rows where a projection moved).
HISTORY = "player_projection_history"
# Also whole; absent until the first snapshot that writes it.
STATS = "player_stat_lines"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--db", type=Path,
                    default=Path(__file__).resolve().parent.parent / "data" / "diamond.db")
    a = ap.parse_args()
    a.out.unlink(missing_ok=True)
    src = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    (snap,) = src.execute(
        "select id from projection_snapshots where is_current = 1").fetchone()
    ddl = [r[0] for r in src.execute(
        "select sql from sqlite_master where sql is not null and tbl_name in (%s)"
        % ",".join("?" * (len(TABLES) + 2)), (*TABLES, HISTORY, STATS))]
    src.close()
    out = sqlite3.connect(f"file:{a.out}", uri=True)   # uri: lets attach use mode=ro
    for stmt in ddl:
        out.execute(stmt)
    out.execute("attach database ? as src", (f"file:{a.db}?mode=ro",))
    out.execute("insert into projection_snapshots select * from src.projection_snapshots"
                " where id = ?", (snap,))
    for t in TABLES[1:]:
        out.execute(f"insert into {t} select * from src.{t} where snapshot_id = ?", (snap,))
    for t in (HISTORY, STATS):
        if any(t in d for d in ddl):
            out.execute(f"insert into {t} select * from src.{t}")
    out.commit()
    out.execute("detach database src")
    out.execute("vacuum")
    n = out.execute("select count(*) from player_projections").fetchone()[0]
    out.close()
    print(f"snapshot {snap}: {n} players -> {a.out} "
          f"({a.out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
