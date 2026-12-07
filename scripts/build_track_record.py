"""Build web/src/data/track_record.json from the walk-forward reports.

The site's Track record page shows backtests: projections the models would
have made at past as-of dates, scored against what players then did. Live
snapshots only start on 2026-11-12, so there is nothing live to score yet.

Inputs (written by `diamond validate-trajectory` and `diamond validate-mlb`):
  data/validation/trajectory_walk_forward.md
  data/validation/mlb_walk_forward.md

Rerun after either report changes:
  PYTHONPATH=src .venv/bin/python scripts/build_track_record.py
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAJ = ROOT / "data/validation/trajectory_walk_forward.md"
MLB = ROOT / "data/validation/mlb_walk_forward.md"
OUT = ROOT / "web/src/data/track_record.json"


def _num(s: str):
    s = s.strip().replace("+", "")
    if s in ("—", "-", ""):
        return None
    try:
        return float(s) if "." in s else int(s)
    except ValueError:
        return s


def tables(lines: list[str]) -> list[tuple[str, str, list[dict]]]:
    """Every markdown table as (section heading, bold label above it, rows)."""
    out, heading, label, i = [], "", "", 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("#"):
            heading, label = ln.lstrip("#").strip(), ""
        elif ln.startswith("**") and ln.rstrip().endswith("**"):
            label = ln.strip().strip("*")
        elif ln.startswith("|") and i + 1 < len(lines) and lines[i + 1].startswith("|---"):
            cols = [c.strip() for c in ln.strip().strip("|").split("|")]
            rows, i = [], i + 2
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows.append({c: _num(v) for c, v in zip(cols, cells)})
                i += 1
            out.append((heading, label, rows))
            continue
        i += 1
    return out


def section(tabs, prefix):
    return [(lab, rows) for h, lab, rows in tabs if h.startswith(prefix)]


def build() -> dict:
    traj = tables(TRAJ.read_text().splitlines())
    mlb = tables(MLB.read_text().splitlines())

    # Prospects: 7-yr calibration by projected bucket (stacked = production).
    calibration = []
    for lab, rows in section(traj, "Prospect 7-yr calibration"):
        m = re.match(r"(\w+) / as-of (\d+) / (.+)", lab)
        if not m or not m.group(3).startswith("stacked"):
            continue
        calibration.append({"type": m.group(1), "as_of": int(m.group(2)), "buckets": [
            {"n": r["n"], "projected": r["mean projected"], "realized": r["mean realized"]}
            for r in rows]})

    # Prospects: all holdout and top 5%, next-3 and 7-yr, stacked.
    (_, prows), = section(traj, "Prospect paths")
    prospect_summary = [
        {k: r[k] for k in ("type", "as_of", "horizon", "cohort", "n", "rmse", "bias",
                           "mean_pred", "mean_real", "rho")}
        for r in prows if str(r["version"]).startswith("stacked")]

    # Prospects: chance of a 2+ WAR career (calibrated).
    (_, arows), = section(traj, "Prospects: chance of a 2+ WAR")
    war2 = [{k: r[k] for k in ("type", "as_of", "n", "auc", "brier", "mean_pred", "rate")}
            for r in arows if str(r["version"]).startswith("calibrated")]

    # MLB: per-season corrected, every as-of year, all + top 10%.
    (_, mrows), = section(traj, "MLB model: bias before/after")
    mlb_summary = [
        {k: r[k] for k in ("type", "as_of", "horizon", "cohort", "n", "rmse", "bias",
                           "mean_pred", "mean_real", "rho")}
        for r in mrows
        if r["version"] == "per-season corrected" and r["horizon"] in ("next-3", "10-yr")
        and (r["cohort"] == "all" or str(r["cohort"]).startswith("top 10%"))]

    # MLB comp vs Marcel, next 3 seasons, pooled, by stratum (raw comp model).
    # The report has two such tables, hitters then pitchers.
    vs_marcel = []
    next3 = [rows for h, _, rows in mlb if h.startswith("Next 3 seasons")]
    assert len(next3) == 2, "expected hitter and pitcher next-3 tables"
    for ptype, rows in zip(("hitter", "pitcher"), next3):
        for r in rows:
            vs_marcel.append({"type": ptype, "stratum": r["stratum"], "n": r["n (3y)"],
                              "comp_rmse": r["comp RMSE"], "marcel_rmse": r["Marcel RMSE"],
                              "comp_rho": r["comp ρ"], "marcel_rho": r["Marcel ρ"],
                              "coverage": r["p10–p90 cov"]})

    # Gray zone: early-career players, pooled, the three sources side by side.
    gray = []
    for h, lab, rows in traj:
        if h.startswith(("hitter: chosen ramp", "pitcher: chosen ramp")) and lab == "pooled":
            ptype = h.split(":")[0]
            ramp = re.search(r"chosen ramp \(([\d.]+), ([\d.]+)\)", h)
            chosen = f"{int(float(ramp.group(1)))}-{int(float(ramp.group(2)))}"
            for r in rows:
                if r["ramp"] in ("prospect only", "MLB only", chosen):
                    gray.append({"type": ptype, "source": "blend" if r["ramp"] == chosen else r["ramp"],
                                 "n": r["n"], "rmse": r["rmse"], "bias": r["bias"],
                                 "mean_pred": r["mean_pred"], "mean_real": r["mean_real"],
                                 "rho": r["rho"]})

    return {
        "generated": date.today().isoformat(),
        "reports": {
            "trajectory": date.fromtimestamp(TRAJ.stat().st_mtime).isoformat(),
            "mlb": date.fromtimestamp(MLB.stat().st_mtime).isoformat(),
        },
        "prospect_calibration": calibration,
        "prospect_summary": prospect_summary,
        "prospect_war2": war2,
        "mlb_summary": mlb_summary,
        "mlb_vs_marcel": vs_marcel,
        "gray_zone": gray,
    }


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data = build()
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}: "
          + ", ".join(f"{k} {len(v)}" for k, v in data.items() if isinstance(v, list)))
