#!/usr/bin/env bash
# Diamond Projections refresh.
#
# Two modes:
#
# - Default (in-season): ingest current-year stats, recompute factors,
#   rebuild the projection snapshot. Skips label-outcomes,
#   train-comp-models, and fit-calibration — those are no-ops in-season
#   because outcome labels only update when a season closes.
#
# - --offseason: also re-labels outcomes, retrains comp models, and
#   refits the calibrator. Run once after the season ends and before
#   the next one begins.
#
# Logs to data/logs/refresh_<date>.log.
# Install as a launchd job (macOS) with: scripts/com.diamond.refresh.plist

set -euo pipefail

# Surface failures via macOS notification + ensure the failure shows up
# in launchd_stderr.log even when the failing command was inside a
# pipeline. Pure best-effort — if osascript is unavailable, the trap
# still echoes the error.
_diamond_trap() {
  local exit_code=$?
  echo "!!! refresh.sh FAILED with exit $exit_code at line $1 !!!" >&2
  if command -v osascript >/dev/null 2>&1; then
    osascript -e "display notification \"refresh.sh failed (exit ${exit_code}). See $LOG_FILE.\" with title \"Diamond Projections\"" 2>/dev/null || true
  fi
}
trap '_diamond_trap $LINENO' ERR

MODE="daily"
for arg in "$@"; do
  case "$arg" in
    --offseason) MODE="offseason" ;;
    --daily)     MODE="daily" ;;
    *) echo "unknown arg: $arg (use --daily or --offseason)" >&2; exit 2 ;;
  esac
done

# Keep the Mac awake for the whole run. Under launchd the job used to stall
# whenever the Mac idled into sleep: 25 minutes of work took 2-4 hours
# (Dec 2026 logs; pmset showed deep idle in the gaps). caffeinate -i holds
# off idle sleep only until the script exits.
if [ -z "${DIAMOND_CAFFEINATED:-}" ] && command -v caffeinate >/dev/null 2>&1; then
  export DIAMOND_CAFFEINATED=1
  exec caffeinate -i /bin/bash "$0" "$@"
fi

PROJECT_DIR="${DIAMOND_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$PROJECT_DIR"

DATE_STAMP="$(date +%Y-%m-%d)"
LOG_DIR="$PROJECT_DIR/data/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/refresh_${MODE}_${DATE_STAMP}.log"

# Log housekeeping. Every run is tee'd to stdout, which launchd appends to
# launchd_stdout.log forever (2.2 GB by 2026-11-15). Keep the last 5 MB of
# the launchd logs once they pass 100 MB, and drop dated logs after 30 days.
for f in "$LOG_DIR/launchd_stdout.log" "$LOG_DIR/launchd_stderr.log"; do
  if [ -f "$f" ] && [ "$(wc -c < "$f")" -gt 104857600 ]; then
    tail -c 5242880 "$f" > "$f.tmp" && mv "$f.tmp" "$f"
  fi
done
find "$LOG_DIR" -name 'refresh_*.log' -mtime +30 -delete 2>/dev/null || true

export PYTHONPATH="$PROJECT_DIR/src:${PYTHONPATH:-}"

# Default to the repo's .venv interpreter when DIAMOND_PYTHON isn't set
# explicitly. Without this, manual runs from a shell where ``python3``
# resolves to a system / anaconda interpreter pick up a different
# sklearn / pandas than the venv. Unpickling models fit under the venv
# then blows up with attribute errors (e.g. LogisticRegression missing
# ``multi_class``). The launchd plist sets DIAMOND_PYTHON explicitly,
# so this only kicks in for manual invocations.
_VENV_PY="$PROJECT_DIR/.venv/bin/python"
if [ -z "${DIAMOND_PYTHON:-}" ] && [ -x "$_VENV_PY" ]; then
    PY="$_VENV_PY"
else
    PY="${DIAMOND_PYTHON:-python3}"
fi

{
  echo "=== Diamond Projections refresh ($MODE) @ $(date -Iseconds) ==="

  # 1. Pull latest season stats (current year only, to be fast).
  #    Skipped November-February: no MLB/MiLB games, and the pull walks
  #    ~19.5k players (about 5 h) to find nothing (2026-11-15: every batch
  #    "0 seasons"). DIAMOND_FORCE_STATS=1 runs it anyway.
  CURRENT_YEAR="$(date +%Y)"
  MONTH="$((10#$(date +%m)))"
  if [ "$MONTH" -ge 3 ] && [ "$MONTH" -le 10 ] || [ "${DIAMOND_FORCE_STATS:-0}" = "1" ]; then
    echo "--- ingest-stats $CURRENT_YEAR"
    $PY -m diamond_projections.cli ingest-stats --start "$CURRENT_YEAR" --end "$CURRENT_YEAR"
  else
    echo "--- ingest-stats skipped (no games in month $MONTH; DIAMOND_FORCE_STATS=1 to force)"
  fi

  # 1b. Pull current-year Savant Statcast leaderboards (Tier 6B #13).
  #     Cheap CSV pull from Baseball Savant — 2026 rookie-eligibles
  #     pick up Statcast metrics as soon as they debut,
  #     instead of capping at 2025. Non-fatal: refresh keeps going if
  #     Savant is unreachable.
  echo "--- ingest-statcast $CURRENT_YEAR"
  #     --refresh: re-download the current season's CSVs; without it the
  #     season stayed frozen at its first daily fetch (2026: May / Aug).
  $PY -m diamond_projections.cli ingest-statcast \
      --start "$CURRENT_YEAR" --end "$CURRENT_YEAR" --kind both --refresh \
      || echo "ingest-statcast failed (non-fatal); projections use prior Statcast"

  # 1c. Refresh amateur draft boards (FG + MLB Pipeline). The cloud's
  #     daily-refresh container ships without ScoutingGrades.updated_at
  #     freshness signals; without a daily re-scrape, the Draft page's
  #     90-day cohort window slowly empties as the tracked board ages
  #     past the cutoff. Both endpoints are cheap (single FG fetch,
  #     single GraphQL POST) — non-fatal if either is unreachable.
  # Pull current draft class plus the prior two — recently-signed
  # draftees (Willits / Holliday / Griffin / Yesavage) keep their
  # FG draft-board scouting grades on the class-year board until FG
  # promotes them to the main prospect board, sometimes a year+ after
  # signing. Without backfilling prior years, their FV stays NULL and
  # the comp model's FV-prior nudge can't fire.
  # One failure skips the other years: since 2026-11 FanGraphs answers every
  # scripted request with a Cloudflare challenge (403), so the rest would
  # fail the same way.
  for AY in "$CURRENT_YEAR" "$((CURRENT_YEAR - 1))" "$((CURRENT_YEAR - 2))"; do
    echo "--- ingest-amateur-class --year $AY"
    if ! $PY -m diamond_projections.cli ingest-amateur-class --year "$AY"; then
      echo "ingest-amateur-class --year $AY failed (non-fatal); skipping the older boards"
      break
    fi
  done
  echo "--- ingest-pipeline-class --year $CURRENT_YEAR"
  $PY -m diamond_projections.cli ingest-pipeline-class --year "$CURRENT_YEAR" \
      || echo "ingest-pipeline-class failed (non-fatal); Pipeline ranks won't refresh"

  # Pipeline Top-100 (already-signed prospects). Stamps pipeline_fv
  # onto ScoutingGrades for prospects FG already grades, so the comp
  # distance can match on FG-vs-Pipeline disagreements.
  echo "--- ingest-pipeline-top100 --year $CURRENT_YEAR"
  $PY -m diamond_projections.cli ingest-pipeline-top100 --year "$CURRENT_YEAR" \
      || echo "ingest-pipeline-top100 failed (non-fatal); pipeline_fv stays stale"

  # 1d. Pull current-year IL placements from MLB StatsAPI transactions.
  #     Injuries happen in-season continuously; daily refresh keeps the
  #     comp-distance injury features fresh. Idempotent on tx id —
  #     re-runs against the same date range are no-ops. Only the
  #     current year is fetched daily; offseason refresh below pulls
  #     the prior year too in case of late updates.
  echo "--- ingest-injuries-mlb --start $CURRENT_YEAR --end $CURRENT_YEAR"
  $PY -m diamond_projections.cli ingest-injuries-mlb \
      --start "$CURRENT_YEAR" --end "$CURRENT_YEAR" \
      || echo "ingest-injuries-mlb failed (non-fatal); will retry tomorrow"

  # 1e. Roster moves (signings, trades, claims, releases, retirements) from
  #     the StatsAPI transactions feed. The snapshot applies each player's
  #     latest move to his org and contract status. Non-fatal.
  echo "--- ingest-transactions"
  $PY -m diamond_projections.cli ingest-transactions \
      || echo "ingest-transactions failed (non-fatal); orgs keep the last-stint team"
  #     Contract dollars come from saved RosterResource pages. List clubs whose
  #     page has changed since it was saved; on Mondays, also raise a macOS
  #     notification so the pages get re-saved (see CLAUDE.md, Phase 3).
  STALE="$($PY -m diamond_projections.cli contracts-stale 2>/dev/null || true)"
  echo "$STALE"
  if [ "$(date +%u)" = "1" ] && echo "$STALE" | grep -q "re-save:"; then
    CLUBS="$(echo "$STALE" | sed -n 's/.*re-save: \(.*\)):$/\1/p')"
    osascript -e "display notification \"Re-save RosterResource payroll pages: $CLUBS\" with title \"Diamond Projections\"" 2>/dev/null || true
  fi

  # 1f. In season: current records, which say how much of the season is left
  #     (in_season.py). Without them the snapshot falls back to the calendar.
  if [ "$MONTH" -ge 3 ] && [ "$MONTH" -le 10 ]; then
    echo "--- ingest-standings"
    $PY -m diamond_projections.cli ingest-standings --season "$CURRENT_YEAR" \
        || echo "ingest-standings failed (non-fatal); season progress uses the last pull or the calendar"
  fi
  # 1g. Just after the season: the finished season's FanGraphs lines and OAA.
  #     Only then do the MLB models move on to next year. Not pulled in
  #     season (partial lines aren't used). FanGraphs may block it (403): the
  #     snapshot warns and keeps projecting from the last complete season.
  if [ "$MONTH" -eq 10 ] && [ "$((10#$(date +%d)))" -ge 5 ] || [ "$MONTH" -eq 11 ]; then
    echo "--- ingest-mlb-seasons $CURRENT_YEAR"
    $PY -m diamond_projections.cli ingest-mlb-seasons --start "$CURRENT_YEAR" --end "$CURRENT_YEAR" \
        || echo "ingest-mlb-seasons failed (non-fatal); MLB models stay on the last complete season"
  fi

  # 2. Recompute MiLBe factors. Cheap and worth doing daily so projections
  #    pick up the latest in-season transitions, even if the in-season
  #    cells are mostly fallback until ~July.
  echo "--- compute-league-factors"
  $PY -m diamond_projections.cli compute-league-factors

  # 3-5. Outcome-dependent steps. Only meaningful when the season has
  #      closed and new outcomes are available — running them daily
  #      in-season is wasted work AND can introduce subtle drift if a
  #      mid-season WAR proxy slips through.
  if [ "$MODE" = "offseason" ]; then
    LAST_COMPLETED_YEAR="$((CURRENT_YEAR - 1))"
    echo "--- label-outcomes (through $LAST_COMPLETED_YEAR)"
    $PY -m diamond_projections.cli label-outcomes --through-year "$LAST_COMPLETED_YEAR"

    # Contract snapshot for surplus value. Offseason-only: contracts
    # mostly change between seasons. Non-fatal, since FanGraphs may
    # serve a Cloudflare challenge. Rows from the last good snapshot
    # stay in place.
    echo "--- ingest-contracts"
    $PY -m diamond_projections.cli ingest-contracts || \
      echo "ingest-contracts failed (non-fatal); contracts keep last snapshot"

    echo "--- clear-cache"
    $PY -m diamond_projections.cli clear-cache

    echo "--- train-comp-models"
    $PY -m diamond_projections.cli train-comp-models

    # GBM baseline (the blend partner of the comp model). Was missing
    # from the offseason refresh — pre-2026-05-12, the GBM kept
    # whatever cohort it was trained on the first time and only got
    # retrained by manual fit-ensemble invocations. Critical to retrain
    # when the labeled cohort or features change.
    echo "--- fit-ensemble"
    $PY -m diamond_projections.cli fit-ensemble || \
      echo "fit-ensemble failed (non-fatal); blend will use prior GBM"

    echo "--- fit-calibration"
    $PY -m diamond_projections.cli fit-calibration || \
      echo "fit-calibration failed (non-fatal); projections use prior calibrator"

    # Pre-project every prospect into a SQLite table; build-snapshot
    # reads it for prospect routing and the prospect model's inputs.
    echo "--- prebuild-prospects"
    $PY -m diamond_projections.cli prebuild-prospects || \
      echo "prebuild-prospects failed (non-fatal); app will fall back to live build"

    # Front-office snapshot (Phase 2): project every current player
    # through the unified trajectory layer and write one ranking run to
    # the projection_snapshots tables the API serves. Runs after the
    # prospect artifacts + prebuilt table are fresh. Non-fatal: on
    # failure the previous snapshot stays is_current. The walk-forward
    # correction factors (data/validation/trajectory_corrections.json)
    # are refit only on demand via `validate-trajectory`.
    echo "--- build-snapshot"
    $PY -m diamond_projections.cli build-snapshot || \
      echo "build-snapshot failed (non-fatal); API keeps the previous snapshot"
  else
    # Daily path still needs to clear the cache so feature rebuilds
    # pick up freshly recomputed factors.
    echo "--- clear-cache"
    $PY -m diamond_projections.cli clear-cache

    # Rebuild the prebuilt prospects table so the dashboard's fast-path
    # reads the SAME projections the card-payload pipeline produces.
    # Without this, daily ingest writes new 2026 stats → live features
    # change → live card payload diverges from the stale cached table.
    # Audit fix 2026-05-12.
    echo "--- prebuild-prospects"
    $PY -m diamond_projections.cli prebuild-prospects || \
      echo "prebuild-prospects failed (non-fatal); table will read stale until next refresh"
  fi

  # 6. Daily: rebuild the snapshot the website serves (the offseason path
  #    built it above). Non-fatal: on failure the API keeps the previous one.
  if [[ "$MODE" == "daily" ]]; then
    echo "--- build-snapshot"
    $PY -m diamond_projections.cli build-snapshot || \
      echo "build-snapshot failed (non-fatal); API keeps the previous snapshot"
  fi

  # 6b. Push the new snapshot to the live API (Vercel). Non-fatal, and a
  #     no-op without a Vercel login; the site keeps the previous data.
  echo "--- deploy_vercel --api-only"
  "$PROJECT_DIR/scripts/deploy_vercel.sh" --api-only || \
    echo "deploy_vercel failed (non-fatal); live site keeps the previous snapshot"

  # 6c. Private backup of the DB to ~/Diamond Projections backups (or DIAMOND_BACKUP_DIR).
  echo "--- backup_db"
  if ! $PY "$PROJECT_DIR/scripts/backup_db.py"; then
    echo "backup_db failed (non-fatal); the DB has no fresh backup"
    osascript -e 'display notification "Database backup failed. See the refresh log." with title "Diamond Projections"' 2>/dev/null || true
  fi

  # 7. Snapshot a version stamp so every projection can be traced back.
  STAMP_FILE="$PROJECT_DIR/data/refresh_stamp.txt"
  GIT_SHA="$(git -C "$PROJECT_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "$DATE_STAMP  mode=$MODE  git=$GIT_SHA" > "$STAMP_FILE"
  echo "Wrote stamp: $(cat "$STAMP_FILE")"

  echo "=== refresh complete ($MODE) @ $(date -Iseconds) ==="
} 2>&1 | tee "$LOG_FILE"
