#!/usr/bin/env bash
# Deploy the site and the API to Vercel (internal use).
#
#   scripts/deploy_vercel.sh            # API (fresh snapshot) + website
#   scripts/deploy_vercel.sh --api-only # just push the current snapshot
#
# Live:  https://diamond-projections.vercel.app       (web/, Next.js)
#        https://diamond-projections-api.vercel.app   (FastAPI, read-only)
#
# The API ships with its own SQLite file: only the is_current snapshot
# (~58 MB), built by scripts/build_api_db.py from data/diamond.db. Data
# changes only when this script runs; refresh.sh calls it with --api-only
# after each build-snapshot. The site needs a redeploy only when web/
# code changes.
#
# Needs a one-time `npx vercel@<VERCEL_CLI> login`. Projects live on the
# yonibecker Hobby team. Without a login the script exits 0 and says so.
set -euo pipefail

VERCEL_CLI="vercel@65.8.0"
WEB_URL="https://diamond-projections.vercel.app"
API_URL="https://diamond-projections-api.vercel.app"

API_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --api-only) API_ONLY=1 ;;
    *) echo "unknown arg: $arg (use --api-only)" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${DIAMOND_PYTHON:-$ROOT/.venv/bin/python}"
vercel() { npx --yes "$VERCEL_CLI" "$@"; }

if ! vercel whoami >/dev/null 2>&1; then
  echo "deploy_vercel: not logged in to Vercel; skipping (run: npx $VERCEL_CLI login)"
  exit 0
fi

# --- API: package + current snapshot -----------------------------------
# Staged under build/ (gitignored). The folder name is the Vercel project
# name, and its .vercel/ link is kept between runs.
STAGE="$ROOT/build/diamond-projections-api"
mkdir -p "$STAGE"
# Wipe everything but the .vercel project link: `vercel deploy` uploads the
# whole directory, so any stray leftover file (e.g. a past macOS "file 2.db"
# copy conflict) silently inflates the bundle past the function size cap.
find "$STAGE" -mindepth 1 -maxdepth 1 ! -name .vercel -exec rm -rf {} +
cp "$ROOT"/deploy/vercel-api/{index.py,requirements.txt} "$STAGE/"
mkdir -p "$STAGE/diamond_projections"
cp "$ROOT"/src/diamond_projections/{__init__,config,models}.py "$STAGE/diamond_projections/"
rsync -a --exclude __pycache__ "$ROOT/src/diamond_projections/api" "$STAGE/diamond_projections/"
"$PY" "$ROOT/scripts/build_api_db.py" "$STAGE/snapshot.db"
# Gzipped (~5.5x smaller): the raw snapshot now runs ~100 MB, which pushed
# the bundled function over Vercel's 225 MB cap. index.py decompresses to
# /tmp on cold start.
gzip -9 -f "$STAGE/snapshot.db"

echo "--- deploy API"
(cd "$STAGE" && vercel deploy --prod --yes --env "DIAMOND_API_CORS_ORIGINS=$WEB_URL")

# Production alias can take a few seconds to move to the new deployment.
for _ in 1 2 3 4 5 6; do
  code=$(curl -s -o /dev/null -w "%{http_code}" "$API_URL/v1/meta" || true)
  [ "$code" = "200" ] && break
  sleep 5
done
[ "$code" = "200" ] || { echo "deploy_vercel: $API_URL/v1/meta returned $code" >&2; exit 1; }
echo "API ok: $API_URL/v1/meta"

# --- Website -----------------------------------------------------------
if [ "$API_ONLY" = 0 ]; then
  echo "--- deploy web"
  # NEXT_PUBLIC_* is inlined at build time, so it is a build env, not runtime.
  (cd "$ROOT/web" && vercel deploy --prod --yes \
      --build-env "NEXT_PUBLIC_API_URL=$API_URL/v1")
  echo "Site: $WEB_URL"
fi
