"""Vercel entry point for the read-only API.

``scripts/deploy_vercel.sh`` stages this next to a copy of the
``diamond_projections`` package and ``snapshot.db.gz`` (the current
projection snapshot only), then deploys the folder; Vercel's FastAPI preset serves ``app``.
"""

import gzip
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from diamond_projections.api.app import create_app  # noqa: E402

# Shipped gzipped (~5.5x smaller) to stay under Vercel's function size cap;
# decompressed once per cold start into /tmp, which is writable.
DB_PATH = Path("/tmp/snapshot.db")
if not DB_PATH.exists():
    with gzip.open(ROOT / "snapshot.db.gz", "rb") as src, open(DB_PATH, "wb") as dst:
        shutil.copyfileobj(src, dst)

# CORS origins come from DIAMOND_API_CORS_ORIGINS, set at deploy time.
app = create_app(db_path=DB_PATH)
