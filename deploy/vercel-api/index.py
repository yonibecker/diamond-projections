"""Vercel entry point for the read-only API.

``scripts/deploy_vercel.sh`` stages this next to a copy of the
``diamond_projections`` package and ``snapshot.db`` (the current
projection snapshot only), then deploys the folder; Vercel's FastAPI preset serves ``app``.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from diamond_projections.api.app import create_app  # noqa: E402

# CORS origins come from DIAMOND_API_CORS_ORIGINS, set at deploy time.
app = create_app(db_path=ROOT / "snapshot.db")
