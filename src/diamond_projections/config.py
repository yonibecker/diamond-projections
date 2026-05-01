"""Application configuration loaded from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Version ---
MODEL_VERSION = "v1.1"

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = Path(os.getenv("DIAMOND_CACHE_DIR", str(DATA_DIR / "cache")))
MODEL_DIR = Path(os.getenv("DIAMOND_MODEL_DIR", str(DATA_DIR / "models")))
CARDS_DIR = DATA_DIR / "cards"

# --- Database ---
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DATA_DIR / 'diamond.db'}")

# --- External APIs ---
MLB_STATS_API_BASE = "https://statsapi.mlb.com/api/v1"

# --- Pipeline defaults ---
DEFAULT_SEASON_START = 2005
DEFAULT_SEASON_END = 2026
DEFAULT_TRAIN_START = 2005
DEFAULT_TRAIN_END = 2016  # exclusive
DEFAULT_TEST_START = 2016
DEFAULT_TEST_END = 2020   # exclusive
DEFAULT_CONCURRENCY = 20
DEFAULT_BATCH_SIZE = 200
DEFAULT_TOP_N = 50

# --- Feature thresholds ---
MIN_PA_HITTER = 30        # Minimum PA per season to include in features
MIN_IP_PITCHER = 10.0     # Minimum IP per season to include in features
MIN_PA_STAGE = 50         # Minimum PA per dev stage to build a feature row
MIN_IP_STAGE = 20.0       # Minimum IP per dev stage to build a feature row

# --- Outcome thresholds ---
MLBER_WAR_THRESHOLD = 2.0
MLBER_PA_THRESHOLD = 500
MLBER_IP_THRESHOLD = 200
RUNS_PER_WIN = 10.0       # Approximate runs per win for WAR proxy
