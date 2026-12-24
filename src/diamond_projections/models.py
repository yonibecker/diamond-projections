"""SQLAlchemy ORM models for Diamond Projections.

Tables:
  - players: biographical/draft info
  - seasons: per-year stint at a league/level
  - batting_stats: offensive stats per season
  - pitching_stats: pitching stats per season
  - mlb_outcomes: career MLB outcome labels for model training
  - milbe_factors: league equivalency conversion factors
  - player_milbe_stats: per-player MiLBe-translated stats
  - international_leagues: international league metadata
  - international_seasons: per-year stint in an international league
  - international_batting_stats: offensive stats per international season
  - international_pitching_stats: pitching stats per international season
  - park_factors: park factor adjustments by team and year
"""

from datetime import datetime

from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    pass


class Player(Base):
    __tablename__ = "players"

    id = Column(Integer, primary_key=True, autoincrement=True)
    mlb_id = Column(Integer, unique=True, nullable=False, index=True)
    name_first = Column(String, nullable=False)
    name_last = Column(String, nullable=False)
    name_full = Column(String, nullable=False)
    birth_date = Column(Date)
    height_inches = Column(Integer)
    weight_lbs = Column(Integer)
    bats = Column(String(1))  # R, L, S
    throws = Column(String(1))  # R, L
    draft_year = Column(Integer)
    draft_round = Column(Integer)
    draft_pick = Column(Integer)
    signing_bonus = Column(Integer)
    country = Column(String)
    primary_position = Column(String(2))

    # Computed/derived columns
    position_group = Column(String(2))  # C, MI, CI, OF, SP, RP
    is_pitcher = Column(Boolean)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    seasons = relationship("Season", back_populates="player", cascade="all, delete-orphan")
    mlb_outcome = relationship("MLBOutcome", back_populates="player", uselist=False)
    scouting_grades = relationship("ScoutingGrades", back_populates="player", uselist=False)


class Season(Base):
    __tablename__ = "seasons"
    __table_args__ = (
        UniqueConstraint(
            "player_id", "year", "team", "level", "stint_order",
            name="uq_season_stint",
        ),
        Index("idx_season_player_year", "player_id", "year"),
        Index("idx_season_level", "level"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    player_id = Column(Integer, ForeignKey("players.id"), nullable=False, index=True)
    year = Column(Integer, nullable=False)
    age = Column(Integer)
    league = Column(String)  # e.g. "South Atlantic League"
    level = Column(String)  # e.g. "A", "AA", "AAA", "MLB"
    team = Column(String)
    org = Column(String)  # parent MLB org
    position = Column(String)
    games = Column(Integer)
    stint_order = Column(Integer, default=1)
    data_source = Column(String)  # e.g. "mlb_stats_api", "manual", "college_scraper"

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    player = relationship("Player", back_populates="seasons")
    batting = relationship("BattingStats", back_populates="season", uselist=False)
    pitching = relationship("PitchingStats", back_populates="season", uselist=False)


class BattingStats(Base):
    __tablename__ = "batting_stats"
    __table_args__ = (
        Index("idx_batting_pa", "pa"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    season_id = Column(Integer, ForeignKey("seasons.id"), unique=True, nullable=False)

    pa = Column(Integer)
    ab = Column(Integer)
    hits = Column(Integer)
    doubles = Column(Integer)
    triples = Column(Integer)
    home_runs = Column(Integer)
    rbi = Column(Integer)
    walks = Column(Integer)
    strikeouts = Column(Integer)
    hbp = Column(Integer)
    sb = Column(Integer)
    cs = Column(Integer)
    avg = Column(Float)
    obp = Column(Float)
    slg = Column(Float)
    ops = Column(Float)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    season = relationship("Season", back_populates="batting")


class PitchingStats(Base):
    __tablename__ = "pitching_stats"
    __table_args__ = (
        Index("idx_pitching_ip", "ip"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    season_id = Column(Integer, ForeignKey("seasons.id"), unique=True, nullable=False)

    ip = Column(Float)
    hits_allowed = Column(Integer)
    runs = Column(Integer)
    earned_runs = Column(Integer)
    walks = Column(Integer)
    strikeouts = Column(Integer)
    home_runs_allowed = Column(Integer)
    games_pitched = Column(Integer)
    games_started = Column(Integer)
    saves = Column(Integer)
    era = Column(Float)
    whip = Column(Float)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    season = relationship("Season", back_populates="pitching")


class MiLBeFactor(Base):
    __tablename__ = "milbe_factors"

    id = Column(Integer, primary_key=True, autoincrement=True)
    level = Column(String, nullable=False)
    stat_type = Column(String, nullable=False)  # "batting" or "pitching"
    factor = Column(Float, nullable=False)  # multiplier to MLB scale
    n_transitions = Column(Integer)  # number of transition pairs used
    version = Column(String, default="v1")

    # Versioning and confidence interval fields
    computed_at = Column(DateTime)
    confidence_low = Column(Float)
    confidence_high = Column(Float)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    __table_args__ = (
        UniqueConstraint("level", "stat_type", "version", name="uq_milbe_factor"),
    )


class LeagueSeasonFactor(Base):
    """Per-league × per-season equivalency factor (the NHLe-style table).

    Meaning: `MiLBe_wOBA = raw_wOBA * factor`. MLB leagues (AL/NL) are pinned
    at 1.0 per year. Minor-league factors are typically < 1.0 because raw
    minor-league rates are inflated vs MLB.
    """
    __tablename__ = "league_season_factors"
    __table_args__ = (
        UniqueConstraint("league", "year", "stat_type", "version",
                         name="uq_league_season_factor"),
        Index("idx_lsf_league_year", "league", "year"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    league = Column(String, nullable=False)
    year = Column(Integer, nullable=False)
    stat_type = Column(String, nullable=False)  # "batting" or "pitching"
    level = Column(String)  # cached level for diagnostics
    factor = Column(Float, nullable=False)
    n_transitions = Column(Integer, default=0)
    n_players = Column(Integer, default=0)
    is_fallback = Column(Boolean, default=False)  # fell back to level-mean
    version = Column(String, default="v2")
    computed_at = Column(DateTime, default=datetime.utcnow)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class PlayerMiLBe(Base):
    __tablename__ = "player_milbe_stats"

    id = Column(Integer, primary_key=True, autoincrement=True)
    season_id = Column(Integer, ForeignKey("seasons.id"), nullable=False, index=True)
    player_id = Column(Integer, ForeignKey("players.id"), nullable=False, index=True)
    year = Column(Integer)
    level = Column(String)
    milbe_woba = Column(Float)
    milbe_fip = Column(Float)
    milbe_k_minus_bb = Column(Float)
    raw_woba = Column(Float)
    raw_fip = Column(Float)
    factor_applied = Column(Float)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class MLBOutcome(Base):
    __tablename__ = "mlb_outcomes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    player_id = Column(Integer, ForeignKey("players.id"), unique=True, nullable=False, index=True)

    career_pa = Column(Integer)
    career_ip = Column(Float)
    career_war = Column(Float)
    peak_season_war = Column(Float)
    is_mlber = Column(Boolean, default=False)  # 2+ fWAR & 500+ PA / 200+ IP
    is_star = Column(Boolean, default=False)  # top ~15% career fWAR/PA rate

    model_version = Column(String)
    computed_at = Column(DateTime)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    player = relationship("Player", back_populates="mlb_outcome")


class ScoutingGrades(Base):
    """FanGraphs prospect board scouting grades and evaluation data."""

    __tablename__ = "scouting_grades"

    id = Column(Integer, primary_key=True, autoincrement=True)
    player_id = Column(Integer, ForeignKey("players.id"), unique=True, nullable=False, index=True)
    fg_player_id = Column(String)
    fg_minor_master_id = Column(String)
    fv = Column(Integer)  # Future Value (20-80 scale, FG-sourced)
    # MLB Pipeline's Overall grade — second FV source. Stored
    # alongside FG's fv so disagreements between scouting houses
    # (De Paula-class cases where Pipeline rates higher than FG) are
    # visible to the model. NULL until pipeline_ingest writes it.
    pipeline_fv = Column(Integer)
    ovr_rank = Column(Integer)
    org_rank = Column(Integer)
    # Hitter tool grades (present / future, 20-80 scale)
    hit_present = Column(Integer)
    hit_future = Column(Integer)
    raw_present = Column(Integer)
    raw_future = Column(Integer)
    spd_present = Column(Integer)
    spd_future = Column(Integer)
    fld_present = Column(Integer)
    fld_future = Column(Integer)
    game_present = Column(Integer)
    game_future = Column(Integer)
    # Pitcher tool grades
    fb_grade = Column(Integer)
    cb_grade = Column(Integer)
    sl_grade = Column(Integer)
    ch_grade = Column(Integer)
    cmd_grade = Column(Integer)
    # Context
    school_type = Column(String)  # HS, College, J2
    variance = Column(String)  # Low, Medium, High
    signed_bonus = Column(Integer)
    data_source = Column(String, default="fangraphs")

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    player = relationship("Player", back_populates="scouting_grades")


# ---------------------------------------------------------------------------
# International league support tables
# ---------------------------------------------------------------------------


class InternationalLeague(Base):
    __tablename__ = "international_leagues"

    id = Column(Integer, primary_key=True, autoincrement=True)
    league_code = Column(String, unique=True, nullable=False)  # e.g. "NPB", "KBO"
    league_name = Column(String, nullable=False)
    country = Column(String)
    level_equiv = Column(String)  # approximate MiLB equivalent, e.g. "AAA", "AA"
    default_milbe_factor = Column(Float)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


# ``ParkFactor`` ORM model and the empty ``park_factors`` table were
# removed 2026-05-13. The runtime ``park_factor()`` helper in
# ``park_factors.py`` reads from hardcoded MLB / MiLB dicts, so the DB
# table never had a real role. Schema-without-purpose was confusing
# every time we did a sparsity scan.


class StatcastBatting(Base):
    """Statcast offensive metrics per (player, year).

    Populated by a future Baseball Savant ingestion (pybaseball / CSV
    download). Only AAA and MLB have Statcast; minor-league data below
    AAA is blank.
    """

    __tablename__ = "statcast_batting"
    __table_args__ = (
        UniqueConstraint("player_id", "year", name="uq_statcast_bat_player_year"),
        Index("ix_statcast_bat_player", "player_id"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    player_id = Column(Integer, ForeignKey("players.id"), nullable=False)
    year = Column(Integer, nullable=False)

    # Batted ball profile
    avg_ev = Column(Float)            # Average exit velocity (mph)
    max_ev = Column(Float)            # Peak EV
    hard_hit_pct = Column(Float)      # % batted balls 95+ mph
    barrel_pct = Column(Float)        # % barrels
    avg_la = Column(Float)            # Average launch angle
    sweet_spot_pct = Column(Float)    # % in 8–32° launch angle

    # Expected stats
    xwoba = Column(Float)
    xba = Column(Float)
    xslg = Column(Float)

    # Running
    sprint_speed = Column(Float)      # ft/sec

    source = Column(String)           # "baseball_savant_2025" etc
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class StatcastPitching(Base):
    """Statcast pitching metrics per (player, year).

    Stuff+ and related pitch-level metrics land here once ingested.
    """

    __tablename__ = "statcast_pitching"
    __table_args__ = (
        UniqueConstraint("player_id", "year", name="uq_statcast_pit_player_year"),
        Index("ix_statcast_pit_player", "player_id"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    player_id = Column(Integer, ForeignKey("players.id"), nullable=False)
    year = Column(Integer, nullable=False)

    avg_fb_velo = Column(Float)        # Average fastball velo (mph)
    max_fb_velo = Column(Float)
    avg_fb_spin = Column(Float)        # Fastball spin rate
    avg_breaking_spin = Column(Float)  # Breaking ball spin

    # Synthetic pitch-quality marks
    stuff_plus = Column(Float)         # 100 = league avg
    command_plus = Column(Float)       # 100 = league avg

    # Expected stats
    xera = Column(Float)
    xwoba_allowed = Column(Float)

    source = Column(String)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class PlayerInjury(Base):
    """Injury events / DL/IL stints per player.

    Populated manually or via a future scraper — free structured injury
    data is limited. Used to flag comps whose careers were cut short
    by injury so the projection can differentiate "busted" from
    "would-have-been-starter, injured".
    """

    __tablename__ = "player_injuries"
    __table_args__ = (
        Index("ix_injuries_player_id", "player_id"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    player_id = Column(Integer, ForeignKey("players.id"), nullable=False)
    year = Column(Integer)
    injury_type = Column(String)       # e.g. "TJ", "shoulder", "knee"
    severity = Column(String)          # "minor", "season-ending", "career-ending"
    days_missed = Column(Integer)
    notes = Column(String)
    source = Column(String)            # where the injury data came from

    created_at = Column(DateTime, default=datetime.utcnow)


class Contract(Base):
    """Per-(player, season) contract / control row (Phase 3, 2026-11-12).

    Snapshot of FanGraphs RosterResource payroll pages; see
    ``contract_ingest`` for source notes. ``status`` uses the
    normalized vocabulary in ``value.CONTRACT_STATUSES``. ``raw_type``
    keeps FG's original label. ``salary`` is NULL for an arb season
    with no known figure (modeled at valuation time) and for
    free-agent seasons. ``salary_source`` says where a salary came
    from: contract / fg_arb_projection / modeled_league_min.
    """

    __tablename__ = "contracts"
    __table_args__ = (
        UniqueConstraint("mlb_id", "season", "fg_contract_id",
                         name="uq_contract_player_season"),
        Index("ix_contracts_player_id", "player_id"),
        Index("ix_contracts_mlb_id", "mlb_id"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    player_id = Column(Integer, ForeignKey("players.id"), nullable=True)
    mlb_id = Column(Integer, nullable=False)
    season = Column(Integer, nullable=False)
    team = Column(String)
    fg_contract_id = Column(Integer)
    contract_type = Column(String)      # Free Agent / Extension / Arbitration / Pre-Arbitration
    raw_type = Column(String)           # FG per-season Type, e.g. "ARB 2", "CLUB OPTION"
    status = Column(String, nullable=False)
    salary = Column(Float)
    salary_source = Column(String)
    is_guaranteed = Column(Boolean, default=False)
    option_type = Column(String)        # club / player / mutual / vesting
    option_buyout = Column(Float)
    arb_year = Column(Integer)
    is_estimate = Column(Boolean, default=False)
    service_time_raw = Column(String)   # "Y.DDD" as published
    service_years = Column(Float)       # Y + DDD/172
    # Deferred money (2026-11-15). ``cbt_hit`` is FG's TotalCBTHit: the
    # season's luxury-tax charge, which prices deferrals at present value
    # (Ohtani: $70M nominal, $46.1M CBT). ``deferral_note`` is FG's long
    # payroll note when the deal defers money, else null.
    cbt_hit = Column(Float)
    deferral_note = Column(String)
    # FG's incentive terms (2026-12-07), one line; not valued in surplus.
    incentive_note = Column(String)
    source = Column(String)
    as_of = Column(Date)

    created_at = Column(DateTime, default=datetime.utcnow)


class Transaction(Base):
    """MLB StatsAPI ``/transactions`` rows (2026-11-15): offseason signings,
    trades, claims, releases, retirements. ``to_org`` / ``from_org`` are the
    parent MLB club's abbreviation (null for unaffiliated teams, e.g. winter
    leagues). Keyed on (StatsAPI transaction id, player): one multi-player
    trade is one transaction id."""

    __tablename__ = "transactions"
    __table_args__ = (Index("ix_transactions_person_date", "mlbam_id", "date"),)

    tx_id = Column(Integer, primary_key=True, autoincrement=False)
    mlbam_id = Column(Integer, primary_key=True, autoincrement=False)
    date = Column(Date, nullable=False)
    effective_date = Column(Date)
    type_code = Column(String, nullable=False)
    type_desc = Column(String)
    from_team_id = Column(Integer)
    to_team_id = Column(Integer)
    from_org = Column(String)
    to_org = Column(String)
    description = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)


# ---------------------------------------------------------------------------
# MLB comp model inputs (front-office rebuild, Phase 1)
#
# These tables are keyed on FanGraphs' ``fg_id`` (always present) with the
# MLBAM id alongside (``mlbam_id``, present for nearly every row). They are
# deliberately NOT foreign-keyed to ``players``: the MLB pool reaches back to
# 1995 debuts (and the ingest to 1985 for debut detection), and most of those
# players never had a MiLB row in ``players``.
# ---------------------------------------------------------------------------


class FGBattingSeason(Base):
    """FanGraphs MLB batting line per (player, season, all teams combined)."""

    __tablename__ = "fg_batting_seasons"
    __table_args__ = (
        UniqueConstraint("fg_id", "year", name="uq_fg_bat_player_year"),
        Index("ix_fg_bat_mlbam", "mlbam_id"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    fg_id = Column(Integer, nullable=False)
    mlbam_id = Column(Integer)
    year = Column(Integer, nullable=False)
    name = Column(String)
    team = Column(String)
    age = Column(Float)            # FanGraphs season age (as of June 30)
    position = Column(String)      # FG position string, e.g. "SS", "2B/SS", "P"
    g = Column(Integer)
    pa = Column(Integer)
    war = Column(Float)            # fWAR
    wrc_plus = Column(Float)
    woba = Column(Float)
    k_pct = Column(Float)          # fraction, 0-1
    bb_pct = Column(Float)
    iso = Column(Float)
    babip = Column(Float)
    batting_runs = Column(Float)   # FG "Batting" (wRAA park/league adjusted)
    baserunning_runs = Column(Float)
    fielding_runs = Column(Float)  # FG "Fielding": TZ <2002, UZR 2002+, OAA-era blend later
    positional_runs = Column(Float)
    framing_runs = Column(Float)   # FG "CFraming" (catchers, 2008+)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class FGPitchingSeason(Base):
    """FanGraphs MLB pitching line per (player, season, all teams combined)."""

    __tablename__ = "fg_pitching_seasons"
    __table_args__ = (
        UniqueConstraint("fg_id", "year", name="uq_fg_pit_player_year"),
        Index("ix_fg_pit_mlbam", "mlbam_id"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    fg_id = Column(Integer, nullable=False)
    mlbam_id = Column(Integer)
    year = Column(Integer, nullable=False)
    name = Column(String)
    team = Column(String)
    age = Column(Float)
    g = Column(Integer)
    gs = Column(Integer)
    ip = Column(Float)             # true innings (253.2 -> 253.667)
    tbf = Column(Integer)
    war = Column(Float)            # fWAR (FIP-based)
    fip = Column(Float)
    fip_minus = Column(Float)
    era = Column(Float)
    k_pct = Column(Float)
    bb_pct = Column(Float)
    hr9 = Column(Float)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class SavantOAA(Base):
    """Baseball Savant Outs Above Average per (fielder, season). 2016+."""

    __tablename__ = "savant_oaa"
    __table_args__ = (
        UniqueConstraint("mlbam_id", "year", name="uq_oaa_player_year"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    mlbam_id = Column(Integer, nullable=False)
    year = Column(Integer, nullable=False)
    name = Column(String)
    position = Column(String)      # Savant primary_pos_formatted
    oaa = Column(Float)
    fielding_runs_prevented = Column(Float)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


# ---------------------------------------------------------------------------
# Projection snapshots (front-office rebuild: Phase 2 writes, Phase 4 serves)
#
# One snapshot = one full ranking run. The API (web/API_CONTRACT.md) reads
# only these tables, so the model pipeline and the server stay decoupled.
# ``player_key`` is the contract's opaque, snapshot-stable ``id``.
# ---------------------------------------------------------------------------


class ProjectionSnapshot(Base):
    __tablename__ = "projection_snapshots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_version = Column(String, nullable=False)
    as_of_date = Column(Date, nullable=False)
    generated_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    is_current = Column(Boolean, nullable=False, default=False)
    meta_json = Column(Text, nullable=False)  # GET /meta minus volatile fields


class PlayerProjection(Base):
    """One ranked player in a snapshot.

    Filter / sort columns are denormalized; ``detail_json`` is the full
    ``PlayerDetail`` body (RankingRow fields included) as served.
    """

    __tablename__ = "player_projections"
    __table_args__ = (
        UniqueConstraint("snapshot_id", "player_key", name="uq_projection_snapshot_player"),
        Index("ix_projection_snapshot_roc", "snapshot_id", "roc_p50"),
        Index("ix_projection_snapshot_roc_mean", "snapshot_id", "roc_mean"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    snapshot_id = Column(Integer, ForeignKey("projection_snapshots.id"), nullable=False)
    player_key = Column(String, nullable=False)
    player_id = Column(Integer, ForeignKey("players.id"), nullable=True)
    mlbam_id = Column(Integer)
    name = Column(String, nullable=False)
    name_search = Column(String, nullable=False)  # lowercased, accents stripped
    position = Column(String, nullable=False)
    player_type = Column(String, nullable=False)  # hitter / pitcher
    age = Column(Float, nullable=False)
    org = Column(String)  # null = free agent
    level = Column(String, nullable=False)
    status = Column(String, nullable=False)
    contract_status = Column(String, nullable=False)
    service_decimal = Column(Float, nullable=False)
    roc_p10 = Column(Float, nullable=False)
    roc_p50 = Column(Float, nullable=False)
    roc_p90 = Column(Float, nullable=False)
    war3_p10 = Column(Float, nullable=False)
    war3_p50 = Column(Float, nullable=False)
    war3_p90 = Column(Float, nullable=False)
    surplus_p10 = Column(Float, nullable=False)
    surplus_p50 = Column(Float, nullable=False)
    surplus_p90 = Column(Float, nullable=False)
    # Means (expected value): the ranking and sort metric since 2026-11-13.
    # Null only in snapshots written before then.
    roc_mean = Column(Float)
    war3_mean = Column(Float)
    surplus_mean = Column(Float)
    rank_roc = Column(Integer, nullable=False)
    rank_war3 = Column(Integer, nullable=False)
    rank_surplus = Column(Integer, nullable=False)
    # Rank change vs the previous snapshot per sort key; null = new player.
    rank_delta_roc = Column(Integer)
    rank_delta_war3 = Column(Integer)
    rank_delta_surplus = Column(Integer)
    model_source = Column(String, nullable=False)  # prospect / mlb / blend
    mlb_model_weight = Column(Float, nullable=False)
    comps_k = Column(Integer, nullable=False)
    detail_json = Column(Text, nullable=False)


class PlayerProjectionHistory(Base):
    """A player's headline numbers at each snapshot where they moved.

    Unlike the snapshot tables, rows survive snapshot pruning, so the detail
    panel can show how a projection changed over months. ``build-snapshot``
    writes a row only when a player is new, the model version changed, or a
    mean moved (0.1 WAR / $0.5M): daily snapshots would otherwise add ~13k
    rows a day. No FK to ``projection_snapshots`` (those rows get pruned).
    """

    __tablename__ = "player_projection_history"
    __table_args__ = (Index("ix_history_player", "player_key", "snapshot_id"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    snapshot_id = Column(Integer, nullable=False)
    player_key = Column(String, nullable=False)
    as_of_date = Column(Date, nullable=False)
    model_version = Column(String, nullable=False)
    roc_mean = Column(Float, nullable=False)
    war3_mean = Column(Float, nullable=False)
    surplus_mean = Column(Float, nullable=False)
    rank_roc = Column(Integer, nullable=False)
    rank_war3 = Column(Integer, nullable=False)
    rank_surplus = Column(Integer, nullable=False)
    org = Column(String)
    contract_status = Column(String, nullable=False)


class PlayerTrajectoryPoint(Base):
    __tablename__ = "player_trajectory_points"
    __table_args__ = (
        Index("ix_trajectory_snapshot_player", "snapshot_id", "player_key"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    snapshot_id = Column(Integer, ForeignKey("projection_snapshots.id"), nullable=False)
    player_key = Column(String, nullable=False)
    kind = Column(String, nullable=False)  # past / projected
    season = Column(Integer, nullable=False)
    age = Column(Integer, nullable=False)
    war = Column(Float)  # past only
    pa = Column(Integer)
    ip = Column(Float)
    p10 = Column(Float)  # projected only
    p50 = Column(Float)
    p90 = Column(Float)
    mean = Column(Float)  # projected only; null in snapshots before 2026-11-13
    p_active = Column(Float)


class PlayerComp(Base):
    __tablename__ = "player_comps"
    __table_args__ = (
        Index("ix_comps_snapshot_player", "snapshot_id", "player_key"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    snapshot_id = Column(Integer, ForeignKey("projection_snapshots.id"), nullable=False)
    player_key = Column(String, nullable=False)
    rank = Column(Integer, nullable=False)  # 1 = most similar
    comp_key = Column(String, nullable=False)
    name = Column(String, nullable=False)
    debut_season = Column(Integer)
    final_season = Column(Integer)
    match_age = Column(Integer)
    match_season = Column(Integer)
    outcome_war = Column(Float, nullable=False)
    outcome_censored = Column(Boolean, nullable=False)
    similarity = Column(Float, nullable=False)
    weight = Column(Float, nullable=False)


class PlayerStatLines(Base):
    """Career stat lines per ranked player (``player_stats.build``), as the
    JSON the API serves. Replaced whole by each current snapshot."""

    __tablename__ = "player_stat_lines"

    player_key = Column(String, primary_key=True)
    stats_json = Column(Text, nullable=False)


class Roster40Man(Base):
    """Current 40-man rosters from MLB StatsAPI (2026-12-07), replaced whole
    at each ``ingest-transactions``. Drives the options block and the team
    page's 40-man count."""

    __tablename__ = "roster_40man"

    mlbam_id = Column(Integer, primary_key=True, autoincrement=False)
    org = Column(String, nullable=False)
    status_code = Column(String)  # "A" active, "D60" 60-day IL, ...
    position = Column(String)
    as_of = Column(Date, nullable=False)


class MLBStandings(Base):
    """Current MLB records from StatsAPI (2026-12-24), replaced whole by
    ``ingest-standings``. Says how much of the season is left and feeds the
    in-season projected standings."""

    __tablename__ = "mlb_standings"

    org = Column(String, primary_key=True)
    season = Column(Integer, nullable=False)
    wins = Column(Integer, nullable=False)
    losses = Column(Integer, nullable=False)
    as_of = Column(Date, nullable=False)
