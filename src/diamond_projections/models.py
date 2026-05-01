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
    international_seasons = relationship(
        "InternationalSeason", back_populates="player", cascade="all, delete-orphan"
    )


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
    fv = Column(Integer)  # Future Value (20-80 scale)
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


class InternationalSeason(Base):
    __tablename__ = "international_seasons"

    id = Column(Integer, primary_key=True, autoincrement=True)
    player_id = Column(Integer, ForeignKey("players.id"), nullable=False, index=True)
    year = Column(Integer, nullable=False)
    league_code = Column(String, nullable=False)
    team = Column(String)
    age = Column(Integer)
    position = Column(String)
    games = Column(Integer)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    player = relationship("Player", back_populates="international_seasons")
    batting = relationship(
        "InternationalBattingStats", back_populates="season", uselist=False
    )
    pitching = relationship(
        "InternationalPitchingStats", back_populates="season", uselist=False
    )


class InternationalBattingStats(Base):
    __tablename__ = "international_batting_stats"

    id = Column(Integer, primary_key=True, autoincrement=True)
    international_season_id = Column(
        Integer, ForeignKey("international_seasons.id"), unique=True, nullable=False
    )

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

    season = relationship("InternationalSeason", back_populates="batting")


class InternationalPitchingStats(Base):
    __tablename__ = "international_pitching_stats"

    id = Column(Integer, primary_key=True, autoincrement=True)
    international_season_id = Column(
        Integer, ForeignKey("international_seasons.id"), unique=True, nullable=False
    )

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

    season = relationship("InternationalSeason", back_populates="pitching")


# ---------------------------------------------------------------------------
# Park factors lookup table
# ---------------------------------------------------------------------------


class ParkFactor(Base):
    __tablename__ = "park_factors"
    __table_args__ = (
        UniqueConstraint("team_name", "year", name="uq_park_factor_team_year"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    team_name = Column(String, nullable=False)
    year = Column(Integer, nullable=False)
    park_factor_batting = Column(Float, default=1.0)
    park_factor_pitching = Column(Float, default=1.0)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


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
