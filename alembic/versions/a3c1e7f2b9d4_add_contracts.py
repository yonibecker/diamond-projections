"""add contracts table (Phase 3: contract ingest + surplus value)

Revision ID: a3c1e7f2b9d4
Revises: a1c3e5f7b9d2
Create Date: 2026-11-12
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "a3c1e7f2b9d4"
down_revision: Union[str, Sequence[str], None] = "a1c3e5f7b9d2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # The baseline migration runs Base.metadata.create_all, which on a
    # fresh DB already creates this table. Skip if present so both
    # fresh and existing (stamped) DBs upgrade cleanly.
    if sa.inspect(op.get_bind()).has_table("contracts"):
        return
    op.create_table(
        "contracts",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("player_id", sa.Integer, sa.ForeignKey("players.id"), nullable=True),
        sa.Column("mlb_id", sa.Integer, nullable=False),
        sa.Column("season", sa.Integer, nullable=False),
        sa.Column("team", sa.String),
        sa.Column("fg_contract_id", sa.Integer),
        sa.Column("contract_type", sa.String),
        sa.Column("raw_type", sa.String),
        sa.Column("status", sa.String, nullable=False),
        sa.Column("salary", sa.Float),
        sa.Column("salary_source", sa.String),
        sa.Column("is_guaranteed", sa.Boolean),
        sa.Column("option_type", sa.String),
        sa.Column("option_buyout", sa.Float),
        sa.Column("arb_year", sa.Integer),
        sa.Column("is_estimate", sa.Boolean),
        sa.Column("service_time_raw", sa.String),
        sa.Column("service_years", sa.Float),
        sa.Column("source", sa.String),
        sa.Column("as_of", sa.Date),
        sa.Column("created_at", sa.DateTime),
        sa.UniqueConstraint("mlb_id", "season", "fg_contract_id",
                            name="uq_contract_player_season"),
    )
    op.create_index("ix_contracts_player_id", "contracts", ["player_id"])
    op.create_index("ix_contracts_mlb_id", "contracts", ["mlb_id"])


def downgrade() -> None:
    op.drop_index("ix_contracts_mlb_id", table_name="contracts")
    op.drop_index("ix_contracts_player_id", table_name="contracts")
    op.drop_table("contracts")
