"""projection history: headline numbers per player across snapshots

Revision ID: f6b8d0e2a4c7
Revises: e4a6c8d0f2b5
Create Date: 2026-11-15
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "f6b8d0e2a4c7"
down_revision: Union[str, Sequence[str], None] = "e4a6c8d0f2b5"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    if "player_projection_history" not in sa.inspect(bind).get_table_names():
        op.create_table(
            "player_projection_history",
            sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
            sa.Column("snapshot_id", sa.Integer, nullable=False),
            sa.Column("player_key", sa.String, nullable=False),
            sa.Column("as_of_date", sa.Date, nullable=False),
            sa.Column("model_version", sa.String, nullable=False),
            sa.Column("roc_mean", sa.Float, nullable=False),
            sa.Column("war3_mean", sa.Float, nullable=False),
            sa.Column("surplus_mean", sa.Float, nullable=False),
            sa.Column("rank_roc", sa.Integer, nullable=False),
            sa.Column("rank_war3", sa.Integer, nullable=False),
            sa.Column("rank_surplus", sa.Integer, nullable=False),
            sa.Column("org", sa.String),
            sa.Column("contract_status", sa.String, nullable=False),
        )
        op.create_index("ix_history_player", "player_projection_history",
                        ["player_key", "snapshot_id"])
    # Backfill from the snapshots still in the DB (pruning keeps the last
    # two), oldest first. Snapshots without means (before 2026-11-13) are skipped.
    bind.execute(sa.text(
        "insert into player_projection_history (snapshot_id, player_key, as_of_date, "
        "model_version, roc_mean, war3_mean, surplus_mean, rank_roc, rank_war3, rank_surplus, "
        "org, contract_status) "
        "select p.snapshot_id, p.player_key, s.as_of_date, s.model_version, p.roc_mean, "
        "p.war3_mean, p.surplus_mean, p.rank_roc, p.rank_war3, p.rank_surplus, p.org, "
        "p.contract_status from player_projections p "
        "join projection_snapshots s on s.id = p.snapshot_id "
        "where p.roc_mean is not null "
        "and not exists (select 1 from player_projection_history h "
        "                where h.snapshot_id = p.snapshot_id) "
        "order by p.snapshot_id, p.id"))


def downgrade() -> None:
    op.drop_index("ix_history_player", table_name="player_projection_history")
    op.drop_table("player_projection_history")
