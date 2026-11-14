"""projection means: rank and sort by expected value

Revision ID: c5d8e2a4f6b1
Revises: b7e2d4c6a8f1
Create Date: 2026-11-13
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "c5d8e2a4f6b1"
down_revision: Union[str, Sequence[str], None] = "b7e2d4c6a8f1"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

COLS = ("roc_mean", "war3_mean", "surplus_mean")


def upgrade() -> None:
    # The baseline migration's create_all already makes these on a fresh DB.
    have = {c["name"] for c in sa.inspect(op.get_bind()).get_columns("player_projections")}
    with op.batch_alter_table("player_projections") as b:
        for c in COLS:
            if c not in have:
                b.add_column(sa.Column(c, sa.Float, nullable=True))
    have_pt = {c["name"] for c in sa.inspect(op.get_bind()).get_columns("player_trajectory_points")}
    if "mean" not in have_pt:
        with op.batch_alter_table("player_trajectory_points") as b:
            b.add_column(sa.Column("mean", sa.Float, nullable=True))
    idx = {i["name"] for i in sa.inspect(op.get_bind()).get_indexes("player_projections")}
    if "ix_projection_snapshot_roc_mean" not in idx:
        op.create_index("ix_projection_snapshot_roc_mean", "player_projections",
                        ["snapshot_id", "roc_mean"])


def downgrade() -> None:
    op.drop_index("ix_projection_snapshot_roc_mean", table_name="player_projections")
    with op.batch_alter_table("player_trajectory_points") as b:
        b.drop_column("mean")
    with op.batch_alter_table("player_projections") as b:
        for c in COLS:
            b.drop_column(c)
