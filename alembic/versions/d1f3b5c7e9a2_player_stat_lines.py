"""player_stat_lines: career stats for the player page

Revision ID: d1f3b5c7e9a2
Revises: c0e2a4b6d8f1
Create Date: 2026-12-24
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "d1f3b5c7e9a2"
down_revision: Union[str, Sequence[str], None] = "c0e2a4b6d8f1"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if sa.inspect(op.get_bind()).has_table("player_stat_lines"):
        return
    op.create_table(
        "player_stat_lines",
        sa.Column("player_key", sa.String, primary_key=True),
        sa.Column("stats_json", sa.Text, nullable=False),
    )


def downgrade() -> None:
    op.drop_table("player_stat_lines")
