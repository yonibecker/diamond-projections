"""roster_40man: current 40-man rosters

Revision ID: a8c0e2f4b6d9
Revises: f6b8d0e2a4c7
Create Date: 2026-12-07
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "a8c0e2f4b6d9"
down_revision: Union[str, Sequence[str], None] = "f6b8d0e2a4c7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if sa.inspect(op.get_bind()).has_table("roster_40man"):
        return
    op.create_table(
        "roster_40man",
        sa.Column("mlbam_id", sa.Integer, primary_key=True, autoincrement=False),
        sa.Column("org", sa.String, nullable=False),
        sa.Column("status_code", sa.String),
        sa.Column("position", sa.String),
        sa.Column("as_of", sa.Date, nullable=False),
    )


def downgrade() -> None:
    op.drop_table("roster_40man")
