"""mlb_standings: current records, for in-season projections

Revision ID: c0e2a4b6d8f1
Revises: b9d1f3a5c7e0
Create Date: 2026-12-24
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "c0e2a4b6d8f1"
down_revision: Union[str, Sequence[str], None] = "b9d1f3a5c7e0"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if sa.inspect(op.get_bind()).has_table("mlb_standings"):
        return
    op.create_table(
        "mlb_standings",
        sa.Column("org", sa.String, primary_key=True),
        sa.Column("season", sa.Integer, nullable=False),
        sa.Column("wins", sa.Integer, nullable=False),
        sa.Column("losses", sa.Integer, nullable=False),
        sa.Column("as_of", sa.Date, nullable=False),
    )


def downgrade() -> None:
    op.drop_table("mlb_standings")
