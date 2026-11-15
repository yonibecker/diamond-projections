"""transactions: MLB StatsAPI roster moves

Revision ID: e4a6c8d0f2b5
Revises: d2f4a6c8e0b3
Create Date: 2026-11-15
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "e4a6c8d0f2b5"
down_revision: Union[str, Sequence[str], None] = "d2f4a6c8e0b3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if sa.inspect(op.get_bind()).has_table("transactions"):
        return
    op.create_table(
        "transactions",
        # One multi-player trade is one transaction id.
        sa.Column("tx_id", sa.Integer, primary_key=True, autoincrement=False),
        sa.Column("mlbam_id", sa.Integer, primary_key=True, autoincrement=False),
        sa.Column("date", sa.Date, nullable=False),
        sa.Column("effective_date", sa.Date),
        sa.Column("type_code", sa.String, nullable=False),
        sa.Column("type_desc", sa.String),
        sa.Column("from_team_id", sa.Integer),
        sa.Column("to_team_id", sa.Integer),
        sa.Column("from_org", sa.String),
        sa.Column("to_org", sa.String),
        sa.Column("description", sa.Text),
        sa.Column("created_at", sa.DateTime),
    )
    op.create_index("ix_transactions_person_date", "transactions", ["mlbam_id", "date"])


def downgrade() -> None:
    op.drop_index("ix_transactions_person_date", table_name="transactions")
    op.drop_table("transactions")
