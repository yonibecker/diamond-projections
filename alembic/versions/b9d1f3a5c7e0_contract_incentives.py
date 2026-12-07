"""contracts: incentive note

Revision ID: b9d1f3a5c7e0
Revises: a8c0e2f4b6d9
Create Date: 2026-12-07
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "b9d1f3a5c7e0"
down_revision: Union[str, Sequence[str], None] = "a8c0e2f4b6d9"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    have = {c["name"] for c in sa.inspect(op.get_bind()).get_columns("contracts")}
    if "incentive_note" not in have:
        with op.batch_alter_table("contracts") as b:
            b.add_column(sa.Column("incentive_note", sa.String, nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("contracts") as b:
        b.drop_column("incentive_note")
