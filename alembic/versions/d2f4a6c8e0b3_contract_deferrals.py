"""contracts: deferred money (CBT hit + deferral note)

Revision ID: d2f4a6c8e0b3
Revises: c5d8e2a4f6b1
Create Date: 2026-11-15
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "d2f4a6c8e0b3"
down_revision: Union[str, Sequence[str], None] = "c5d8e2a4f6b1"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    have = {c["name"] for c in sa.inspect(op.get_bind()).get_columns("contracts")}
    with op.batch_alter_table("contracts") as b:
        if "cbt_hit" not in have:
            b.add_column(sa.Column("cbt_hit", sa.Float, nullable=True))
        if "deferral_note" not in have:
            b.add_column(sa.Column("deferral_note", sa.String, nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("contracts") as b:
        b.drop_column("deferral_note")
        b.drop_column("cbt_hit")
