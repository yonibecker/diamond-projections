"""mlb comp inputs — fg_batting_seasons, fg_pitching_seasons, savant_oaa.

Front-office rebuild Phase 1. Additive only.

Revision ID: a1c3e5f7b9d2
Revises: 0d2b81f7d58b
Create Date: 2026-11-12
"""
from typing import Sequence, Union

from alembic import op

revision: str = "a1c3e5f7b9d2"
down_revision: Union[str, Sequence[str], None] = "0d2b81f7d58b"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_TABLES = ("fg_batting_seasons", "fg_pitching_seasons", "savant_oaa")


def upgrade() -> None:
    from diamond_projections.models import Base
    tables = [Base.metadata.tables[t] for t in _TABLES]
    Base.metadata.create_all(op.get_bind(), tables=tables, checkfirst=True)


def downgrade() -> None:
    for t in _TABLES:
        op.drop_table(t)
