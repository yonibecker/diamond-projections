"""projection snapshot tables (Phase 2 writes, Phase 4 serves)

Revision ID: b7e2d4c6a8f1
Revises: a3c1e7f2b9d4
Create Date: 2026-11-12
"""
from typing import Sequence, Union

from alembic import op

from diamond_projections.models import (
    PlayerComp,
    PlayerProjection,
    PlayerTrajectoryPoint,
    ProjectionSnapshot,
)


revision: str = "b7e2d4c6a8f1"
down_revision: Union[str, Sequence[str], None] = "a3c1e7f2b9d4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_TABLES = [ProjectionSnapshot.__table__, PlayerProjection.__table__,
           PlayerTrajectoryPoint.__table__, PlayerComp.__table__]


def upgrade() -> None:
    # checkfirst: the baseline's create_all already makes these on a fresh DB.
    for t in _TABLES:
        t.create(op.get_bind(), checkfirst=True)


def downgrade() -> None:
    for t in reversed(_TABLES):
        t.drop(op.get_bind(), checkfirst=True)
