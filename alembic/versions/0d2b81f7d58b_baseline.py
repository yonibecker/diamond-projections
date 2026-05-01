"""baseline — stamp existing schema as the migration starting point.

This migration is a no-op; the existing data/diamond.db is already at
the schema described by ``diamond_projections.models.Base.metadata`` via
``Base.metadata.create_all`` at process start. We use Alembic from this
point onward to describe future schema changes; the no-op upgrade lets
``alembic upgrade head`` run cleanly against any fresh DB.

Anyone running on an already-populated DB should instead stamp:
    alembic stamp head

Revision ID: 0d2b81f7d58b
Revises:
Create Date: 2026-04-30
"""
from typing import Sequence, Union


revision: str = "0d2b81f7d58b"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """No-op — schema is created by Base.metadata.create_all()."""


def downgrade() -> None:
    """No-op — there is no prior schema to revert to."""
