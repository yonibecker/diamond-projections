"""baseline — create the entire schema.

Tier 7 #19 fix (shipped 2026-05-06). The original baseline was a
no-op because the project relies on ``Base.metadata.create_all`` at
process start to bring up a fresh DB. That's fine for local dev but
breaks any future ``alembic upgrade head`` against an empty database
— the migration head would think the schema exists when it doesn't.

This rewritten baseline calls ``Base.metadata.create_all`` (and
drop_all on downgrade) so a fresh deploy ``alembic upgrade head``
produces the same schema the runtime expects, and subsequent
migrations have a real anchor to chain off of.

Anyone running on an already-populated DB should:
    alembic stamp head

…to mark the existing schema as already-at-baseline without
re-running the create.

Revision ID: 0d2b81f7d58b
Revises:
Create Date: 2026-04-30
"""
from typing import Sequence, Union

from alembic import op


revision: str = "0d2b81f7d58b"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create every table from ``diamond_projections.models.Base``.

    ``checkfirst=True`` (the default for SQLAlchemy ``create_all``)
    means existing tables are skipped instead of raising
    ``OperationalError: table X already exists`` on populated DBs.
    Combined with ``alembic stamp head`` for an existing DB, this
    upgrade is safely idempotent.
    """
    from diamond_projections.models import Base
    Base.metadata.create_all(op.get_bind(), checkfirst=True)


def downgrade() -> None:
    """Drop everything created by ``upgrade``. Destructive — only run
    against a throwaway schema; the project ships with ~280K Season
    rows + ~50K Player rows that take meaningful time to re-ingest.
    """
    from diamond_projections.models import Base
    Base.metadata.drop_all(op.get_bind())
