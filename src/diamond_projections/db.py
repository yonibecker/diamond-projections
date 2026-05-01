"""Database engine and session factory."""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from diamond_projections.config import DATABASE_URL

if not DATABASE_URL:
    raise ValueError(
        "DATABASE_URL is not set or is empty. "
        "Please configure it in your environment or .env file."
    )

engine = create_engine(
    DATABASE_URL,
    echo=False,
    pool_size=20,
    max_overflow=10,
    pool_pre_ping=True,
)
Session = sessionmaker(bind=engine)
