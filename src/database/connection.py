'''
Database connection setup using SQLAlchemy.
'''

import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from loguru import logger


def get_database_url() -> str:
    # Resolve the database URL from env variables
    url = os.getenv('DATABASE_URL')
    if url:
        return url
    
    # Build from individual components
    user = os.getenv('POSTGRES_USER', 'jobanalyzer')
    password = os.getenv('POSTGRES_PASSWORD', 'changeme')
    host = os.getenv('POSTGRES_HOST', 'localhost')
    port = os.getenv('POSTGRES_PORT', '5432')
    db = os.getenv('POSTGRES_DB', 'job_listings')
    return f'postgresql://{user}:{password}@{host}:{port}/{db}'


def get_engine(echo: bool = False):
    # Create a SQLAlchemy engine
    url = get_database_url()
    logger.info(f'Connecting to database at {url.split("@")[1] if "@" in url else url}')
    return create_engine(url, echo=echo, pool_pre_ping=True)


def get_session_factory(engine=None) -> sessionmaker:
    # Create a session factory bound to the engine
    if engine is None:
        engine = get_engine()
    return sessionmaker(bind=engine, expire_on_commit=False)


def get_session(engine=None) -> Session:
    # Get a new database session
    factory = get_session_factory(engine)
    return factory()
