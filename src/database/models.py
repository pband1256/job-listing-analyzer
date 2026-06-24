'''
SQLAlchemy ORM models mirroring the PostgreSQL schema
'''

from datetime import datetime, timezone
from sqlalchemy import (
    Column, Integer, String, Numeric, Text, Date,
    DateTime, ForeignKey, JSON, ARRAY, CheckConstraint,
)
from sqlalchemy.orm import relationship, DeclarativeBase


class Base(DeclarativeBase):
    pass


class ListingModel(Base):
    # ORM model for the listings table
    __tablename__ = 'listings'

    id = Column(Integer, primary_key=True, autoincrement=True)
    url = Column(Text, unique=True, nullable=False)
    job_id = Column(String(100))
    title = Column(String(255), nullable=False)
    company = Column(String(255), nullable=False)
    salary_min = Column(Numeric)
    salary_max = Column(Numeric)
    location = Column(Text)
    work_mode = Column(
        String(20),
        CheckConstraint("work_mode IN ('remote', 'hybrid', 'onsite')"),
    )
    requirements = Column(ARRAY(Text))
    preferred = Column(ARRAY(Text))
    deadline = Column(Date)
    raw_text = Column(Text)
    extracted_at = Column(DateTime, default=datetime.now(timezone.utc))

    # Relationship to match results
    match_results = relationship(
        'MatchResultModel', back_populates='listing', cascade='all, delete-orphan'
    )

    def __repr__(self):
        return f'<Listing(id={self.id}, title="{self.title}", company="{self.company}")>'


class MatchResultModel(Base):
    # ORM model for the match_results table
    __tablename__ = 'match_results'

    id = Column(Integer, primary_key=True, autoincrement=True)
    listing_id = Column(Integer, ForeignKey('listings.id', ondelete='CASCADE'), nullable=False)
    fit_score = Column(Numeric, CheckConstraint('fit_score >= 0 AND fit_score <= 100'))
    matched_skills = Column(JSON, default=dict)
    gaps = Column(ARRAY(Text))
    recommendation = Column(Text)
    analyzed_at = Column(DateTime, default=datetime.now(timezone.utc))

    # Relationship to listing
    listing = relationship('ListingModel', back_populates='match_results')

    def __repr__(self):
        return f'<MatchResult(id={self.id}, listing_id={self.listing_id}, score={self.fit_score})>'
