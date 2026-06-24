'''
CRUD operations for job listings and match results
'''

from datetime import datetime, timezone
from typing import Optional
from sqlalchemy import desc, func
from sqlalchemy.orm import Session
from sqlalchemy.dialects.postgresql import insert as pg_insert
from loguru import logger
from src.database.models import ListingModel, MatchResultModel, Base
from src.extractor.schemas import JobListing, MatchResult


def create_table(engine):
    # Create tables if they don't exist
    Base.metadata.create_all(engine)
    logger.info('Database tables validated')


# Listings CRUD
def update_listing(session: Session, listing: JobListing) -> ListingModel:
    # Insert a listing or update if URL already exists
    # Returns the ORM model instance
    existing = session.query(ListingModel).filter_by(url=listing.url).first()

    if existing:
        logger.info(f'Update existing listing: {listing.url}')
        for field in [
            'title', 'company', 'salary_min', 'salary_max', 'location',
            'work_mode', 'requirements', 'preferred',
            'deadline', 'job_id', 'raw_text',
        ]:
            setattr(existing, field, getattr(listing, field))
        existing.extracted_at = datetime.now(timezone.utc)
        session.commit()
        return existing

    db_listing = ListingModel(
        url=listing.url,
        job_id=listing.job_id,
        title=listing.title,
        company=listing.company,
        salary_min=listing.salary_min,
        salary_max=listing.salary_max,
        location=listing.location,
        work_mode=listing.work_mode,
        requirements=listing.requirements,
        preferred=listing.preferred,
        deadline=listing.deadline,
        raw_text=listing.raw_text,
        extracted_at=listing.extracted_at,
    )
    session.add(db_listing)
    session.commit()
    logger.info(f'Insert new listing: {listing.title} at {listing.company}')
    return db_listing


def get_listing_by_id(session: Session, listing_id: int) -> Optional[ListingModel]:
    return session.query(ListingModel).filter_by(id=listing_id).first()


def get_listing_by_url(session: Session, url: str) -> Optional[ListingModel]:
    return session.query(ListingModel).filter_by(url=url).first()


def get_all_listing(
    session: Session,
    company: Optional[str] = None,
    work_mode: Optional[str] = None,
    min_salary: Optional[float] = None,
    limit: int = 100,
    offset: int = 0,
) -> list[ListingModel]:
    # Query listings with optional filters
    query = session.query(ListingModel)

    if company:
        query = query.filter(ListingModel.company.ilike(f'%{company}%'))
    if work_mode:
        query = query.filter(ListingModel.work_mode == work_mode)
    if min_salary is not None:
        query = query.filter(ListingModel.salary_max >= min_salary)

    return (
        query.order_by(desc(ListingModel.extracted_at))
        .offset(offset)
        .limit(limit)
        .all()
    )


def get_listing_ct(session: Session) -> int:
    return session.query(func.count(ListingModel.id)).scalar()


def del_listing(session: Session, listing_id: int) -> bool:
    listing = get_listing_by_id(session, listing_id)
    if listing:
        session.delete(listing)
        session.commit()
        return True
    return False


# Match results CRUD

def save_match(session: Session, match: MatchResult) -> MatchResultModel:
    # Save a match result, replacing any existing result for the same listing

    # Remove existing match for this listing
    session.query(MatchResultModel).filter_by(listing_id=match.listing_id).delete()

    db_match = MatchResultModel(
        listing_id=match.listing_id,
        fit_score=match.fit_score,
        matched_skills=match.matched_skills,
        gaps=match.gaps,
        recommendation=match.recommendation,
        analyzed_at=match.analyzed_at,
    )
    session.add(db_match)
    session.commit()
    logger.info(f'Saved match result for listing {match.listing_id}: {match.fit_score}%')
    return db_match


def get_match(session: Session, listing_id: int) -> Optional[MatchResultModel]:
    return session.query(MatchResultModel).filter_by(listing_id=listing_id).first()


def get_top_match(session: Session, limit: int = 20) -> list[MatchResultModel]:
    # Get match results ordered by fit score desc
    return (
        session.query(MatchResultModel)
        .order_by(desc(MatchResultModel.fit_score))
        .limit(limit)
        .all()
    )


def get_listing_with_match(session: Session, limit: int = 100) -> list[dict]:
    # Get listings joined with match results for the dashboard
    results = (
        session.query(ListingModel, MatchResultModel)
        .outerjoin(MatchResultModel, ListingModel.id == MatchResultModel.listing_id)
        .order_by(desc(ListingModel.extracted_at))
        .limit(limit)
        .all()
    )

    return [
        {
            'listing': listing,
            'match': match,
        }
        for listing, match in results
    ]
