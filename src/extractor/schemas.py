'''
Pydantic models for structured job listing data
Define schema contracts between LLM extraction and database storage
'''

from datetime import datetime, timezone
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


class JobListing(BaseModel):
    # LLM <-> database, validates structured representation of job listing

    title: str = Field(..., description='Job title')
    company: str = Field(..., description='Company name')
    salary_min: Optional[float] = Field(None, description='Minimum salary (annual, USD)')
    salary_max: Optional[float] = Field(None, description='Maximum salary (annual, USD)')
    location: str = Field(..., description='Job location, e.g. Detroit or Remote / Virtual')
    work_mode: Literal['remote', 'hybrid', 'onsite'] = Field(
        ..., description='Work arrangement: remote, hybrid, or onsite'
    )
    requirements: list[str] = Field(
        default_factory=list,
        description='Required qualifications and skills listed in the posting',
    )
    preferred: list[str] = Field(
        default_factory=list,
        description='Preferred/nice-to-have qualifications',
    )
    deadline: Optional[str] = Field(
        None, description='Application deadline (YYYY-MM-DD)'
    )
    job_id: Optional[str] = Field(
        None, description='Job ID / requisition number'
    )
    url: str = Field(..., description='Original listing URL')
    raw_text: str = Field(..., description='Full scraped text of the listing')
    extracted_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description='Extraction timestamp',
    ) 

    @field_validator('work_mode', mode='before')
    @classmethod
    def parse_work_mode(cls, v: str) -> str:
        v = v.lower().strip()
        if 'remote' in v or v in ('work from home', 'virtual'):
            return 'remote'
        if 'hybrid' in v or 'flex' in v:
            return 'hybrid'
        if 'site' in v or 'office' in v:
            return 'onsite'
        return 'onsite'

    @field_validator('salary_min', 'salary_max', mode='before')
    @classmethod
    def parse_salary(cls, v):
        if v is None or v == '':
            return None
        if isinstance(v, str):
            cleaned = v.replace('$', '').replace(',', '').strip()
            if cleaned.lower().endswith('k'):
                return float(cleaned[:-1]) * 1000
            try:
                return float(cleaned)
            except ValueError:
                return None
        return v


class MatchResult(BaseModel):
    # Result of comparing a job listing against resume

    listing_id: int
    fit_score: float = Field(..., ge=0, le=100, description='Overall fit percentage (0-100%)')
    matched_skills: dict[str, str] = Field(
        default_factory=dict,
        description='Mapping requirement -> resume evidence',
    )
    gaps: list[str] = Field(
        default_factory=list,
        description='Requirements with no strong resume match',
    )
    recommendation: str = Field(
        ..., description='Recommended resume emphasis or version to use'
    )
    analyzed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ExtractionResult(BaseModel):
    # Wrapper for the extraction pipeline output

    listing: JobListing
    confidence: float = Field(..., ge=0, le=1, description='Extraction confidence score')
    warnings: list[str] = Field(
        default_factory=list,
        description='Issues encountered during extraction',
    )
