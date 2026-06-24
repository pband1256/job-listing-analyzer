'''Extractor module tests'''

import pytest
from datetime import datetime
from src.extractor.schemas import JobListing, ExtractionResult


class TestJobListingSchema:
    def test_init(self):
        listing = JobListing(
            title="Data Scientist",
            company="Goofy Ltd.",
            location="Detroit, MI",
            work_mode="remote",
            requirements=["Python", "PyTorch"],
            url="https://example.com/job/1234",
            raw_text="[listing text]",
        )
        assert listing.title == "Data Scientist"
        assert listing.work_mode == "remote"

    def test_work_mode(self):
        listing = JobListing(
            title="abc", company="def", location="ghi",
            work_mode="Fully Remote",
            url="https://example.com/job/1234", raw_text="[listing text]",
        )
        assert listing.work_mode == "remote"

        listing2 = JobListing(
            title="jkl", company="mnop", location="qrs",
            work_mode="on-site",
            url="https://example.com/job/4321", raw_text="[listing text]",
        )
        assert listing2.work_mode == "onsite"

    def test_salary_parsing(self):
        listing = JobListing(
            title="tuv", company="wx", location="yz",
            work_mode="remote",
            salary_min="$120,000", salary_max="180k",
            url="https://example.com/job/5678", raw_text="[listing text]",
        )
        assert listing.salary_min == 120000.0
        assert listing.salary_max == 180000.0

    def test_salary_none(self):
        listing = JobListing(
            title="abcd", company="efgh", location="ijkl",
            work_mode="remote",
            salary_min=None, salary_max="",
            url="https://example.com/job/8765", raw_text="[listing text]",
        )
        assert listing.salary_min is None
        assert listing.salary_max is None

    def test_optional_default(self):
        listing = JobListing(
            title="mnop", company="qrst", location="uvwx",
            work_mode="hybrid",
            url="https://example.com/job/9012", raw_text="[listing text]",
        )
        assert listing.requirements == []
        assert listing.preferred == []
        assert listing.deadline is None
        assert listing.job_id is None


class TestExtractionResult:
    def test_init(self):
        listing = JobListing(
            title="abc", company="def", location="ghi",
            work_mode="remote",
            url="https://example.com/job/1234", raw_text="[listing text]",
        )
        result = ExtractionResult(
            listing=listing, confidence=0.85, warnings=[]
        )
        assert result.confidence == 0.85

    def test_confidence_bounds(self):
        with pytest.raises(Exception):
            ExtractionResult(
                listing=JobListing(
                    title="jkl", company="mnop", location="qrs",
                    work_mode="remote", url="https://example.com/job/4321", raw_text="[listing text]",
                ),
                confidence=1.5,  # Out of bounds
            )
