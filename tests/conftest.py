'''Shared test fixtures.'''

import pytest
from src.extractor.schemas import JobListing


@pytest.fixture
def sample_listing():
    # A fully populated sample listing for testing
    return JobListing(
        title='Senior Data Scientist',
        company='Goofy Ltd.',
        salary_min=140000,
        salary_max=180000,
        location='Detroit, MI',
        work_mode='hybrid',
        requirements=[
            '5+ years Python experience',
            'PyTorch or TensorFlow',
            'SQL and relational databases',
            'Docker and containerization',
            'Cloud platforms (AWS/GCP/Azure)',
        ],
        preferred=[
            'LLM/GenAI experience',
            'LangChain framework',
            'MLflow or experiment tracking',
        ],
        deadline='2026-06-27',
        job_id='JR-1234-4321',
        url='https://example.com/job/1234',
        raw_text='[listing text]',
    )


@pytest.fixture
def sample_raw_text():
    # Sample raw text from a scraped listing
    return '''
    Senior Data Scientist
    Goofy Ltd. — Detroit, MI (Hybrid)
    Salary: $140,000 - $180,000
    Job ID: JR-1234-4321

    Required Qualifications:
    - 5+ years Python experience
    - PyTorch or TensorFlow
    - SQL and relational databases
    - Docker and containerization
    - Cloud platforms (AWS/GCP/Azure)

    Preferred:
    - LLM/GenAI experience
    - LangChain framework
    - MLflow or experiment tracking

    Deadline: June 27, 2026
    '''
