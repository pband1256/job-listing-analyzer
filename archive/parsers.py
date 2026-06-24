'''
Site-specific parsing helpers for common job boards
Provide fallback extraction logic when the generic scraper can't cleanly parse a specific site's layout
Only provide hints, not the primary extraction method
'''

from bs4 import BeautifulSoup
from loguru import logger
import re



def parse_linkedin(soup: BeautifulSoup) -> dict:
    data = {}

    title_el = soup.select_one('h1.top-card-layout__title, h2.top-card-layout__title')
    if title_el:
        data['title_hint'] = title_el.get_text(strip=True)

    company_el = soup.select_one('a.topcard__org-name-link, span.topcard__flavor')
    if company_el:
        data['company_hint'] = company_el.get_text(strip=True)
        
    location_el = soup.select_one('span.topcard__flavor--bullet')
    if location_el:
        data['location_hint'] = location_el.get_text(strip=True)

    return data


def parse_indeed(soup: BeautifulSoup) -> dict:
    data = {}

    title_el = soup.select_one('h1.jobsearch-JobInfoHeader-title')
    if title_el:
        data['title_hint'] = title_el.get_text(strip=True)

    company_el = soup.select_one('div[data-company-name] a, div.jobsearch-InlineCompanyRating a')
    if company_el:
        data['company_hint'] = company_el.get_text(strip=True)

    salary_el = soup.select_one('div#salaryInfoAndJobType, span.attribute_snippet')
    if salary_el:
        data['salary_hint'] = salary_el.get_text(strip=True)

    return data


def parse_greenhouse(soup: BeautifulSoup) -> dict:
    data = {}

    title_el = soup.select_one('h1.app-title')
    if title_el:
        data['title_hint'] = title_el.get_text(strip=True)

    location_el = soup.select_one('div.location')
    if location_el:
        data['location_hint'] = location_el.get_text(strip=True)

    return data


def parse_workday(soup: BeautifulSoup) -> dict:
    data = {}

    title_el = soup.select_one(
        '[data-automation-id="jobPostingHeader"], '
        '[data-automation-id="jobTitle"]'
    )
    if title_el:
        data['title_hint'] = title_el.get_text(strip=True)

    location_el = soup.select_one(
        '[data-automation-id="locations"], '
        '[data-automation-id="jobPostingLocation"]'
    )
    if location_el:
        data['location_hint'] = location_el.get_text(strip=True)

    time_el = soup.select_one('[data-automation-id="time"]')
    if time_el:
        data['time_type_hint'] = time_el.get_text(strip=True)

    for dd in soup.find_all('dd'):
        text = dd.get_text(strip=True)
        if text.startswith('JR-') or text.startswith('R-') or text.startswith('REQ'):
            data['job_id_hint'] = text
            break

    return data


def parse_lever(soup: BeautifulSoup) -> dict:
    data = {}

    title_el = soup.select_one('.posting-headline h2, h2[data-qa="posting-name"]')
    if title_el:
        data['title_hint'] = title_el.get_text(strip=True)

    location_el = soup.select_one('.posting-categories .location, .posting-categories .workplaceTypes')
    if location_el:
        data['location_hint'] = location_el.get_text(strip=True)

    department_el = soup.select_one('.posting-categories .department')
    if department_el:
        data['department_hint'] = department_el.get_text(strip=True)

    commitment_el = soup.select_one('.posting-categories .commitment')
    if commitment_el:
        data['commitment_hint'] = commitment_el.get_text(strip=True)

    return data


def parse_ashby(soup: BeautifulSoup) -> dict:
    # Uses React SPA, trickiest one
    data = {}

    title_el = soup.select_one('h1, [data-testid="job-posting-title"]')
    if title_el:
        data['title_hint'] = title_el.get_text(strip=True)

    for el in soup.select('p, span, div'):
        text = el.get_text(strip=True)
        # Ashby location patterns: 'Detroit, MI', 'Remote', 'Detroit, MI / Remote'
        if re.compile(r'\b([A-Z][a-zA-Z\s]+,\s+[A-Z]{2}|Remote|Hybrid|On[- ]?[Ss]ite)\b').search(text) and len(text) < 100 and 'location_hint' not in data:
                data['location_hint'] = text

    comp_el = soup.select_one('[data-testid="compensation"], [class*="compensation"]')
    if comp_el:
        data['salary_hint'] = comp_el.get_text(strip=True)

    return data


def parse_eightfold(soup: BeautifulSoup) -> dict:
    data = {}

    title_el = soup.select_one('.position-title, h1.position-title, [class*="position-title"]')
    if title_el:
        data['title_hint'] = title_el.get_text(strip=True)

    location_el = soup.select_one('.position-location, [class*="position-location"]')
    if location_el:
        data['location_hint'] = location_el.get_text(strip=True)

    dept_el = soup.select_one('[class*="position-department"]')
    if dept_el:
        data['department_hint'] = dept_el.get_text(strip=True)

    job_type_el = soup.select_one('[class*="position-job-type"]')
    if job_type_el:
        data['job_type_hint'] = job_type_el.get_text(strip=True)

    return data


def parse_phenom(soup: BeautifulSoup) -> dict:
    data = {}

    title_el = soup.select_one('h1.job-title, [data-ph-id] h1, .job-header h1')
    if title_el:
        data['title_hint'] = title_el.get_text(strip=True)

    location_el = soup.select_one('.job-location, [class*="job-location"], .au-target[data-ph-at-id="jobLocation-text"]')
    if location_el:
        data['location_hint'] = location_el.get_text(strip=True)

    job_id_el = soup.select_one('.job-id, [class*="job-id"], .au-target[data-ph-at-id="jobId-text"]')
    if job_id_el:
        text = job_id_el.get_text(strip=True)
        # Strip 'Job ID:' prefix if present
        data['job_id_hint'] = text.replace('Job ID:', '').replace('Job ID', '').strip()

    cat_el = soup.select_one('.job-category, .au-target[data-ph-at-id="jobCategory-text"]')
    if cat_el:
        data['category_hint'] = cat_el.get_text(strip=True)

    return data


def parse_talentbrew(soup: BeautifulSoup) -> dict:
    data = {}

    title_el = soup.select_one('h1.job-title, .ats-job-title, .job-title')
    if title_el:
        data['title_hint'] = title_el.get_text(strip=True)

    location_el = soup.select_one('.job-location, .ats-job-location')
    if location_el:
        data['location_hint'] = location_el.get_text(strip=True)

    job_id_el = soup.select_one('.job-id, .ats-job-id')
    if job_id_el:
        data['job_id_hint'] = job_id_el.get_text(strip=True)

    return data


# Maps domain to parser function
SITE_PARSERS = {
    'linkedin.com': parse_linkedin,
    'indeed.com': parse_indeed,
    'greenhouse.io': parse_greenhouse,
    'myworkdayjobs.com': parse_workday,
    'workday.com': parse_workday,
    'lever.co': parse_lever,
    'ashbyhq.com': parse_ashby,
    'eightfold.ai': parse_eightfold,
    'phenom.com': parse_phenom,
    'talentbrew.com': parse_talentbrew,
}

def get_site_hints(domain: str, soup: BeautifulSoup) -> dict:
    # Run site-specific parser if available, returning any extracted hints
    for site_domain, parser_fn in SITE_PARSERS.items():
        if site_domain in domain:
            logger.debug(f'Using site parser for {site_domain}')
            return parser_fn(soup)
    return {}
