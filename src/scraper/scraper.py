'''
Job listing scraper extracts raw text from job listing URLs
Supports static HTML pages (requests + BeautifulSoup)
Fallback to Playwright for JavaScript-rendered content (most of them)
'''

import re
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup
from loguru import logger
from datetime import datetime, timezone
# If playwright not installed, run: pip install playwright && playwright install chromium
from playwright.sync_api import sync_playwright

'''
Common ATS platforms and their detection patterns (domain fragment, source code signature)
Playwright triggers when any list entry appears in URL or in source code (for custom domains)
'''
ATS_PLATFORMS = [
    'myworkdayjobs.com',
    'workday.com',
    'lever.co',
    'icims.com',
    'smartrecruiters.com',
    'ashbyhq.com',
    'gem.com',
    'eightfold.ai',
    'phenom.com',
    'talentbrew.com'
]

# Common selectors for job listing content across major job boards
JOB_CONTENT_SELECTORS = [
    # LinkedIn
    'div.description__text',
    'div.show-more-less-html__markup',
    # Indeed
    'div#jobDescriptionText',
    'div.jobsearch-jobDescriptionText',
    # Greenhouse
    'div#content',
    'div.job__description',
    # Lever
    'div.section-wrapper',
    'div.posting-categories',
    # Workday
    'div[data-automation-id="jobPostingDescription"]',
    # Ashby
    'div[data-testid="job-description"]',
    'div.ashby-job-posting-brief-description',
    'div.ashby-job-posting-description',
    # Gem
    'div.gem-job-description',
    'div[class*="jobDescription"]',
    # Eightfold
    'div.position-job-description',
    'div[class*="job-description"]',
    # Phenom
    'div.job-description',
    'div.job-details-description',
    'div[data-ph-id] div.job-description',
    # TalentBrew
    'div.job-description',
    'div.ats-description',
    # Generic fallbacks
    'article',
    'div.job-description',
    'div.job-details',
    'div.posting-page',
    'main',
]

# Tags to strip from extracted content
STRIP_TAGS = ['script', 'style', 'nav', 'footer', 'header', 'aside', 'iframe']

# Request headers to mimic a real browser
HEADERS = {
    'User-Agent': (
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
        'AppleWebKit/537.36 (KHTML, like Gecko) '
        'Chrome/120.0.0.0 Safari/537.36'
    ),
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.5',
}


def scrape_url(url: str, use_playwright: bool = False, timeout: int = 15) -> dict:
    '''
    Scrape a job listing URL and return structured scrape results
    args:
        url:            job listing URL to scrape.
        use_playwright: force Playwright for JS-rendered pages
        timeout:        request timeout in seconds
    returns:
        dict w/ keys:   url, raw_text, title, source_domain, scraped_at, method
    '''
    domain = urlparse(url).netloc.lower()
    logger.info(f'Scraping {url} (domain: {domain})')

    # Check if a domain is one of the ones that require JS rendering
    if use_playwright or any(domain == d or domain.endswith('.' + d) for d in ATS_PLATFORMS):
        html, method = _fetch_playwright(url, timeout), 'playwright'
    else:
        try:
            html, method = _fetch_requests(url, timeout), 'requests'
            if _js_shell(html):
                logger.warning('Page appears JS-rendered, retrying with Playwright')
                html, method = _fetch_playwright(url, timeout), 'playwright'
        except Exception as e:
            logger.warning(f'Requests failed ({e}), falling back to Playwright')
            html, method = _fetch_playwright(url, timeout), 'playwright'

    soup = BeautifulSoup(html, 'lxml')
    # Remove unwanted tags
    for tag in STRIP_TAGS:
        for element in soup.find_all(tag):
            element.decompose()
    # Extract page title
    page_title = soup.title.string.strip() if soup.title and soup.title.string else ''

    # Try targeted selectors first, fall back to body
    raw_text = _extract_job_content(soup)
    if not raw_text or len(raw_text) < 100:
        logger.warning('Targeted extraction too short, using full body text')
        raw_text = soup.get_text(separator='\n', strip=True)
    raw_text = _clean_text(raw_text)

    return {
        'url': url,
        'raw_text': raw_text,
        'title': page_title,
        'source_domain': domain,
        'scraped_at': datetime.now(timezone.utc).isoformat(),
        'method': method,
    }


def _fetch_requests(url: str, timeout: int) -> str:
    # Fetch page HTML w/ requests
    response = requests.get(url, headers=HEADERS, timeout=timeout)
    response.raise_for_status()
    return response.text


def _fetch_playwright(url: str, timeout: int) -> str:
    # Fetch page HTML w/ Playwright for JS-rendered pages
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.set_extra_http_headers(HEADERS)
            page.goto(url, timeout=timeout * 1000, wait_until='networkidle')
            html = page.content()
        finally:
            browser.close()
    return html


def _js_shell(html: str) -> bool:
    # Detect if the fetched HTML is a JS-rendered shell with no real content
    html_lower = html.lower()
    for domain in ATS_PLATFORMS:
        if domain in html_lower:
            return True
    
    # Detect generic JS shell phrases e.g. 'you need to enable javascript', 'this app works best with javascript enabled'
    js_shell_phrases = ['enable javascript', 'requires javascript', 'javascript is required', 'you need to enable javascript']
    if any(phrase in html_lower for phrase in js_shell_phrases):
        return True

    # If <body> has very little text content it's probably a JS shell waiting to render
    soup = BeautifulSoup(html, 'lxml')
    body = soup.find('body')
    if body and len(body.get_text(strip=True)) < 200:
        return True

    return False

def _extract_job_content(soup: BeautifulSoup) -> str:
    # Try targeted CSS selectors to extract job-specific content
    for selector in JOB_CONTENT_SELECTORS:
        elements = soup.select(selector)
        if elements:
            text = '\n\n'.join(el.get_text(separator='\n', strip=True) for el in elements)
            if len(text) > 100:
                logger.debug(f'Matched selector: {selector}')
                return text
    return ''


def _clean_text(text: str) -> str:
    # Normalize whitespace and remove artifacts
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    text = re.sub(r'[\u200b\u200c\u200d\ufeff]', '', text)
    return text.strip()


if __name__ == '__main__':
    import json
    import sys

    if len(sys.argv) < 2:
        print('Syntax: python scraper.py <url>')
        sys.exit(1)

    result = scrape_url(sys.argv[1])
    print(json.dumps({k: v for k, v in result.items() if k != 'raw_text'}, indent=2))
    print(f'\n--- Raw text ({len(result["raw_text"])} chars) ---')
    print(result['raw_text'][:2000])
