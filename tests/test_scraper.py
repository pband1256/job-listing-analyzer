'''Tests for the scraper module.'''

import pytest
from unittest.mock import patch, MagicMock
from src.scraper import scrape_url, _clean_text, _js_shell


class TestCleanText:
    def test_blank_line(self):
        text = 'line1\n\n\n\n\nline2'
        assert _clean_text(text) == 'line1\n\nline2'

    def test_space(self):
        text = 'word1    word2'
        assert _clean_text(text) == 'word1 word2'

    def test_zero_width_char(self):
        text = 'hello\u200bworld'
        assert _clean_text(text) == 'helloworld'

    def test_whitespace(self):
        assert _clean_text('  hello  ') == 'hello'


class TestNeedsPlaywright:
    def test_workday(self):
        # Needs playwright
        assert _js_shell('company.myworkdayjobs.com')

    def test_lever(self):
        # Needs playwright
        assert _js_shell('jobs.lever.co')

    def test_indeed(self):
        # Does not need playwright
        assert not _js_shell('www.indeed.com')

    def test_generic_neg(self):
        # Does not need playwright
        assert not _js_shell('careers.example.com')


class TestScrapeUrl:
    @patch('src.scraper.scraper._fetch_requests')
    def test_scrape_returns_expected_fields(self, mock_fetch):
        mock_fetch.return_value = '''
        <html>
        <head><title>Test Job</title></head>
        <body>
            <main>
                <h1>Senior Data Scientist</h1>
                <p>We are looking for an experienced Data Scientist to join our Product team.
                Requirements include Python, PyTorch, and 5+ years of experience.
                This is a full-time remote position based in Detroit, MI.</p>
            </main>
        </body>
        </html>
        '''
        result = scrape_url('https://example.com/job/1234')

        assert result['url'] == 'https://example.com/job/1234'
        assert 'Data Scientist' in result['raw_text']
        assert result['source_domain'] == 'example.com'
        assert result['method'] == 'requests'
        assert 'scraped_at' in result

    @patch('src.scraper.scraper._fetch_requests')
    def test_scrape_strips_scripts(self, mock_fetch):
        mock_fetch.return_value = '''
        <html><body>
            <script>alert('bad')</script>
            <p>Real content here</p>
        </body></html>
        '''
        result = scrape_url('https://example.com/job/5678')
        assert 'alert' not in result['raw_text']
        assert 'Real content' in result['raw_text']
