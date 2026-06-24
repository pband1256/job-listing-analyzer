'''Matcher module test'''

import pytest
from unittest.mock import MagicMock, patch
from src.matcher.scorer import (
    _calculate_fit_score,
    _score_single_requirement,
    STRONG_MATCH_THRESHOLD,
    PARTIAL_MATCH_THRESHOLD,
)


class TestFitScoreCalc:
    def test_perfect_score(self):
        reqs = [{'match_level': 'strong'}] * 5
        prefs = [{'match_level': 'strong'}] * 3
        score = _calculate_fit_score(reqs, prefs)
        assert score == 100.0

    def test_zero_score(self):
        reqs = [{'match_level': 'none'}] * 5
        prefs = [{'match_level': 'none'}] * 3
        score = _calculate_fit_score(reqs, prefs)
        assert score == 0.0

    def test_mixed_score(self):
        reqs = [
            {'match_level': 'strong'},
            {'match_level': 'partial'},
            {'match_level': 'none'},
        ]
        score = _calculate_fit_score(reqs, [])
        # (1.0 + 0.5 + 0.0) / 3 * 100 = 50.0
        assert score == 50.0

    def test_none(self):
        assert _calculate_fit_score([], []) == 0.0

    def test_req_weighted(self):
        reqs = [{'match_level': 'strong'}]
        prefs = [{'match_level': 'none'}]
        score = _calculate_fit_score(reqs, prefs)
        # 100 * 0.8 + 0 * 0.2 = 80
        assert score == 80.0


class TestScoreSingleRequirement:
    def test_strong_match(self):
        mock_store = MagicMock()
        mock_doc = MagicMock()
        mock_doc.page_content = '5 years Python development experience'
        mock_doc.metadata = {}
        mock_store.similarity_search_with_score.return_value = [
            (mock_doc, STRONG_MATCH_THRESHOLD - 0.1)
        ]

        result = _score_single_requirement('Python programming', mock_store, k=3)
        assert result['match_level'] == 'strong'

    def test_no_results(self):
        mock_store = MagicMock()
        mock_store.similarity_search_with_score.return_value = []

        result = _score_single_requirement('quantum computing', mock_store, k=3)
        assert result['match_level'] == 'none'
