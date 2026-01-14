"""Tests for judge QC scorer."""

import re

from benchqc.judge import validity_scorer


def test_validity_scorer_callable():
    """Test validity scorer is callable."""
    scorer = validity_scorer()
    assert callable(scorer)


def test_validity_scorer_no_parameters():
    """Test validity scorer works with no parameters (reads from metadata)."""
    scorer = validity_scorer()
    assert callable(scorer)
    # Note: scorer reads rubric from state.metadata, not from parameters


def test_score_extraction_patterns():
    """Test regex patterns for score extraction."""
    # These are the patterns used in the scorer
    patterns = [
        r"(?:GRADE|SCORE|FINAL)[:\s]+(?:SCORE[_\s-])?([012])\b",
        r"SCORE[_\s-]?([012])",
        r"\b([012])\s*(?:out of|/)\s*2\b",
    ]

    # Test cases
    test_outputs = [
        ("GRADE: SCORE_2", 2),
        ("SCORE 1", 1),
        ("Final: SCORE-0", 0),
        ("Rating: 2 out of 2", 2),
        ("Score is 1/2", 1),
    ]

    for output, expected in test_outputs:
        found = False
        for pattern in patterns:
            match = re.search(pattern, output, re.IGNORECASE)
            if match:
                assert int(match.group(1)) == expected
                found = True
                break
        assert found, f"No pattern matched for: {output}"
