"""Tests for check QC scorer."""

from benchqc.check import answer_in_question_check, check_scorer


def test_answer_in_question_check_pass():
    """Test answer_in_question_check with PASS."""
    output = "CHECK: PASS - The answer is not in the question."
    result = answer_in_question_check("question", "answer", output)
    assert result is True


def test_answer_in_question_check_fail():
    """Test answer_in_question_check with FAIL."""
    output = "CHECK: FAIL - The answer is clearly stated in the question."
    result = answer_in_question_check("question", "answer", output)
    assert result is False


def test_answer_in_question_check_case_insensitive():
    """Test answer_in_question_check is case insensitive."""
    output = "check: fail - answer found"
    result = answer_in_question_check("question", "answer", output)
    assert result is False


def test_check_scorer_callable():
    """Test check scorer is callable."""
    scorer = check_scorer(check_name="answer_in_question")
    assert callable(scorer)


def test_check_scorer_with_parameters():
    """Test check scorer accepts parameters."""
    scorer = check_scorer(
        check_name="answer_in_question",
        grader_model="test-model",
    )
    assert callable(scorer)
