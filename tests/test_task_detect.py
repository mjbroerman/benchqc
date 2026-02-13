"""Tests for task detection module."""

from benchqc.task_detect import (
    get_fewshot_default,
    supports_fewshot,
    supports_prompt_type,
)


def test_supports_fewshot():
    """Test detection of fewshot parameter."""
    from inspect_evals.gsm8k import gsm8k
    from inspect_evals.humaneval import humaneval

    assert supports_fewshot(gsm8k) is True
    assert supports_fewshot(humaneval) is False


def test_supports_prompt_type():
    """Test detection of prompt_type parameter."""
    from inspect_evals.bbh import bbh
    from inspect_evals.gsm8k import gsm8k

    assert supports_prompt_type(bbh) is True
    assert supports_prompt_type(gsm8k) is False


def test_get_fewshot_default():
    """Test extraction of default fewshot value."""
    from inspect_evals.gsm8k import gsm8k
    from inspect_evals.humaneval import humaneval

    # GSM8K defaults to 10 fewshot examples
    default = get_fewshot_default(gsm8k)
    assert default == 10

    # HumanEval doesn't have fewshot param
    default = get_fewshot_default(humaneval)
    assert default is None


def test_get_fewshot_default_no_default():
    """Test extraction when parameter has no default."""

    # Some tasks might have fewshot param but no default
    # Create a mock for testing
    def mock_task(fewshot) -> None:
        pass

    default = get_fewshot_default(mock_task)
    assert default is None
