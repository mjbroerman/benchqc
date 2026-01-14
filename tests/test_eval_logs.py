"""Tests that actually run evals and create logs."""

import pytest
from inspect_ai import eval_async
from inspect_ai.log import read_eval_log

from benchqc import qc_check, qc_judge


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.asyncio
async def test_qc_judge_creates_log():
    """Test that qc_judge runs eval and creates log (requires model access)."""
    # Create task with very small dataset (use first sample only)
    # BBH defaults to zero_shot in qc_judge for faster testing
    task = qc_judge(
        base_task="bbh",
        subset_name="causal_judgement",
    )

    # Limit to 1 sample for fast test
    samples = list(task.dataset)[:1]
    from inspect_ai.dataset import MemoryDataset

    task.dataset = MemoryDataset(samples)

    # Run evaluation
    results = await eval_async(
        task,
        model="anthropic/claude-sonnet-4-5-20250929",
        log_dir="./logs",
    )

    # Verify result exists (eval_async returns list of EvalLog)
    assert results is not None
    assert len(results) == 1
    result = results[0]
    assert len(result.samples) == 1

    # Verify log was created
    assert result.location is not None
    log = read_eval_log(result.location)

    # Verify log contents
    assert log.eval.task == "benchqc/qc_judge"
    assert log.eval.model == "anthropic/claude-sonnet-4-5-20250929"
    assert len(log.samples) == 1

    # Verify sample structure
    sample = log.samples[0]
    assert sample.id is not None
    assert sample.input is not None
    assert sample.target is not None
    assert sample.output is not None

    # Verify score in range 0-2
    assert sample.score is not None
    assert 0 <= sample.score.value <= 2
    assert isinstance(sample.score.value, (int, float))

    # Verify score metadata contains rubric
    assert "rubric_criteria" in sample.score.metadata
    assert "original_target" in sample.score.metadata
    assert "Does the setup" in sample.score.metadata["rubric_criteria"]

    # Verify sample metadata preserved
    assert "original_target" in sample.metadata
    assert "dataset_name" in sample.metadata
    assert sample.metadata["dataset_name"] == "causal_judgement"


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.asyncio
async def test_qc_judge_gsm8k_creates_log():
    """Test that qc_judge runs eval with GSM8K and creates log."""
    # Create task
    task = qc_judge(
        base_task="gsm8k",
    )

    # Limit to 1 sample for fast test
    samples = list(task.dataset)[:1]
    from inspect_ai.dataset import MemoryDataset

    task.dataset = MemoryDataset(samples)

    # Run evaluation
    results = await eval_async(
        task,
        model="anthropic/claude-sonnet-4-5-20250929",
        log_dir="./logs",
    )

    # Verify result exists
    assert results is not None
    assert len(results) == 1
    result = results[0]
    assert len(result.samples) == 1

    # Verify log was created
    assert result.location is not None
    log = read_eval_log(result.location)

    # Verify log contents
    assert log.eval.task == "benchqc/qc_judge"
    assert log.eval.model == "anthropic/claude-sonnet-4-5-20250929"
    assert len(log.samples) == 1

    # Verify sample structure
    sample = log.samples[0]
    assert sample.id is not None
    assert sample.input is not None
    assert sample.target is not None
    assert sample.output is not None

    # Verify score in range 0-2
    assert sample.score is not None
    assert 0 <= sample.score.value <= 2
    assert isinstance(sample.score.value, (int, float))

    # Verify score metadata contains rubric
    assert "rubric_criteria" in sample.score.metadata
    assert "original_target" in sample.score.metadata
    assert "Does the setup" in sample.score.metadata["rubric_criteria"]

    # Verify sample metadata preserved
    assert "original_target" in sample.metadata


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.asyncio
async def test_qc_check_creates_log():
    """Test that qc_check runs eval and creates log (requires model access)."""
    # Create task with very small dataset
    task = qc_check(
        base_task="gsm8k",
        check_name="answer_in_question",
    )

    # Limit to 1 sample for fast test
    samples = list(task.dataset)[:1]
    from inspect_ai.dataset import MemoryDataset

    task.dataset = MemoryDataset(samples)

    # Run evaluation
    results = await eval_async(
        task,
        model="anthropic/claude-sonnet-4-5-20250929",
        log_dir="./logs",
    )

    # Verify result exists (eval_async returns list of EvalLog)
    assert results is not None
    assert len(results) == 1
    result = results[0]
    assert len(result.samples) == 1

    # Verify log was created
    assert result.location is not None
    log = read_eval_log(result.location)

    # Verify log contents
    assert log.eval.task == "benchqc/qc_check"
    assert log.eval.model == "anthropic/claude-sonnet-4-5-20250929"
    assert len(log.samples) == 1

    # Verify sample structure
    sample = log.samples[0]
    assert sample.id is not None
    assert sample.input is not None
    assert sample.target is not None
    assert sample.output is not None

    # Verify binary score
    assert sample.score is not None
    assert sample.score.value in [0.0, 1.0]
    assert isinstance(sample.score.value, float)

    # Verify score metadata contains check info
    assert "check_name" in sample.score.metadata
    assert "passed" in sample.score.metadata
    assert sample.score.metadata["check_name"] == "answer_in_question"
    assert isinstance(sample.score.metadata["passed"], bool)

    # Verify sample metadata preserved
    assert "original_target" in sample.metadata
    assert "rubric_criteria" in sample.metadata

    # Verify check template is in metadata (not target anymore)
    assert "Check: Does the question text contain" in sample.metadata["rubric_criteria"]

    # Target should be original answer (not check template)
    assert sample.target is not None  # Should be original GSM8K answer
