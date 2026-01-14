"""Integration tests for QC task wrappers."""

from benchqc import qc_check, qc_judge


def test_qc_judge_bbh():
    """Test qc_judge creates valid task for BBH."""
    task = qc_judge(
        base_task="bbh",
        subset_name="causal_judgement",
    )

    # Verify task structure
    assert task.dataset is not None
    assert task.solver is not None
    assert task.scorer is not None

    # Verify dataset transformation
    samples = list(task.dataset)
    assert len(samples) > 0  # BBH causal_judgement has samples
    assert all("original_target" in s.metadata for s in samples)
    assert all(s.metadata.get("dataset_name") == "causal_judgement" for s in samples)


def test_qc_judge_gsm8k():
    """Test qc_judge creates valid task for GSM8K."""
    task = qc_judge(
        base_task="gsm8k",
    )

    # Verify task structure
    assert task.dataset is not None
    assert task.solver is not None
    assert task.scorer is not None

    # Verify dataset transformation
    samples = list(task.dataset)
    assert len(samples) > 0  # GSM8K has 1319 samples
    assert all("original_target" in s.metadata for s in samples)


def test_qc_check_bbh():
    """Test qc_check creates valid task for BBH."""
    task = qc_check(
        base_task="bbh",
        subset_name="date_understanding",
        check_name="answer_in_question",
    )

    # Verify task structure
    assert task.dataset is not None
    assert task.solver is not None
    assert task.scorer is not None

    # Verify dataset transformation
    samples = list(task.dataset)
    assert len(samples) > 0
    assert all("original_target" in s.metadata for s in samples)
    assert all("rubric_criteria" in s.metadata for s in samples)
    # Check template should be in metadata, not target
    assert any("CHECK:" in s.metadata["rubric_criteria"] for s in samples)


def test_qc_check_gsm8k():
    """Test qc_check creates valid task for GSM8K."""
    task = qc_check(
        base_task="gsm8k",
        check_name="answer_in_question",
    )

    # Verify task structure
    assert task.dataset is not None
    assert task.solver is not None
    assert task.scorer is not None

    # Verify dataset transformation
    samples = list(task.dataset)
    assert len(samples) > 0
    assert all("original_target" in s.metadata for s in samples)
