"""Integration tests for QC task wrappers."""

from pathlib import Path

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


def test_qc_judge_with_ground_truth():
    """Test qc_judge replaces targets with ground truth labels."""
    repo_root = Path(__file__).parent.parent
    ground_truth_path = repo_root / "data/truth/gsm8k_platinum/gsm8k_ground_truth.json"

    task = qc_judge(
        base_task="gsm8k",
        ground_truth_path=str(ground_truth_path),
        fewshot=0,  # Disable fewshot for faster tests
    )

    # Verify task structure
    assert task.dataset is not None
    assert task.solver is not None
    assert task.scorer is not None

    # Get first 10 samples for testing
    samples = list(task.dataset)[:10]
    assert len(samples) == 10

    # Check samples with ground truth have validity labels as targets
    samples_with_gt = [s for s in samples if s.metadata.get("has_ground_truth")]

    # All GSM8K samples should have ground truth
    assert len(samples_with_gt) > 0

    for sample in samples_with_gt:
        # Target should be validity label (0-2 as string)
        assert sample.target in ["0", "1", "2"]
        # Original target should be preserved
        assert "original_target" in sample.metadata
        # Ground truth metadata should be set
        assert sample.metadata["has_ground_truth"] is True


def test_qc_judge_without_ground_truth_backward_compat():
    """Test qc_judge without ground truth maintains backward compatibility."""
    task = qc_judge(
        base_task="gsm8k",
        fewshot=0,  # Disable fewshot for faster tests
    )

    # Get first 10 samples for testing
    samples = list(task.dataset)[:10]
    assert len(samples) == 10

    # Without ground truth, has_ground_truth should be False
    for sample in samples:
        assert sample.metadata.get("has_ground_truth") is False
        assert sample.metadata.get("ground_truth_reason") is None
        # Target should be original target (numeric answer)
        # Not transformed to validity label
        assert sample.target not in ["0", "1", "2"] or len(sample.target) > 1
