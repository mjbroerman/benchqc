"""Tests to verify QC tasks use efficient (zero-shot) prompting."""

from benchqc import qc_judge


def test_bbh_uses_zero_shot():
    """Verify BBH uses zero-shot prompting, not few-shot (3-shot).

    BBH defaults to 3-shot with answer_only prompt type, which concatenates
    3 examples into each prompt. This is very expensive for QC judging where
    we don't need examples.

    This test verifies we override to zero_shot.
    """
    task = qc_judge(
        base_task="bbh",
        subset_name="causal_judgement",
    )

    # Get a sample and check the input doesn't have multiple examples
    samples = list(task.dataset)
    assert len(samples) > 0

    # Zero-shot should have just one question
    # Few-shot (answer_only) concatenates 3 examples with "QUESTION:" markers
    sample_input = samples[0].input

    # Count occurrences of "QUESTION:" - should be 1 for zero-shot, 4 for 3-shot
    question_count = sample_input.count("QUESTION:")

    assert question_count == 1, (
        f"Expected 1 question (zero-shot), but found {question_count}. "
        f"This suggests few-shot prompting is being used, which is very expensive. "
        f"Sample input preview: {sample_input[:200]}..."
    )


def test_gsm8k_is_single_sample():
    """Verify GSM8K uses single-sample prompting (it doesn't have few-shot by default).

    GSM8K doesn't have a few-shot mode in inspect_evals, so this test
    just verifies the input is a single problem.
    """
    task = qc_judge(
        base_task="gsm8k",
    )

    # Get a sample
    samples = list(task.dataset)
    assert len(samples) > 0

    sample_input = samples[0].input

    # GSM8K problems are single-paragraph word problems
    # They shouldn't have multiple "Question:" markers or example separators
    # Just verify it's a reasonable length (not concatenated examples)
    assert len(sample_input) < 2000, (
        f"GSM8K input seems too long ({len(sample_input)} chars), "
        f"might have concatenated examples"
    )
