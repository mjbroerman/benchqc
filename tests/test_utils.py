"""Tests for benchqc utility functions."""

import pytest
from inspect_ai.dataset import MemoryDataset, Sample

from benchqc.utils import (
    get_task,
    transform_dataset_for_judge,
)


def test_transform_dataset_for_judge():
    """Test dataset transformation for judge QC."""
    # Create test dataset
    samples = [
        Sample(
            input="Q: What is 2+2?",
            target="4",
            id="test1",
            metadata={"dataset_name": "math"},
        )
    ]
    dataset = MemoryDataset(samples)

    # Transform
    rubric = "Test rubric: {input}"
    transformed = transform_dataset_for_judge(dataset, rubric)

    # Verify
    assert len(list(transformed)) == 1
    transformed_sample = list(transformed)[0]
    assert transformed_sample.input == "Q: What is 2+2?"
    assert (
        transformed_sample.target == "4"
    )  # Target is preserved, not replaced with rubric
    assert transformed_sample.metadata["original_target"] == "4"
    assert (
        transformed_sample.metadata["rubric_criteria"] == rubric
    )  # Rubric is in metadata
    assert transformed_sample.metadata["dataset_name"] == "math"


def test_get_task_bbh():
    """Test getting BBH task."""
    task_fn = get_task("bbh")
    assert callable(task_fn)
    # Don't actually call it to avoid slow import/dataset loading


def test_get_task_gsm8k():
    """Test getting GSM8K task."""
    task_fn = get_task("gsm8k")
    assert callable(task_fn)


def test_get_task_unknown():
    """Test getting unknown task raises error."""
    with pytest.raises(ValueError, match="Unknown task: unknown"):
        get_task("unknown")
