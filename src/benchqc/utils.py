"""Utilities for BenchQC task wrappers."""

from collections.abc import Callable
from typing import TYPE_CHECKING

from inspect_ai import Task
from inspect_ai.dataset import Dataset, MemoryDataset, Sample

if TYPE_CHECKING:
    from benchqc.ground_truth import GroundTruth


def transform_dataset_for_judge(
    dataset: Dataset,
    rubric_criteria: str,
    ground_truth: "GroundTruth | None" = None,
) -> Dataset:
    """Transform dataset samples for validity judgment.

    Preserves original input/target and stores rubric in metadata.
    The rubric will be used by the solver to construct the prompt.

    When ground_truth is provided, replaces target with validity label
    for samples that have ground truth available.

    Args:
        dataset: Original dataset from base task
        rubric_criteria: Rubric text (stored in metadata for solver)
        ground_truth: Optional ground truth data. If provided,
            replaces target with validity label for samples with ground truth.

    Returns:
        Transformed dataset with targets set appropriately
    """
    samples = []
    for sample in dataset:
        # Check for ground truth
        gt_sample = ground_truth.get(sample.id) if ground_truth else None

        # Set target based on ground truth availability
        if gt_sample:
            target = str(gt_sample["validity_label"])
            has_ground_truth = True
        else:
            target = sample.target
            has_ground_truth = False

        transformed = Sample(
            input=sample.input,
            target=target,
            id=sample.id,
            metadata={
                **(sample.metadata or {}),
                "original_target": sample.target,
                "original_choices": getattr(sample, "choices", None),
                "rubric_criteria": rubric_criteria,
                "has_ground_truth": has_ground_truth,
                "ground_truth_reason": gt_sample["reason"] if gt_sample else None,
            },
        )
        samples.append(transformed)
    return MemoryDataset(samples)


def get_task(task_name: str) -> Callable[..., Task]:
    """Dynamically import and return task function from inspect_evals.

    Args:
        task_name: Name of eval ("bbh", "gsm8k", etc.)

    Returns:
        Task function that can be called with options

    Raises:
        ValueError: If task_name is not supported
        ImportError: If inspect_evals package is not available
    """
    if task_name == "bbh":
        from inspect_evals.bbh import bbh

        return bbh
    elif task_name == "gsm8k":
        from inspect_evals.gsm8k import gsm8k

        return gsm8k
    else:
        raise ValueError(
            f"Unknown task: {task_name}. "
            f"Supported tasks: bbh, gsm8k. "
            f"To add support for more tasks, update get_task() in utils.py"
        )
