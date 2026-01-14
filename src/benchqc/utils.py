"""Utilities for BenchQC task wrappers."""

from collections.abc import Callable

from inspect_ai import Task
from inspect_ai.dataset import Dataset, MemoryDataset, Sample


def transform_dataset_for_judge(dataset: Dataset, rubric_criteria: str) -> Dataset:
    """Transform dataset samples for validity judgment.

    Preserves original input/target and stores rubric in metadata.
    The rubric will be used by the solver to construct the prompt.

    Args:
        dataset: Original dataset from base task
        rubric_criteria: Rubric text (stored in metadata for solver)

    Returns:
        Transformed dataset with original target and rubric in metadata
    """
    samples = []
    for sample in dataset:
        transformed = Sample(
            input=sample.input,
            target=sample.target,  # Keep original target
            id=sample.id,
            metadata={
                **(sample.metadata or {}),
                "original_target": sample.target,
                "original_choices": getattr(sample, "choices", None),
                "rubric_criteria": rubric_criteria,  # Store for solver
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
