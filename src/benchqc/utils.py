"""Utilities for BenchQC task wrappers."""

from collections.abc import Callable
from typing import TYPE_CHECKING

from inspect_ai import Task
from inspect_ai.dataset import Dataset, MemoryDataset, Sample
from inspect_ai.solver import TaskState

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
            choices=sample.choices if hasattr(sample, "choices") else None,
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

    Uses the inspect_evals registry to automatically support all tasks
    without maintaining a hardcoded whitelist.

    Args:
        task_name: Name of eval (any task in inspect_evals._registry)

    Returns:
        Task function that can be called with options

    Raises:
        ImportError: If task_name is not found in inspect_evals

    Examples:
        >>> task_fn = get_task("gsm8k")
        >>> task = task_fn(fewshot=0, limit=10)

        >>> task_fn = get_task("mmlu_5_shot")
        >>> task = task_fn(subjects=["mathematics"])
    """
    try:
        # Import the entire registry module
        import inspect_evals._registry as registry

        # Try to get the task function
        if not hasattr(registry, task_name):
            # Provide helpful error with available tasks
            available = [name for name in dir(registry) if not name.startswith("_")]
            raise ImportError(
                f"Task '{task_name}' not found in inspect_evals.\n"
                f"Available tasks: {', '.join(sorted(available[:10]))}...\n"
                f"See https://github.com/UKGovernmentBEIS/inspect_evals for full list."
            )

        task_fn = getattr(registry, task_name)
        return task_fn

    except ImportError as e:
        raise ImportError(
            f"Could not load task '{task_name}'. "
            f"Make sure inspect_evals is installed: pip install inspect-evals"
        ) from e


def extract_formatted_task_from_messages(state: TaskState) -> str:
    """Extract the fully formatted task from state messages.

    After the base task's solver runs (e.g., multiple_choice()), the
    formatted task is in state.messages. This extracts it to wrap with
    our validity rubric.

    Args:
        state: TaskState after base solver has formatted the task

    Returns:
        Formatted task text as it would be sent to the model
    """
    # The formatted task is in the messages
    # For most tasks, it's the last user message
    if state.user_prompt:
        return state.user_prompt.text

    # Fallback: concatenate all user messages
    user_messages = [msg for msg in state.messages if msg.role == "user"]
    return "\n\n".join(msg.text for msg in user_messages)
