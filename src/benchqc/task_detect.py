"""Lightweight task parameter detection using Python's inspect module."""

from collections.abc import Callable
from inspect import signature

from inspect_ai import Task


def supports_fewshot(task_fn: Callable[..., Task]) -> bool:
    """Check if task function accepts fewshot parameter.

    Args:
        task_fn: Task function (before calling)

    Returns:
        True if function signature includes "fewshot" parameter
    """
    sig = signature(task_fn)
    return "fewshot" in sig.parameters


def supports_prompt_type(task_fn: Callable[..., Task]) -> bool:
    """Check if task function accepts prompt_type parameter (e.g., BBH).

    Args:
        task_fn: Task function (before calling)

    Returns:
        True if function signature includes "prompt_type" parameter
    """
    sig = signature(task_fn)
    return "prompt_type" in sig.parameters


def get_fewshot_default(task_fn: Callable[..., Task]) -> int | None:
    """Get default fewshot value for a task function.

    Args:
        task_fn: Task function (before calling)

    Returns:
        Default fewshot value, or None if no fewshot param or no default
    """
    if not supports_fewshot(task_fn):
        return None

    sig = signature(task_fn)
    param = sig.parameters["fewshot"]

    if param.default is param.empty:
        return None

    return param.default
