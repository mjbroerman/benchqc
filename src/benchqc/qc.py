"""QC task wrappers for wrapping any inspect_evals task."""

from typing import Any

from inspect_ai import Task, task, task_with
from inspect_ai.solver import chain

from benchqc.check import ANSWER_IN_QUESTION_TEMPLATE, check_scorer, check_solver
from benchqc.judge import (
    DEFAULT_VALIDITY_CRITERIA,
    validity_judge_solver,
    validity_scorer,
)
from benchqc.scorer_fix import match_fix
from benchqc.solvers import format_only
from benchqc.utils import (
    get_task,
    transform_dataset_for_judge,
)


@task
def qc_judge(
    base_task: str,
    rubric_criteria: str = DEFAULT_VALIDITY_CRITERIA,
    grader_model: str = "anthropic/claude-sonnet-4-5-20250929",
    ground_truth_path: str | None = None,
    **task_kwargs: Any,
) -> Task:
    r"""Wrap any eval with validity judgment rubric.

    Args:
        base_task: Name of base eval ("bbh", "gsm8k", etc.)
        rubric_criteria: Validity rubric text
        grader_model: Model to use for grading
        ground_truth_path: Optional path to ground truth JSON file.
            If provided, replaces targets with ground truth labels.
        **task_kwargs: All options from base task (subset_name, limit, etc.)

    Returns:
        Task with transformed dataset and validity scorer

    Example:
        # Without ground truth (normal LLM judgment)
        inspect eval benchqc/qc_judge \
            --model anthropic/claude-sonnet-4-5-20250929 \
            -T base_task=bbh \
            -T subset_name=causal_judgement \
            -T limit=10

        # With ground truth (use pre-labeled scores)
        inspect eval benchqc/qc_judge \
            --model anthropic/claude-sonnet-4-5-20250929 \
            -T base_task=gsm8k \
            -T ground_truth_path=data/truth/gsm8k_platinum/gsm8k_ground_truth.json \
            -T limit=10
    """
    # Load ground truth if provided
    ground_truth = None
    if ground_truth_path:
        from benchqc.ground_truth import load_ground_truth

        ground_truth = load_ground_truth(ground_truth_path)

    from benchqc.task_detect import (
        get_fewshot_default,
        supports_fewshot,
        supports_prompt_type,
    )

    # Get task function to check capabilities
    task_fn = get_task(base_task)

    # Strategy: Override few-shot defaults to zero-shot for faster QC judgment
    # When judging task quality, we don't need examples - just the task itself
    # This can reduce runtime from 26 min to 15 sec per sample for BBH

    # For BBH and similar tasks that support prompt_type
    if "prompt_type" not in task_kwargs and supports_prompt_type(task_fn):
        task_kwargs["prompt_type"] = "zero_shot"

    # For tasks with fewshot but no prompt_type (e.g., MMLU, ARC, GSM8K)
    elif "fewshot" not in task_kwargs and supports_fewshot(task_fn):
        default = get_fewshot_default(task_fn)
        if default and default > 0:
            task_kwargs["fewshot"] = 0

    # Get base task with all options
    base = task_fn(**task_kwargs)

    # Transform dataset with ground truth
    transformed = transform_dataset_for_judge(
        base.dataset, rubric_criteria, ground_truth=ground_truth
    )

    # Wrap base solver to prevent generate() calls
    # This works for ANY solver (multiple_choice, chains, custom solvers, etc.)
    # by intercepting the generate parameter with a no-op function
    final_solver = chain(
        format_only(base.solver), validity_judge_solver(rubric_criteria=rubric_criteria)
    )

    # Return modified task with solver composition
    return task_with(
        base,
        dataset=transformed,
        solver=final_solver,
        scorer=validity_scorer(),
        epochs=1,  # Override base task epochs (e.g., GPQA's 4)
    )


@task
def qc_check(
    base_task: str,
    check_name: str = "answer_in_question",
    grader_model: str = "anthropic/claude-sonnet-4-5-20250929",
    **task_kwargs: Any,
) -> Task:
    r"""Wrap any eval with binary checks.

    Args:
        base_task: Name of base eval
        check_name: Which check to run ("answer_in_question")
        grader_model: Model to use for checking
        **task_kwargs: All options from base task

    Returns:
        Task with transformed dataset and check scorer

    Example:
        inspect eval benchqc/qc_check \
            --model anthropic/claude-sonnet-4-5-20250929 \
            -T base_task=bbh \
            -T subset_name=date_understanding \
            -T limit=10
    """
    # Get base task
    task_fn = get_task(base_task)
    base = task_fn(**task_kwargs)

    # Get check template
    if check_name == "answer_in_question":
        check_template = ANSWER_IN_QUESTION_TEMPLATE
    else:
        raise ValueError(f"Unknown check: {check_name}")

    # Transform dataset - store check template in metadata like judge does
    transformed = transform_dataset_for_judge(base.dataset, check_template)

    # Wrap base solver to prevent generate() calls
    # This works for ANY solver (multiple_choice, chains, custom solvers, etc.)
    # by intercepting the generate parameter with a no-op function
    final_solver = chain(
        format_only(base.solver), check_solver(check_template=check_template)
    )

    # Return modified task with solver composition
    return task_with(
        base,
        dataset=transformed,
        solver=final_solver,
        scorer=check_scorer(check_name=check_name, grader_model=grader_model),
        epochs=1,  # Override base task epochs (e.g., GPQA's 4)
    )


@task
def rs_fix(
    base_task: str,
    **task_kwargs: Any,
) -> Task:
    r"""Generate responses with fixed numeric scoring.

    This wrapper replaces the scorer with match_fix ONLY if the base task
    uses match(numeric=True). Use this for response generation workflows where
    you want to run a model with temperature and epochs to generate multiple
    responses per task, scored with the corrected numeric matcher.

    The fixes in match_fix:
    - Strips % from numeric punctuation
    - Checks if target is numeric AFTER stripping punctuation
    - Adds numeric_tolerance for fuzzy matching (rounds to target decimals)

    Recommended defaults for response generation:
    - temperature: 0.5 (set via --temperature)
    - epochs: 4 (set via --epochs)
    - model: openrouter/anthropic/claude-haiku-4.5 (set via --model)
    - fewshot: 0 (set via -T fewshot=0 or handled automatically for gsm8k)

    Args:
        base_task: Name of base eval ("gsm8k", "math", etc.)
        **task_kwargs: All options from base task (fewshot, limit, etc.)

    Returns:
        Task with fixed numeric scoring (if base task uses numeric matching)

    Example:
        # Generate responses with recommended defaults
        inspect eval benchqc/rs_fix \
            --model openrouter/anthropic/claude-haiku-4.5 \
            -T base_task=gsm8k \
            -T fewshot=0 \
            -T limit=100 \
            --temperature 0.5 \
            --epochs 4

        # Quick test run
        inspect eval benchqc/rs_fix \
            --model openrouter/anthropic/claude-haiku-4.5 \
            -T base_task=gsm8k \
            --sample-id gsm8k_7d6e6c59
    """
    from benchqc.task_detect import get_fewshot_default, supports_fewshot

    # Get task function (before calling) to check capabilities
    task_fn = get_task(base_task)

    # Auto-set fewshot=0 for any task that defaults to >0
    # (e.g., gsm8k defaults to 10, which is slow for response generation)
    if "fewshot" not in task_kwargs and supports_fewshot(task_fn):
        default = get_fewshot_default(task_fn)
        if default and default > 0:
            task_kwargs["fewshot"] = 0

    # Get base task with all options
    base = task_fn(**task_kwargs)

    # Replace scorer for known numeric tasks that use match(numeric=True)
    # These are tasks where we know they use numeric matching and benefit from the fix
    # NOTE: This is a temporary hardcoded list until upstream inspect_ai fix is merged
    numeric_match_tasks = ["gsm8k", "math", "aime"]

    if base_task in numeric_match_tasks:
        return task_with(
            base,
            scorer=match_fix(numeric=True),
        )
    else:
        # Return base task unmodified for other tasks
        return base
