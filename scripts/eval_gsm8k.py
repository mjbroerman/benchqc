"""Run GSM8K evaluation sets with multiple models and configurations.

This script runs three distinct evaluation sets:
1. judge_consistency: 200 samples, 3 epochs, Sonnet 4.5 + GPT-5 with ground truth
2. full_sweep: 1319 samples (all), 1 epoch, Sonnet 4.5 with ground truth
3. standard_run: 1319 samples (all), 3 epochs, Haiku 4.5 + GPT-5 Mini, no ground truth

Usage:
    # Test mode (limit=20)
    uv run python scripts/eval_gsm8k.py --eval-set judge_consistency --test

    # Production run
    uv run python scripts/eval_gsm8k.py --eval-set full_sweep

    # Custom limit
    uv run python scripts/eval_gsm8k.py --eval-set standard_run --limit 100
"""

import sys
from typing import Any

import click
from inspect_ai import Task, eval_set
from inspect_ai.log import EvalLog

from benchqc import qc_judge


def get_judge_consistency_tasks(limit: int | None = None) -> list[Task]:
    """Create judge consistency test tasks.

    200 samples, 3 epochs, 2 models (Sonnet 4.5 + GPT-5) with ground truth.
    Tests consistency of validity judgments across models and epochs.
    """
    task = qc_judge(
        base_task="gsm8k",
        ground_truth_path="data/truth/gsm8k_platinum/gsm8k_ground_truth.json",
        fewshot=0,
    )

    # Apply limit to dataset if specified
    if limit is not None:
        from inspect_ai.dataset import MemoryDataset

        samples = list(task.dataset)[: min(limit, 200)]
        task.dataset = MemoryDataset(samples)
    else:
        # Default to 200 samples for consistency test
        from inspect_ai.dataset import MemoryDataset

        samples = list(task.dataset)[:200]
        task.dataset = MemoryDataset(samples)

    return [task]


def get_full_sweep_tasks(limit: int | None = None) -> list[Task]:
    """Create full GSM8K sweep tasks.

    All 1319 samples, 1 epoch, Sonnet 4.5 with ground truth.
    Evaluates judge accuracy across entire benchmark.
    """
    task = qc_judge(
        base_task="gsm8k",
        ground_truth_path="data/truth/gsm8k_platinum/gsm8k_ground_truth.json",
        fewshot=0,
    )

    # Apply limit to dataset if specified
    if limit is not None:
        from inspect_ai.dataset import MemoryDataset

        samples = list(task.dataset)[:limit]
        task.dataset = MemoryDataset(samples)

    return [task]


def get_standard_run_tasks(limit: int | None = None) -> list[Task]:
    """Create standard GSM8K tasks.

    All 1319 samples, 3 epochs, Haiku 4.5 + GPT-5 Mini, NO ground truth.
    Standard gsm8k evaluation (not wrapped) for baseline comparison.
    """
    from inspect_evals.gsm8k import gsm8k

    task = gsm8k(fewshot=0)

    # Apply limit to dataset if specified
    if limit is not None:
        from inspect_ai.dataset import MemoryDataset

        samples = list(task.dataset)[:limit]
        task.dataset = MemoryDataset(samples)

    return [task]


# Model configurations (OpenRouter with openrouter/ prefix)
MODELS: dict[str, str] = {
    "sonnet_4.5": "openrouter/anthropic/claude-sonnet-4.5",
    "haiku_4.5": "openrouter/anthropic/claude-haiku-4.5",
    "gpt_5": "openrouter/openai/gpt-5",
    "gpt_5_mini": "openrouter/openai/gpt-5-mini",
}

# Eval set configurations
EVAL_SET_CONFIGS: dict[str, dict[str, Any]] = {
    "judge_consistency": {
        "tasks": get_judge_consistency_tasks,
        "models": [MODELS["sonnet_4.5"], MODELS["gpt_5"]],
        "epochs": 3,
        "log_dir": "scripts/logs/judge_consistency",
        "description": "Judge consistency test: 200 samples, 3 epochs, 2 models with ground truth",
    },
    "full_sweep": {
        "tasks": get_full_sweep_tasks,
        "models": [MODELS["sonnet_4.5"]],
        "epochs": 1,
        "log_dir": "scripts/logs/full_sweep",
        "description": "Full GSM8K sweep: 1319 samples, 1 epoch, Sonnet 4.5 with ground truth",
    },
    "standard_run": {
        "tasks": get_standard_run_tasks,
        "models": [MODELS["haiku_4.5"], MODELS["gpt_5_mini"]],
        "epochs": 3,
        "log_dir": "scripts/logs/standard_run",
        "description": "Standard GSM8K run: 1319 samples, 3 epochs, Haiku 4.5 + GPT-5 Mini",
    },
}


@click.command()
@click.option(
    "--eval-set",
    "eval_set_name",
    type=click.Choice(["judge_consistency", "full_sweep", "standard_run"]),
    required=True,
    help="Which eval set to run",
)
@click.option(
    "--limit",
    type=int,
    default=None,
    help="Limit number of samples (use 20 for testing, None for full run)",
)
@click.option(
    "--test",
    is_flag=True,
    help="Test mode: runs with limit=20 regardless of --limit value",
)
@click.option(
    "--retry-attempts",
    type=int,
    default=10,
    help="Number of retry attempts for failed tasks",
)
@click.option(
    "--max-tasks",
    type=int,
    default=None,
    help="Max parallel tasks (defaults to number of models)",
)
def main(
    eval_set_name: str,
    limit: int | None,
    test: bool,
    retry_attempts: int,
    max_tasks: int | None,
) -> None:
    """Run GSM8K evaluation sets.

    Examples:
        # Test mode (limit=20)
        uv run python scripts/eval_gsm8k.py --eval-set judge_consistency --test

        # Production run
        uv run python scripts/eval_gsm8k.py --eval-set full_sweep

        # Custom limit
        uv run python scripts/eval_gsm8k.py --eval-set standard_run --limit 100
    """
    config = EVAL_SET_CONFIGS[eval_set_name]

    # Override limit for test mode
    if test:
        limit = 20
        click.echo(f"🧪 Test mode: limiting to {limit} samples")

    # Get configuration
    tasks = config["tasks"](limit=limit)
    models = config["models"]
    log_dir = config["log_dir"]
    epochs = config["epochs"]
    description = config["description"]

    # Calculate total evaluations
    dataset_size = len(list(tasks[0].dataset))
    total_evals = dataset_size * epochs * len(models)

    # Display run info
    click.echo("=" * 70)
    click.echo(f"Running: {eval_set_name}")
    click.echo(f"Description: {description}")
    click.echo("=" * 70)
    click.echo(f"Samples: {dataset_size}")
    click.echo(f"Epochs: {epochs}")
    click.echo(f"Models: {len(models)}")
    for model in models:
        click.echo(f"  - {model}")
    click.echo(f"Total evaluations: {total_evals}")
    click.echo(f"Log directory: {log_dir}")
    click.echo(f"Retry attempts: {retry_attempts}")
    if max_tasks:
        click.echo(f"Max parallel tasks: {max_tasks}")
    click.echo("=" * 70)
    click.echo("")

    # Run eval_set
    try:
        success, logs = eval_set(
            tasks=tasks,
            model=models,
            log_dir=log_dir,
            epochs=epochs,
            retry_attempts=retry_attempts,
            max_tasks=max_tasks,
        )

        # Report results
        click.echo("")
        click.echo("=" * 70)
        if success:
            click.echo("✅ All evaluations completed successfully!")
            click.echo("")
            click.echo("View results:")
            click.echo(f"  uv run inspect view {log_dir}")
            click.echo("")
            _print_summary(logs)
        else:
            click.echo("❌ Some evaluations failed.")
            click.echo(f"Check logs in: {log_dir}")
            click.echo("")
            _print_summary(logs)
            sys.exit(1)
        click.echo("=" * 70)

    except KeyboardInterrupt:
        click.echo("")
        click.echo("⚠️  Interrupted by user. Progress saved to log_dir.")
        click.echo("   Run the same command again to resume.")
        sys.exit(130)
    except Exception as e:
        click.echo("")
        click.echo(f"❌ Error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


def _print_summary(logs: list[EvalLog]) -> None:
    """Print summary statistics from eval logs."""
    if not logs:
        return

    click.echo("Summary:")
    for log in logs:
        model_name = (
            log.eval.model.split("/")[-1] if "/" in log.eval.model else log.eval.model
        )
        task_name = log.eval.task
        samples = len(log.samples) if log.samples else 0

        # Calculate metrics if available
        if log.results and log.results.metrics:
            metrics = log.results.metrics
            click.echo(f"  {model_name} ({task_name}): {samples} samples")
            for metric_name, metric_value in metrics.items():
                if isinstance(metric_value.value, (int, float)):
                    click.echo(f"    {metric_name}: {metric_value.value:.4f}")
        else:
            click.echo(f"  {model_name} ({task_name}): {samples} samples")


if __name__ == "__main__":
    main()
