"""Utilities for manipulating Inspect AI solvers."""

from typing import TYPE_CHECKING

from inspect_ai.solver import Solver, solver
from inspect_ai.solver._task_state import TaskState

if TYPE_CHECKING:
    from inspect_ai.model import Generate


@solver
def format_only(base_solver: Solver) -> Solver:
    """Wrap a solver to prevent it from calling generate().

    This provides a no-op generate function to the base solver, allowing it
    to perform formatting/prompt engineering but preventing model calls.

    Use this to extract just the formatting behavior from solvers that
    internally call generate() (like multiple_choice(), self_critique(), etc.)

    Args:
        base_solver: The solver to wrap

    Returns:
        Wrapped solver that won't make model calls
    """

    async def solve(state: TaskState, generate: "Generate") -> TaskState:
        # Create a no-op generate function
        async def noop_generate(state: TaskState, **kwargs) -> TaskState:  # noqa: ARG001
            # Don't call the actual generate - just return state unchanged
            return state

        # Call the base solver with our no-op generate
        return await base_solver(state, noop_generate)

    return solve
