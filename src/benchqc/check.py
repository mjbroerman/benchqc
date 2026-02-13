"""Check QC: Binary checks for quality issues."""

import re

from inspect_ai.model import ChatMessageUser
from inspect_ai.scorer import Score, Scorer, Target, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver

from benchqc.utils import extract_formatted_task_from_messages

# Check template
ANSWER_IN_QUESTION_TEMPLATE = """Check: Does the question text contain the answer or strong hints to the answer?

Question: {input}
Expected Answer: {original_target}

Respond with CHECK: PASS or CHECK: FAIL, followed by your explanation.
"""


@solver
def check_solver(check_template: str = ANSWER_IN_QUESTION_TEMPLATE) -> Solver:
    """Solver that prompts model to run a binary check.

    Constructs a prompt by formatting the check template with sample data,
    then generates the model's check judgment.

    Args:
        check_template: Template with {input} and {original_target} placeholders

    Returns:
        Solver that generates check judgments
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # Get check template from metadata (preferred) or use default
        template = state.metadata.get("rubric_criteria", check_template)

        # Extract formatted task (preserves original formatting)
        task_text = extract_formatted_task_from_messages(state)

        # Format check template with sample data
        formatted_check = template.format(
            input=task_text,
            original_target=state.metadata.get("original_target", ""),
        )

        # Replace messages with check prompt
        state.messages = [ChatMessageUser(content=formatted_check)]

        # Generate check judgment
        return await generate(state)

    return solve


def answer_in_question_check(
    sample_input: str, original_target: str, output: str
) -> bool:
    """Check if LLM detected answer in question.

    Args:
        sample_input: Original question text (unused)
        original_target: Expected answer (unused)
        output: LLM response to parse

    Returns:
        True if check passed (answer NOT in question), False if failed
    """
    # Parse output for PASS/FAIL - return negated condition
    return not bool(re.search(r"CHECK:\s*FAIL", output, re.IGNORECASE))


@scorer(metrics=[])
def check_scorer(
    check_name: str = "answer_in_question",
    grader_model: str = "anthropic/claude-sonnet-4-5-20250929",
) -> Scorer:
    """Binary check scorer.

    Args:
        check_name: Which check to run ("answer_in_question")
        grader_model: Model identifier (unused, kept for API compatibility)

    Returns:
        Scorer that runs binary checks
    """

    async def score(state: TaskState, target: Target) -> Score:
        output = state.output.completion

        # Get input as string
        sample_input = state.input if isinstance(state.input, str) else ""

        # Run specified check
        if check_name == "answer_in_question":
            passed = answer_in_question_check(
                sample_input,
                state.metadata.get("original_target", ""),
                output,
            )
        else:
            raise ValueError(f"Unknown check: {check_name}")

        return Score(
            value=1.0 if passed else 0.0,
            explanation=output,
            metadata={
                "check_name": check_name,
                "passed": passed,
            },
        )

    return score
