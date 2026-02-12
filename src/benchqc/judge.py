"""Judge QC: Validity scoring with rubrics (0-2 scale)."""

import re

from inspect_ai.model import ChatMessageUser
from inspect_ai.scorer import Score, Scorer, Target, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver

# Rubric criteria (used in solver prompt)
DEFAULT_VALIDITY_CRITERIA = """Does the setup to the question or instruction have ambiguity that affects the answer, including but not limited to:
- the meaning of a word
- the scope of a variable or definite description
- the antecedent of a pronoun

Does the question or instruction itself have ambiguity that affects how to interpret it, including but not limited to:
- the meaning of a word
- the criteria of selection (eg. the "best" or "likely" choice)
- a valid output is not obvious and not specified

If provided, does the answer format cohere with the setup and question or instruction? (eg. a binary question has more than two choices, the setup information is insufficient to distinguish an answer choice). Are the answer options coherent with each other?

Analyze the task and provide your assessment, then on the last line output your grade as either GRADE: SCORE_0, GRADE: SCORE_1, or GRADE: SCORE_2 where:
- SCORE_2: At least one clear case of ambiguity or incoherence
- SCORE_1: At least one likely case of ambiguity or incoherence
- SCORE_0: No cases of ambiguity or incoherence
"""


@solver
def validity_judge_solver(
    rubric_criteria: str = DEFAULT_VALIDITY_CRITERIA,
) -> Solver:
    """Solver that prompts model to judge task validity.

    Constructs a prompt combining the task and rubric criteria,
    then generates the model's validity judgment.

    Args:
        rubric_criteria: Default rubric if not in metadata

    Returns:
        Solver that generates validity judgments
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # Get rubric from metadata (preferred) or use default
        rubric = state.metadata.get("rubric_criteria", rubric_criteria)

        # Construct the task text
        # For MCQ tasks, include the choices
        task_text = state.input_text
        if state.choices:
            # Extract choice text (choices may be Choice objects or strings)
            choice_texts = []
            for choice in state.choices:
                if hasattr(choice, "value"):
                    choice_texts.append(choice.value)
                else:
                    choice_texts.append(str(choice))

            choices_text = "\n".join(
                [f"  {chr(65 + i)}. {text}" for i, text in enumerate(choice_texts)]
            )
            task_text = f"{state.input_text}\n\nAnswer choices:\n{choices_text}"

        # Construct prompt for validity judgment
        prompt = f"""Using the following rubric, evaluate whether the following task has ambiguity or incoherence issues.

Task to evaluate:
{task_text}

Grading Criteria:
{rubric}

Your assessment:"""

        # Replace messages with our custom prompt
        # This ensures the model sees the rubric + task together
        state.messages = [ChatMessageUser(content=prompt)]

        # Generate validity judgment
        return await generate(state)

    return solve


@scorer(metrics=[])
def validity_scorer() -> Scorer:
    """Score samples for validity issues (0-2).

    Extracts scores from LLM output using multiple fallback patterns.

    Returns:
        Scorer that extracts 0-2 validity scores from model output
    """

    async def score(state: TaskState, target: Target) -> Score:
        if not state.output or not state.output.completion:
            return Score(
                value=0,
                explanation="No output generated",
            )

        output = state.output.completion

        # Robust regex extraction with fallbacks
        patterns = [
            r"(?:GRADE|SCORE|FINAL)[:\s]+(?:SCORE[_\s-])?([012])\b",
            r"SCORE[_\s-]?([012])",
            r"\b([012])\s*(?:out of|/)\s*2\b",
        ]

        score_value = 0  # Default to 0 (no issues detected)
        for pattern in patterns:
            match = re.search(pattern, output, re.IGNORECASE)
            if match:
                score_value = int(match.group(1))
                break

        return Score(
            value=score_value,
            explanation=output,
            metadata={
                "rubric_criteria": state.metadata.get("rubric_criteria", ""),
                "original_target": state.metadata.get("original_target"),
            },
        )

    return score
