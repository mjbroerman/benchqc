"""Fixed scorer with numeric matching fixes.

This scorer reimplements inspect_ai's match(numeric=True) with fixes for:
- Strips % from numeric punctuation
- Checks if target is numeric AFTER stripping punctuation
- Adds numeric_tolerance for fuzzy matching (rounds to target decimals)

Use this until the upstream fixes are merged into inspect_ai.
"""

import re
from typing import Literal

from inspect_ai.scorer import Score, Scorer, Target, scorer
from inspect_ai.solver import TaskState


def strip_numeric_punctuation(s: str) -> str:
    """Strip numeric punctuation including % (FIXED)."""
    # strip $, €, £, comma, *, _, and % (% is the fix)
    stripped = re.sub(r"[$,£,€,*,_,%]", "", s)

    # strip . if it's followed by a space, end, or non-digit
    stripped = re.sub(r"\.(?=\s|$|[^\d])", "", stripped)

    return stripped


def is_number(s: str) -> bool:
    """Check if string represents a number."""
    try:
        float(s)
        return True
    except ValueError:
        return False


def normalize_number(number: str, precision: int = 5) -> str:
    """Normalize a number string."""
    try:
        num = float(number)
    except ValueError:
        # Try parsing unicode fractions
        from inspect_ai.scorer._common import unicode_number_to_float

        try:
            num = unicode_number_to_float(number)
        except ValueError:
            return number

    return format(num, f".{precision}g")


def first_number_normalized(words: list[str]) -> str:
    """Extract and normalize the first number from a list of words."""
    for word in words:
        # Strip punctuation first
        cleaned = strip_numeric_punctuation(word)
        if cleaned and is_number(cleaned):
            return normalize_number(cleaned)
    return ""


def match_fix_str(
    value: str,
    target: str,
    location: Literal["begin", "end", "exact"] = "end",
    ignore_case: bool = True,
    numeric: bool = False,
    numeric_tolerance: float | Literal["round"] | None = "round",
) -> tuple[str, bool]:
    """Match strings with improved numeric handling (FIXED).

    Args:
        value: The value to match (model output)
        target: The target to match against (ground truth)
        location: Where to look for match (begin, end, exact)
        ignore_case: Whether to ignore case
        numeric: Whether to use numeric matching
        numeric_tolerance: Tolerance for numeric matching:
            - "round": Round to target's decimal places (default)
            - float: Absolute tolerance value
            - None: Exact string match after normalization

    Returns:
        Tuple of (answer_extracted, matched)
    """
    from inspect_ai.scorer._common import strip_punctuation

    # strip ws
    v = value.strip()
    t = target.strip()

    # init answer
    answer = v

    # case
    if ignore_case:
        v = v.casefold()
        t = t.casefold()

    if numeric:
        # FIX: remove punctuation FIRST, before checking if target is numeric
        v = strip_numeric_punctuation(v)
        t = strip_numeric_punctuation(t)

        # FIX: now check if the cleaned target is a number
        if is_number(t):
            # normalize target
            t = normalize_number(t)

            # extract number from value based on location
            if location == "begin":
                words = re.split(r"\s+", v)
                v = first_number_normalized(words)
            elif location == "end":
                words = re.split(r"\s+", v)
                words.reverse()
                v = first_number_normalized(words)
            elif location == "exact":
                v = normalize_number(v) if is_number(v) else v

            answer = v

            # FIX: Add numeric tolerance matching
            try:
                v_float = float(v)
                t_float = float(t)

                if numeric_tolerance == "round":
                    # Count decimals in the ORIGINAL target (before stripping)
                    # because we want to round to the precision shown
                    target_stripped = strip_numeric_punctuation(target.strip())
                    decimals = (
                        len(target_stripped.split(".")[1])
                        if "." in target_stripped
                        else 0
                    )
                    matched = round(v_float, decimals) == t_float
                elif numeric_tolerance is not None:
                    # Use absolute tolerance
                    matched = abs(v_float - t_float) <= numeric_tolerance
                else:
                    # Exact string comparison after normalization
                    matched = v == t

                return answer, matched
            except ValueError:
                # Fall back to string comparison if float conversion fails
                pass

    elif ignore_case or location != "exact":
        # Non-numeric matching with punctuation stripping
        v = strip_punctuation(v)
        t = strip_punctuation(t)

    answer = v

    # location matching
    if location == "begin":
        matched = v.startswith(t)
    elif location == "end":
        matched = v.endswith(t)
    else:
        matched = v == t

    return answer, matched


@scorer(metrics=[])
def match_fix(
    location: Literal["begin", "end", "exact"] = "end",
    *,
    ignore_case: bool = True,
    numeric: bool = False,
    numeric_tolerance: float | Literal["round"] | None = "round",
) -> Scorer:
    """Scorer with improved numeric matching (FIXED).

    This is a fixed version of inspect_ai's match() scorer with corrections for:
    - Strips % from numeric punctuation
    - Checks if target is numeric AFTER stripping punctuation
    - Adds numeric_tolerance for fuzzy matching

    Args:
        location: Where to look for match (begin, end, exact)
        ignore_case: Whether to ignore case
        numeric: Whether to use numeric matching
        numeric_tolerance: Tolerance for numeric matching:
            - "round": Round to target's decimal places (default)
            - float: Absolute tolerance value
            - None: Exact string match after normalization

    Returns:
        Scorer function
    """

    async def score(state: TaskState, target: Target) -> Score:
        # get the model output
        if not state.output or not state.output.completion:
            return Score(
                value="I",
                answer="",
                explanation="No output generated",
            )

        value = state.output.completion
        target_text = str(target.text) if target.text else ""

        # perform matching
        answer, matched = match_fix_str(
            value=value,
            target=target_text,
            location=location,
            ignore_case=ignore_case,
            numeric=numeric,
            numeric_tolerance=numeric_tolerance,
        )

        return Score(
            value="C" if matched else "I",
            answer=answer,
            explanation=value,
        )

    return score
