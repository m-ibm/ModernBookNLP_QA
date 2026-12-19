"""Confidence gate for quote-to-speaker mention pointers.

The scores are softmax probabilities over the candidates in one context window,
not calibrated probabilities that a candidate is the true speaker. Thresholds
are therefore opt-in and must be calibrated on representative held-out books.
"""

import math


def validate_confidence_thresholds(min_probability=0.0, min_margin=0.0):
    """Return validated [0, 1] thresholds as floats."""
    validated = []
    for name, value in (
        ("min_probability", min_probability),
        ("min_margin", min_margin),
    ):
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite number between 0 and 1") from exc
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError(f"{name} must be a finite number between 0 and 1")
        validated.append(number)
    return tuple(validated)


def evaluate_speaker_pointer(
    top_probability,
    probability_margin,
    candidate_count,
    min_probability=0.0,
    min_margin=0.0,
):
    """Return (accepted, reason) for a top-candidate pointer.

    A single-candidate set has a margin of zero: its softmax probability of 1.0
    is not evidence that the model distinguished that candidate from a rival.
    """
    min_probability, min_margin = validate_confidence_thresholds(
        min_probability, min_margin
    )

    try:
        count = int(candidate_count)
    except (TypeError, ValueError):
        count = 0
    if count < 1:
        return False, "no_candidates"

    try:
        probability = float(top_probability)
        margin = float(probability_margin)
    except (TypeError, ValueError):
        return False, "missing_confidence"

    if (
        not math.isfinite(probability)
        or not math.isfinite(margin)
        or not 0.0 <= probability <= 1.0
        or not 0.0 <= margin <= 1.0
    ):
        return False, "invalid_confidence"

    if probability < min_probability:
        return False, "below_min_probability"
    if margin < min_margin:
        return False, "below_min_margin"
    return True, None
