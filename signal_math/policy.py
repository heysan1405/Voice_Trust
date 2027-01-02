
"""Safe verification decision policy for VoiceTrust."""

import math

import numpy as np

from contracts import Result


def _valid_number(value):
    """Accept finite real numeric scalars, excluding booleans."""
    if isinstance(value, (bool, np.bool_)):
        return False

    if not isinstance(value, (int, float, np.integer, np.floating)):
        return False

    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def decide(score, threshold, spoof, model):
    """Return a safe verification decision.

    Args:
        score: Cosine similarity score in [-1, 1].
        threshold: Calibrated decision threshold in [-1, 1].
        spoof: Spoof screening result: clear, suspect or unknown.
        model: Non-empty model/version identifier.

    Returns:
        contracts.Result

    Safety:
        - Suspected spoof always prevents a match.
        - Unknown spoof screening prevents a match.
        - Missing or invalid calibration prevents a match.
        - Invalid scores produce an unverified result with null score.
        - A match requires a clear spoof check and valid calibration.
    """

    if not isinstance(model, str) or not model.strip():
        raise ValueError("Missing model version")

    if spoof == "suspect":
        return Result(
            status="suspected_spoof",
            score=None,
            spoof="suspect",
            model=model
        )

    if spoof != "clear":
        return Result(
            status="unverified",
            score=None,
            spoof="unknown",
            model=model
        )

    valid_score = (
        _valid_number(score)
        and -1 <= float(score) <= 1
    )

    if not valid_score:
        return Result(
            status="unverified",
            score=None,
            spoof="clear",
            model=model
        )

    valid_threshold = (
        _valid_number(threshold)
        and -1 <= float(threshold) <= 1
    )

    if not valid_threshold:
        return Result(
            status="unverified",
            score=None,
            spoof="clear",
            model=model
        )

    # Convert NumPy scalar values to native Python floats.
    score = float(score)
    threshold = float(threshold)

    status = "match" if score >= threshold else "no_match"

    return Result(
        status=status,
        score=score,
        spoof="clear",
        model=model
    )
