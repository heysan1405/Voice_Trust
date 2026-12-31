
"""Safe verification decision policy for VoiceTrust."""

import math

from contracts import Result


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

    # Suspected spoof takes priority over score comparison.
    if spoof == "suspect":
        return Result(
            status="suspected_spoof",
            score=None,
            spoof="suspect",
            model=model
        )

    # Unknown or invalid spoof screening cannot approve access.
    if spoof != "clear":
        return Result(
            status="unverified",
            score=None,
            spoof="unknown",
            model=model
        )

    # Validate the similarity score.
    valid_score = (
        type(score) in (int, float)
        and math.isfinite(score)
        and -1 <= score <= 1
    )

    if not valid_score:
        return Result(
            status="unverified",
            score=None,
            spoof="clear",
            model=model
        )

    # Validate the calibrated threshold.
    valid_threshold = (
        type(threshold) in (int, float)
        and math.isfinite(threshold)
        and -1 <= threshold <= 1
    )

    if not valid_threshold:
        return Result(
            status="unverified",
            score=None,
            spoof="clear",
            model=model
        )

    # Both checks are valid: compare against calibration threshold.
    if score >= threshold:
        status = "match"
    else:
        status = "no_match"

    return Result(
        status=status,
        score=float(score),
        spoof="clear",
        model=model
    )
