"""Statistical evaluation and threshold calibration for VoiceTrust."""

import numpy as np


def _validate_scores(scores, name):
    """Convert scores to a non-empty, finite 1-D float array in [-1, 1]."""
    try:
        values = np.asarray(scores, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain numeric scores") from exc

    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")

    if values.size == 0:
        raise ValueError(f"{name} must not be empty")

    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite scores")

    if np.any((values < -1) | (values > 1)):
        raise ValueError(f"{name} scores must be between -1 and 1")

    return values


def _validate_threshold(threshold):
    """Validate a similarity threshold."""
    if isinstance(threshold, (bool, np.bool_)):
        raise ValueError("Threshold must be a number between -1 and 1")

    if not isinstance(
        threshold, (int, float, np.integer, np.floating)
    ):
        raise ValueError("Threshold must be a number between -1 and 1")

    try:
        value = float(threshold)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid threshold") from exc

    if not np.isfinite(value) or not -1 <= value <= 1:
        raise ValueError("Threshold must be finite and between -1 and 1")

    return value


def false_accept_rate(impostor_scores, threshold):
    """Return the fraction of impostor scores accepted at the threshold.

    A score is accepted when score >= threshold.
    """
    scores = _validate_scores(impostor_scores, "Impostor scores")
    threshold = _validate_threshold(threshold)

    return float(np.mean(scores >= threshold))


def false_reject_rate(genuine_scores, threshold):
    """Return the fraction of genuine scores rejected at the threshold.

    A score is rejected when score < threshold.
    """
    scores = _validate_scores(genuine_scores, "Genuine scores")
    threshold = _validate_threshold(threshold)

    return float(np.mean(scores < threshold))


def equal_error_rate(genuine_scores, impostor_scores):
    """Return (EER, threshold) using the closest discrete FAR/FRR point.

    EER is approximated by finding the valid threshold where the absolute
    difference between FAR and FRR is smallest. The returned EER is the
    average of FAR and FRR at that threshold.

    Identical genuine and impostor score arrays have no separating
    threshold. Their discrete EER is 0.5; use their median score as a
    neutral threshold rather than selecting the -1 search boundary.
    """
    genuine = _validate_scores(genuine_scores, "Genuine scores")
    impostor = _validate_scores(impostor_scores, "Impostor scores")

    if np.array_equal(genuine, impostor):
        threshold = float(np.median(genuine))
        if threshold == -1.0:
            threshold = float(np.nextafter(-1.0, 1.0))
        return 0.5, threshold

    thresholds = np.unique(
        np.concatenate((genuine, impostor, np.array([-1.0, 1.0])))
    )

    best_threshold = None
    best_far = None
    best_frr = None
    best_gap = float("inf")

    for threshold in thresholds:
        far = float(np.mean(impostor >= threshold))
        frr = float(np.mean(genuine < threshold))
        gap = abs(far - frr)

        if gap < best_gap:
            best_gap = gap
            best_threshold = float(threshold)
            best_far = far
            best_frr = frr

    eer = (best_far + best_frr) / 2.0
    return float(eer), best_threshold


def calibrate_threshold(genuine_scores, impostor_scores, target_far=None):
    """Calibrate a threshold from genuine and impostor similarity scores.

    If target_far is None, return the discrete EER threshold.

    Otherwise, return the smallest threshold in the evaluated candidate
    set whose FAR is <= target_far. Raise ValueError if no valid threshold
    can achieve the requested FAR.
    """
    genuine = _validate_scores(genuine_scores, "Genuine scores")
    impostor = _validate_scores(impostor_scores, "Impostor scores")

    if target_far is None:
        _, threshold = equal_error_rate(genuine, impostor)
        return threshold

    if isinstance(target_far, (bool, np.bool_)):
        raise ValueError("Target FAR must be between 0 and 1")

    if not isinstance(
        target_far, (int, float, np.integer, np.floating)
    ):
        raise ValueError("Target FAR must be between 0 and 1")

    target_far = float(target_far)

    if not np.isfinite(target_far) or not 0 <= target_far <= 1:
        raise ValueError("Target FAR must be finite and between 0 and 1")

    if np.array_equal(genuine, impostor):
        if target_far == 1.0:
            threshold = float(np.median(genuine))
            if threshold == -1.0:
                threshold = float(np.nextafter(-1.0, 1.0))
            return threshold

        threshold = float(np.nextafter(np.max(impostor), np.inf))
        if threshold <= 1.0:
            far = float(np.mean(impostor >= threshold))
            if far <= target_far:
                return threshold

        raise ValueError(
            "The requested target FAR cannot be achieved with a threshold "
            "between -1 and 1"
        )

    thresholds = np.unique(
        np.concatenate((genuine, impostor, np.array([-1.0, 1.0])))
    )

    for threshold in thresholds:
        far = float(np.mean(impostor >= threshold))

        if far <= target_far:
            return float(threshold)

    raise ValueError(
        "The requested target FAR cannot be achieved with a threshold "
        "between -1 and 1"
    )
