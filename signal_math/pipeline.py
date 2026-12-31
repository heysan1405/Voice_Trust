
"""Audio preparation and feature extraction for VoiceTrust."""

import math

import numpy as np
from scipy.signal import resample_poly


TARGET_RATE = 16000
MAX_DURATION_SECONDS = 5.0
MIN_SPEECH_SECONDS = 3.0


def prepare(pcm, rate):
    """Prepare decoded mono PCM audio as finite float32 samples at 16 kHz.

    Reject invalid, non-finite, silent and insufficient audio.
    Remove low-energy edge regions, resample to 16 kHz and normalize.

    At least 3 seconds of usable audio are required.
    The analysis window is limited to 5 seconds.
    """

    if isinstance(rate, (bool, np.bool_)):
        raise ValueError("Sample rate must be a positive integer")

    if not isinstance(rate, (int, np.integer)) or rate <= 0:
        raise ValueError("Sample rate must be a positive integer")

    try:
        x = np.asarray(pcm, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("PCM must contain numeric samples") from exc

    if x.ndim != 1:
        raise ValueError("PCM must be one-dimensional mono audio")

    if x.size == 0:
        raise ValueError("PCM audio is empty")

    if not np.all(np.isfinite(x)):
        raise ValueError("PCM contains non-finite samples")

    peak = float(np.max(np.abs(x)))

    if peak < 1e-8:
        raise ValueError("PCM audio is silent")

    # Anti-aliased rational polyphase resampling.
    divisor = math.gcd(int(rate), TARGET_RATE)
    up = TARGET_RATE // divisor
    down = int(rate) // divisor

    if rate != TARGET_RATE:
        x = resample_poly(x, up, down)

    if not np.all(np.isfinite(x)):
        raise ValueError("Resampling produced invalid samples")

    # Remove low-energy edge regions.
    peak = float(np.max(np.abs(x)))

    if peak < 1e-8:
        raise ValueError("PCM audio is silent")

    threshold = max(peak * 0.01, 1e-7)
    active = np.flatnonzero(np.abs(x) >= threshold)

    if active.size == 0:
        raise ValueError("No usable speech detected")

    x = x[active[0]:active[-1] + 1]

    # Limit analysis to five seconds.
    max_samples = int(MAX_DURATION_SECONDS * TARGET_RATE)

    if x.size > max_samples:
        x = x[:max_samples]

    # Require at least three seconds.
    min_samples = int(MIN_SPEECH_SECONDS * TARGET_RATE)

    if x.size < min_samples:
        raise ValueError(
            "Insufficient usable audio: minimum is 3 seconds"
        )

    # Peak normalization with headroom.
    peak = float(np.max(np.abs(x)))

    if peak < 1e-8:
        raise ValueError("PCM audio is silent")

    x = (x / peak) * 0.95
    x = np.asarray(x, dtype=np.float32)

    if not np.all(np.isfinite(x)):
        raise ValueError("Prepared audio contains invalid samples")

    return x


def _frame_signal(x, frame_size=400, hop_size=160):
    """Split audio into overlapping frames using a Hann window."""

    x = np.asarray(x, dtype=np.float64)

    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("Expected finite mono audio")

    if x.size < frame_size:
        raise ValueError("Audio is too short for feature extraction")

    frames = np.lib.stride_tricks.sliding_window_view(
        x, frame_size
    )

    frames = frames[::hop_size]

    window = np.hanning(frame_size)

    return frames * window


def _spectral_features(x):
    """Return 32 statistics from 16 logarithmic spectral bands."""

    frames = _frame_signal(x)

    spectrum = np.abs(np.fft.rfft(frames, axis=1)) ** 2

    frequencies = np.fft.rfftfreq(
        400, d=1 / TARGET_RATE
    )

    edges = np.geomspace(100, TARGET_RATE / 2, 17)

    energies = []

    for i in range(16):

        mask = (
            (frequencies >= edges[i])
            & (frequencies < edges[i + 1])
        )

        if not np.any(mask):
            band_energy = np.zeros(len(frames))
        else:
            band_energy = np.mean(
                spectrum[:, mask], axis=1
            )

        energies.append(np.log1p(band_energy))

    energies = np.asarray(
        energies, dtype=np.float64
    ).T

    means = np.mean(energies, axis=0)
    stds = np.std(energies, axis=0)

    return np.concatenate((means, stds))


def _dmd_features(x):
    """Extract 32 deterministic real-valued DMD eigenvalue features."""

    frames = _frame_signal(x)

    frame_data = frames.T

    # Stack eight consecutive frames.
    block_size = 8

    columns = frame_data.shape[1] - block_size

    if columns < 2:
        raise ValueError("Insufficient frames for DMD")

    hankel = np.vstack([
        frame_data[:, i:i + columns]
        for i in range(block_size)
    ])

    # Adjacent snapshot matrices.
    X = hankel[:, :-1]
    Y = hankel[:, 1:]

    try:
        U, singular_values, Vh = np.linalg.svd(
            X, full_matrices=False
        )
    except np.linalg.LinAlgError as exc:
        raise ValueError("DMD decomposition failed") from exc

    result = np.zeros(32, dtype=np.float64)

    if singular_values.size == 0:
        return result

    if not np.all(np.isfinite(singular_values)):
        raise ValueError("Invalid DMD singular values")

    largest = singular_values[0]

    if largest <= 1e-12:
        return result

    # Discard numerically insignificant singular values.
    tolerance = max(largest * 1e-8, 1e-12)

    rank = min(
        int(np.sum(singular_values > tolerance)),
        16
    )

    if rank == 0:
        return result

    Ur = U[:, :rank]
    Sr = singular_values[:rank]
    Vr = Vh[:rank, :].conj().T

    # Reduced-order DMD operator.
    Atilde = (
        Ur.conj().T
        @ Y
        @ Vr
        @ np.diag(1.0 / Sr)
    )

    try:
        eigenvalues = np.linalg.eigvals(Atilde)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "DMD eigenvalue calculation failed"
        ) from exc

    if not np.all(np.isfinite(eigenvalues)):
        raise ValueError("DMD produced non-finite eigenvalues")

    # Deterministic ordering:
    # descending magnitude, followed by phase.
    order = np.lexsort((
        np.angle(eigenvalues),
        -np.abs(eigenvalues)
    ))

    eigenvalues = eigenvalues[order][:16]

    count = len(eigenvalues)

    # First 16: real components.
    # Next 16: imaginary components.
    # Missing modes remain zero-padded.
    result[:count] = eigenvalues.real
    result[16:16 + count] = eigenvalues.imag

    return result


def features(x):
    """Return exactly 64 finite float32 features from prepared 16 kHz audio."""

    try:
        x = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "Audio must contain numeric samples"
        ) from exc

    if x.ndim != 1:
        raise ValueError("Expected mono audio")

    if x.size < int(MIN_SPEECH_SECONDS * TARGET_RATE):
        raise ValueError("Audio must contain at least 3 seconds")

    if not np.all(np.isfinite(x)):
        raise ValueError("Audio contains non-finite values")

    if np.max(np.abs(x)) < 1e-8:
        raise ValueError("Audio is silent")

    # 32 spectral features.
    spectral = _spectral_features(x)

    # 32 DMD features.
    dmd = _dmd_features(x)

    result = np.concatenate((spectral, dmd))

    result = np.asarray(result, dtype=np.float32)

    if result.shape != (64,):
        raise ValueError(
            "Feature extraction did not return 64 values"
        )

    if not np.all(np.isfinite(result)):
        raise ValueError(
            "Feature extraction produced non-finite values"
        )

    return result
