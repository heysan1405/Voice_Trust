"""Audio preparation and feature extraction for VoiceTrust."""

import math

import numpy as np
from scipy.signal import resample_poly


TARGET_RATE = 16000
MAX_DURATION_SECONDS = 5.0
MIN_SPEECH_SECONDS = 3.0

_FRAME_SIZE = 400
_HOP_SIZE = 160
_DMD_BLOCK_SIZE = 8
_DMD_MAX_RANK = 16


def _validate_variable_audio(x):
    """Reject silent and effectively constant audio."""
    peak = float(np.max(np.abs(x)))

    if peak < 1e-8:
        raise ValueError("PCM audio is silent")

    if float(np.std(x)) < max(peak * 1e-5, 1e-8):
        raise ValueError("PCM audio is constant or has insufficient variation")


def _active_duration(x):
    """Estimate active audio duration using short-time RMS.

    This is an energy-based activity check, not a speech recognizer.
    Overlapping frame coverage is merged, and a final frame is anchored
    at the end of the signal so continuous audio is not under-counted.
    """
    frame_size = _FRAME_SIZE
    hop_size = _HOP_SIZE

    if x.size < frame_size:
        return 0.0

    last_start = x.size - frame_size
    starts = np.arange(0, last_start + 1, hop_size, dtype=np.int64)

    if starts[-1] != last_start:
        starts = np.append(starts, last_start)

    windows = np.lib.stride_tricks.sliding_window_view(
        x, frame_size
    )
    frames = windows[starts]

    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak_rms = float(np.max(rms))

    if peak_rms < 1e-8:
        return 0.0

    threshold = max(peak_rms * 0.05, 1e-7)
    active_starts = starts[rms >= threshold]

    if active_starts.size == 0:
        return 0.0

    covered_samples = 0
    current_start = int(active_starts[0])
    current_end = current_start + frame_size

    for start_value in active_starts[1:]:
        start = int(start_value)
        end = start + frame_size

        if start <= current_end:
            current_end = max(current_end, end)
        else:
            covered_samples += current_end - current_start
            current_start = start
            current_end = end

    covered_samples += current_end - current_start
    return min(covered_samples, x.size) / TARGET_RATE


def prepare(pcm, rate):
    """Prepare decoded mono PCM as finite float32 samples at 16 kHz.

    Reject invalid, non-finite, silent, constant and insufficiently
    active audio. Remove low-energy edge regions, resample and normalize.

    At least 3 seconds of estimated active audio are required.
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

    _validate_variable_audio(x)

    divisor = math.gcd(int(rate), TARGET_RATE)
    up = TARGET_RATE // divisor
    down = int(rate) // divisor

    if rate != TARGET_RATE:
        x = resample_poly(x, up, down)

    if not np.all(np.isfinite(x)):
        raise ValueError("Resampling produced invalid samples")

    _validate_variable_audio(x)

    # Truncate before checking activity so the estimate matches the
    # exact analysis window that will be returned to the caller.
    max_samples = int(MAX_DURATION_SECONDS * TARGET_RATE)
    x = x[:max_samples]
    _validate_variable_audio(x)

    if _active_duration(x) < MIN_SPEECH_SECONDS:
        raise ValueError("Insufficient active audio: minimum is 3 seconds")

    peak = float(np.max(np.abs(x)))
    edge_threshold = max(peak * 0.01, 1e-7)
    active = np.flatnonzero(np.abs(x) >= edge_threshold)

    if active.size == 0:
        raise ValueError("No usable audio detected")

    x = x[active[0]:active[-1] + 1]

    # Trimming can leave a constant or otherwise unusable segment even
    # when the original recording varied, so validate the final slice.
    _validate_variable_audio(x)

    peak = float(np.max(np.abs(x)))
    x = np.asarray((x / peak) * 0.95, dtype=np.float32)

    if not np.all(np.isfinite(x)):
        raise ValueError("Prepared audio contains non-finite samples")

    return x


def _frame_signal(x, frame_size=_FRAME_SIZE, hop_size=_HOP_SIZE):
    """Split audio into overlapping frames using a Hann window."""
    x = np.asarray(x, dtype=np.float64)

    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("Expected finite mono audio")

    if x.size < frame_size:
        raise ValueError("Audio is too short for feature extraction")

    frames = np.lib.stride_tricks.sliding_window_view(
        x, frame_size
    )[::hop_size]

    return frames * np.hanning(frame_size)


def _spectral_features(x):
    """Return 32 statistics from 16 logarithmic spectral bands."""
    frames = _frame_signal(x)

    spectrum = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    frequencies = np.fft.rfftfreq(
        _FRAME_SIZE, d=1 / TARGET_RATE
    )
    edges = np.geomspace(100, TARGET_RATE / 2, 17)

    energies = []

    for i in range(16):
        if i == 15:
            mask = (
                (frequencies >= edges[i])
                & (frequencies <= edges[i + 1])
            )
        else:
            mask = (
                (frequencies >= edges[i])
                & (frequencies < edges[i + 1])
            )

        if not np.any(mask):
            band_energy = np.zeros(len(frames))
        else:
            band_energy = np.mean(spectrum[:, mask], axis=1)

        energies.append(np.log1p(band_energy))

    energies = np.asarray(energies, dtype=np.float64).T

    return np.concatenate((
        np.mean(energies, axis=0),
        np.std(energies, axis=0)
    ))


def _dmd_features(x):
    """Extract 32 deterministic real-valued DMD eigenvalue features."""
    frames = _frame_signal(x)
    frame_data = frames.T

    block_size = _DMD_BLOCK_SIZE
    frame_count = frame_data.shape[1]

    # A block Hankel matrix with block_size rows of frame snapshots.
    columns = frame_count - block_size + 1

    if columns < 3:
        raise ValueError("Insufficient frames for DMD")

    hankel = np.vstack([
        frame_data[:, i:i + columns]
        for i in range(block_size)
    ])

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

    largest = float(singular_values[0])

    if largest <= 0:
        return result

    # The standard dimension-scaled tolerance can sit directly on
    # round-off singular values for phase-aligned periodic signals.
    # A modest safety factor makes numerical rank stable across phases.
    tolerance = (
        10.0
        * max(X.shape)
        * np.finfo(singular_values.dtype).eps
        * largest
    )

    rank = min(
        int(np.count_nonzero(singular_values > tolerance)),
        _DMD_MAX_RANK
    )

    if rank == 0:
        return result

    Ur = U[:, :rank]
    Sr = singular_values[:rank]
    Vr = Vh[:rank, :].conj().T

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

    # Quantize magnitude only for tie-breaking: conjugate eigenvalues
    # can differ by a few floating-point ulps across signal phases.
    magnitude_key = np.round(np.abs(eigenvalues), decimals=12)
    order = np.lexsort((
        eigenvalues.imag,
        eigenvalues.real,
        np.angle(eigenvalues),
        -magnitude_key
    ))

    eigenvalues = eigenvalues[order][:_DMD_MAX_RANK]
    count = len(eigenvalues)

    result[:count] = eigenvalues.real
    result[16:16 + count] = eigenvalues.imag

    return result


def features(x):
    """Return exactly 64 finite float32 features from prepared 16 kHz audio."""
    try:
        x = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Audio must contain numeric samples") from exc

    if x.ndim != 1:
        raise ValueError("Expected mono audio")

    if x.size < int(MIN_SPEECH_SECONDS * TARGET_RATE):
        raise ValueError("Audio must contain at least 3 seconds")

    if not np.all(np.isfinite(x)):
        raise ValueError("Audio contains non-finite values")

    _validate_variable_audio(x)

    spectral = _spectral_features(x)
    dmd = _dmd_features(x)

    result = np.asarray(
        np.concatenate((spectral, dmd)),
        dtype=np.float32
    )

    if result.shape != (64,):
        raise ValueError("Feature extraction did not return 64 values")

    if not np.all(np.isfinite(result)):
        raise ValueError("Feature extraction produced non-finite values")

    return result
