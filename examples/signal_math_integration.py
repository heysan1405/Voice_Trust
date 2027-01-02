
"""Run VoiceTrust signal processing on a genuine 5–10 second WAV recording."""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

# Make the project root importable when this script is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from signal_math.pipeline import prepare, features


def main():
    parser = argparse.ArgumentParser(
        description="Extract VoiceTrust features from a 5–10 second WAV recording."
    )

    parser.add_argument(
        "audio_file",
        help="Path to a 5–10 second mono WAV recording."
    )

    args = parser.parse_args()
    audio_path = Path(args.audio_file)

    if not audio_path.is_file():
        raise SystemExit(f"Audio file not found: {audio_path}")

    try:
        sample_rate, pcm = wavfile.read(audio_path)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Could not read WAV file: {exc}") from exc

    if pcm.ndim != 1:
        raise SystemExit(
            "Please provide a mono recording. Stereo audio is not supported."
        )

    duration = len(pcm) / sample_rate

    if not 4.9 <= duration <= 10.5:
        raise SystemExit(
            f"Recording must be between 5 and 10 seconds. "
            f"Received {duration:.2f} seconds."
        )

    try:
        prepared_audio = prepare(pcm, sample_rate)
        extracted_features = features(prepared_audio)

    except ValueError as exc:
        raise SystemExit(f"Audio processing failed: {exc}") from exc

    print("\nVoiceTrust integration successful!")
    print("-----------------------------------")
    print(f"Input file        : {audio_path}")
    print(f"Original rate     : {sample_rate} Hz")
    print(f"Original duration : {duration:.2f} seconds")
    print(f"Prepared samples  : {len(prepared_audio)}")
    print("Prepared rate     : 16000 Hz")
    print(f"Feature shape     : {extracted_features.shape}")
    print(f"Feature dtype     : {extracted_features.dtype}")
    print(
        f"All finite        : "
        f"{bool(np.isfinite(extracted_features).all())}"
    )


if __name__ == "__main__":
    main()
