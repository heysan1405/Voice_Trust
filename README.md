# VoiceTrust | Organizational voice identity verification

S4Math research prototype. We will compare ECAPA-TDNN speaker verification with a hybrid that adds Fourier and Hankel-DMD features on the same trials. The prototype will use consented app-to-app WebRTC calls.

## First run

Use Python 3.11. From the repository root, install the signal-processing dependencies and run the test suite:

```bash
python -m pip install -r signal_math/requirements.txt
python -m unittest discover -s tests -v
```

The requirements file installs NumPy and SciPy, which are used by the signal-processing pipeline and evaluation utilities. The tests exercise the repository's current contracts and signal-math functionality. Speech-model weights, account management and calling are separate project work.

| Owner | First branch | Deliverable |
|---|---|---|
| A | feat/audio-features | Audio processing, spectral and DMD features, evaluation |
| B | feat/speaker-baseline | Speaker embeddings, fusion, spoof checks, inference |
| C | feat/call-demo | Organisation membership, WebRTC, API and interface |

See [AGENTS.md](AGENTS.md) and [the interface agreement](contracts/README.md). Use one topic branch per task and have a teammate review each pull request. Place all private inputs under the ignored private/ directory. Check the staged diff before every commit. Never publish audio, voiceprints, credentials or identifiable employee data.
