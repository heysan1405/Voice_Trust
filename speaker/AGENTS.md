# Person 2 (B) — Speaker models and verification

First branch: `feat/speaker-baseline`. Read the root AGENTS.md, contracts/README.md and contracts/__init__.py before editing. Own speaker/, tests/test_speaker*.py and docs/model.md. Coordinate interface changes with A and C. Implement only the assigned milestone.

## First deliverable

1. Implement a frozen ECAPA-TDNN encoder adapter. Accept A's prepared mono float32 audio at 16 kHz. Check the checkpoint's actual input requirements and embedding width. Document model source, revision, license, dependencies and a reproducible local run. Load weights once. Use an injected deterministic encoder in unit tests.
2. Implement `speaker.engine.enroll(clips)` on a list of prepared clips. Normalize valid embeddings, average them and normalize again. Reject insufficient clips and near-zero or nonfinite vectors. Return a versioned template opaque to C. Include preprocessing and model versions. Keep templates out of logs.
3. Implement `speaker.engine.verify(x, template)` returning contracts.Result. Require compatible versions and dimensions. Compute cosine similarity and pass the score, calibrated threshold, independent spoof result and model version to A's policy. Never accept a client-provided verdict. If dependencies are unavailable, return unverified or signal an explicit unavailable condition to C. Never fabricate a clear spoof check.

## Research milestones

- Establish a speaker-only baseline offline. Send pseudonymous trial scores to A privately. A similarity score is not a probability or proof of liveness.
- Add A's 64 features alongside the neural embedding. Fit any scaling only on training data. Compare normalized concatenation with a learned projection if data permit. Keep an option to omit DMD for the controlled comparison. Separate incompatible templates and calibrations. Document the loss, optimizer and training split if training occurs.
- Use a separate detector returning clear, suspect or unknown. Test replay and synthetic speech separately when authorized samples exist. If the detector needs different audio, agree on an input change before implementation.

## Checks and handoff

From the root run `python -m unittest discover -s tests -v`. Cover empty enrollment, invalid dimensions, version mismatch, identical vectors, missing weights or thresholds, and high similarity with suspect or unavailable screening. Keep weights and real recordings out of Git and CI. Report mock tests separately from real inference. Give C a minimal API example and A the score format.
