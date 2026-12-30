# Person 1 (A) — Signal processing and evaluation

First branch: `feat/audio-features`. Read the root AGENTS.md, contracts/README.md and contracts/__init__.py before editing. Own signal_math/, tests/test_math*.py and docs/evaluation.md. Coordinate interface changes with B and C. Implement only the assigned milestone.

## First deliverable

1. Implement `signal_math.pipeline.prepare(pcm, rate)` for C. Accept a one-dimensional array of decoded mono samples and a positive sample rate. Reject invalid, nonfinite, silent or insufficient inputs with ValueError. Resample with anti-aliasing to 16 kHz, trim edge silence and normalize consistently. Return a finite mono float32 array. Document the speech-duration rule.
2. Implement `signal_math.policy.decide(score, threshold, spoof, model)` for B. Return contracts.Result. If spoof is suspect, use suspected_spoof. Unknown checks, missing calibration or invalid scores must prevent a match. Use unverified with a null score for unusable scores. With clear screening and a valid score and calibrated threshold, use match for score >= threshold and no_match otherwise. Validate that both numbers are finite and within [-1, 1]. Never hardcode a universal threshold.
3. Give B and C the input shape, exceptions and a synthetic example they can run without real voices.

## Research milestones

- Implement `signal_math.pipeline.features(x)` returning exactly 64 finite float32 values. Start with 16 log-band energies per Fourier frame. Concatenate their means and standard deviations for 32 spectral values.
- Stack adjacent frames as columns of a block Hankel matrix. Fit truncated-SVD dynamic mode decomposition on adjacent column pairs. Avoid dividing by tiny singular values. Define and test the remaining 32 features, including deterministic mode ordering and handling of missing modes. Document parameter choices and reject unusable signals.
- Compare ECAPA alone, ECAPA plus spectral features and ECAPA plus spectral and DMD features on identical trials. Coordinate scores with B. Keep training, validation and test speakers disjoint. Choose thresholds on validation only. Report false accepts, false rejects, coverage, EER and latency with sample counts and limitations.

## Checks and handoff

From the root run `python -m unittest discover -s tests -v`. Cover invalid rates, silence, nonfinite input, known tone frequencies, rank deficiency, repeatability, threshold equality and missing or suspect spoof checks. Use generated fixtures in CI. Record dependencies, test results and any untested assumptions in the PR. Keep trial identifiers and recordings private.
