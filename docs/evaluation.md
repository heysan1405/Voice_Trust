

# VoiceTrust – Signal Processing and Evaluation



## 1. Overview



This document describes the signal-processing pipeline, audio feature

extraction, verification decision policy and evaluation methodology

implemented for VoiceTrust.



The signal-processing module is responsible for preparing decoded

audio, extracting numerical features and applying safe verification

decisions using calibrated thresholds.



The module is implemented in Python using NumPy and SciPy.



## 2. Audio Preparation



Implementation: `signal_math/pipeline.py`



Function:



```python

prepare(pcm, rate)

```



### 2.1 Input requirements



- Input must be one-dimensional mono PCM audio.

- Samples must be numeric and finite.

- Sample rate must be a positive integer.

- Empty, silent and insufficient audio are rejected.

- At least 3 seconds of usable audio are required.



### 2.2 Processing stages



1\. Convert input samples to float64 for numerical processing.

2\. Validate dimensions and finite values.

3\. Reject effectively silent audio.

4\. Resample to 16 kHz using rational polyphase resampling.

5\. Remove low-energy regions at the beginning and end.

6\. Limit the analysis window to 5 seconds.

7\. Normalize the signal to a peak amplitude of 0.95.

8\. Return a finite mono float32 array.



### 2.3 Resampling



The target sampling frequency is:



\\\[

f_s = 16000 \\text{ Hz}

\\]



Polyphase resampling is used to perform anti-aliased sample-rate

conversion.



For example, an 8 kHz input is converted to 16 kHz.



### 2.4 Duration rule



The prepared audio must contain at least 3 seconds of usable samples.



The maximum analysis duration is 5 seconds.



The current implementation uses an amplitude-based edge-trimming

method. It is not a dedicated voice activity detector and does not

guarantee that every retained sample contains speech.



## 3. Audio Framing



Audio is divided into overlapping frames before spectral analysis.



Parameters:



| Parameter | Value |

|---|---:|

| Sampling rate | 16,000 Hz |

| Frame size | 400 samples |

| Frame duration | 25 ms |

| Hop size | 160 samples |

| Hop duration | 10 ms |

| Window | Hann window |



The Hann window reduces spectral leakage at frame boundaries.



## 4. Spectral Feature Extraction



Function:



```python

_spectral_features(x)

```



The spectral feature extractor calculates 16 logarithmic frequency-band

energy statistics.



### 4.1 Power spectrum



For each frame, the real Fourier transform is calculated and converted

to power:



\\\[

P(k)=|X(k)|^2

\\]



### 4.2 Frequency bands



The frequency range from 100 Hz to 8 kHz is divided into 16

logarithmically spaced bands.



For each band, the mean spectral power is calculated and transformed

using:



\\\[

E_i=\\log(1+\\text{BandPower}_i)

\\]



### 4.3 Statistical features



For every band, two statistics are calculated:



- Mean log-energy across frames.

- Standard deviation of log-energy across frames.



Therefore:



\\\[

16 \\times 2 = 32

\\]



The spectral feature vector contains 32 values.



## 5. Dynamic Mode Decomposition



Function:



```python

_dmd_features(x)

```



Dynamic Mode Decomposition (DMD) is used to extract temporal

dynamical characteristics from the framed audio.



### 5.1 Hankel matrix construction



Eight consecutive frames are stacked to construct a block

Hankel-style data matrix.



Adjacent columns form two snapshot matrices:



\\\[

X=\[x_1,x_2,\\ldots,x_{m-1}]

\\]



\\\[

Y=\[x_2,x_3,\\ldots,x_m]

\\]



### 5.2 Singular Value Decomposition



The snapshot matrix is decomposed as:



\\\[

X=U\\Sigma V^T

\\]



A truncated decomposition retains at most 16 significant

singular directions.



A relative singular-value tolerance is used to avoid unstable

calculations involving very small singular values.



### 5.3 Reduced DMD operator



The reduced-order operator is calculated as:



\\\[

\\widetilde A=U_r^T Y V_r \\Sigma_r^{-1}

\\]



Its eigenvalues are obtained using numerical eigenvalue

decomposition.



### 5.4 DMD feature vector



The eigenvalues are sorted deterministically by descending

magnitude and then phase.



At most 16 eigenvalues are retained.



The output contains:



- First 16 positions: real components.

- Next 16 positions: imaginary components.



Missing modes are zero-padded.



Therefore, the DMD feature vector contains 32 values.



## 6. Combined Feature Representation



Function:



```python

features(x)

```



The spectral and DMD representations are concatenated.



\\\[

F=\[F_{\\text{spectral}},F_{\\text{DMD}}]

\\]



| Feature group | Dimensions |

|---|---:|

| Spectral mean statistics | 16 |

| Spectral standard deviations | 16 |

| DMD real components | 16 |

| DMD imaginary components | 16 |

| \*\*Total\*\* | \*\*64\*\* |



Output requirements:



- Shape: `(64,)`

- Data type: `float32`

- All values must be finite.

- Input must be mono audio containing at least 3 seconds.



## 7. Verification Decision Policy



Implementation: `signal_math/policy.py`



Function:



```python

decide(score, threshold, spoof, model)

```



The policy converts speaker similarity and spoof-screening

information into a shared `contracts.Result`.



### 7.1 Decision conditions



| Condition | Result |

|---|---|

| Spoof screening is suspect | suspected_spoof |

| Spoof screening is unknown | unverified |

| Invalid or missing score | unverified |

| Missing or invalid threshold | unverified |

| Clear screening and score >= threshold | match |

| Clear screening and score < threshold | no_match |



### 7.2 Score validation



Both similarity score and calibrated threshold must be finite

numbers within:



\\\[

\-1 \\leq s \\leq 1

\\]



Boolean values are rejected.



Invalid scores produce an unverified result with a null score.



### 7.3 Threshold calibration



No universal threshold is hardcoded.



The threshold must be calibrated using validation data from the

speaker-verification system.



The final evaluation must keep training, validation and test

speakers disjoint.



The test set must not be used to select the decision threshold.



## 8. Software Testing



Tests are located in:



- `tests/test_math_pipeline.py`

- `tests/test_math_features.py`

- `tests/test_math_policy.py`

- `tests/test_contract.py`



### 8.1 Test coverage



Audio preparation tests cover:



- Valid 16 kHz input.

- 8 kHz resampling.

- Empty audio.

- Invalid sample rates.

- Boolean sample rates.

- Silent audio.

- Short audio.

- Stereo audio.

- NaN and infinite samples.



Feature extraction tests cover:



- Output shape and data type.

- Finite feature values.

- Constant synthetic signals.

- Two-tone synthetic signals.

- Repeatability.

- Invalid input rejection.



Decision-policy tests cover:



- Valid match.

- Valid no-match.

- Score equal to threshold.

- Suspected spoof.

- Unknown spoof screening.

- Missing and invalid scores.

- Missing and invalid thresholds.

- Boolean and out-of-range values.

- Missing model identifier.



### 8.2 Current software test result



Command:



```cmd

python -m unittest discover -s tests -v

```



Recorded result:



- Total tests: 39

- Passed: 39

- Failed: 0



These tests verify software behaviour on the tested inputs.

They do not establish biometric accuracy or resistance to spoofing.



## 9. Biometric Evaluation Methodology



The following experiments are required to evaluate the actual

speaker-verification system.



### 9.1 Feature comparison



Compare three configurations:



1\. ECAPA speaker embedding baseline.

2\. ECAPA + spectral features.

3\. ECAPA + spectral + DMD features.



All configurations must use identical trial lists and data splits.



### 9.2 Data separation



Use disjoint speakers for:



- Training.

- Validation.

- Testing.



Calibrate thresholds on validation data only.



Report test-set results without further threshold adjustment.



### 9.3 Evaluation metrics



\*\*False Acceptance Rate (FAR)\*\*



The proportion of impostor trials incorrectly accepted.



\\\[

FAR=\\frac{\\text{False Accepts}}{\\text{Impostor Trials}}

\\]



\*\*False Rejection Rate (FRR)\*\*



The proportion of genuine trials incorrectly rejected.



\\\[

FRR=\\frac{\\text{False Rejects}}{\\text{Genuine Trials}}

\\]



\*\*Equal Error Rate (EER)\*\*



The error rate at the operating point where FAR and FRR are

approximately equal.



\*\*Coverage\*\*



The proportion of trials that receive a completed decision

rather than an unverified outcome.



\*\*Latency\*\*



The time required to prepare audio, extract features and

complete verification.



### 9.4 Reporting



For every configuration, report:



- Number of genuine trials.

- Number of impostor trials.

- FAR.

- FRR.

- EER.

- Coverage.

- Average and percentile latency.

- Dataset and split details.



No biometric performance values should be reported until

the corresponding experiments have actually been conducted.



## 10. Limitations



1\. Amplitude-based trimming is not a full voice activity detector.

2\. Synthetic signal tests do not establish speaker identity accuracy.

3\. Spectral and DMD features require validation on real speaker data.

4\. The DMD representation is a numerical feature representation,

  not independently validated evidence of speaker identity.

5\. The decision policy depends on reliable spoof-screening output

  and calibrated thresholds.

6\. Spoof detection performance must be evaluated independently.

7\. Results may depend on recording devices, background noise,

  speaking conditions and dataset composition.



## 11. Future Improvements



- Add robust voice activity detection.

- Evaluate noise-resistant preprocessing.

- Compare additional spectral representations.

- Evaluate DMD rank and embedding choices.

- Conduct ablation studies.

- Evaluate real-world speaker verification performance.

- Measure spoof-detection performance using suitable attack datasets.

- Optimize processing latency.



## 12. Summary



The Person A signal-processing module provides:



- Validated mono audio preparation at 16 kHz.

- 32 spectral features.

- 32 DMD features.

- A combined 64-dimensional float32 representation.

- A safe verification decision policy.

- Automated tests for input validation, numerical behaviour

 and decision safety.



The current software test suite passes all 39 tests.

Real-world biometric evaluation remains a separate experimental

requirement.
