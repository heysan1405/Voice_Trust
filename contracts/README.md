# Interface agreement v1

Only the result type is implemented. The following Python interfaces are the proposed boundaries.

- A supplies signal_math.pipeline.prepare(pcm, rate) -> x, mono float32 at 16000 Hz, and signal_math.pipeline.features(x) -> 64 finite float32 values. Reject inadequate speech. A also supplies signal_math.policy.decide(score, threshold, spoof, model) -> Result. Only clear plus score >= a calibrated threshold permits match. Use unverified for a missing check and flag suspected spoofing separately.
- B supplies speaker.engine.enroll(clips) -> template and speaker.engine.verify(x, template) -> Result. Clips are a list of prepared arrays. Templates are opaque and versioned. B calls A's features for the hybrid and A's decision policy for the final result. Use a frozen ECAPA baseline first. Keep the spoof detector independent.
- C handles authorised access, decoding WebRTC audio into mono samples and calling prepare before enroll or verify. Bind the remote stream to the server-side session and organisation. Never accept a client-supplied match verdict.
- Result fields are status, score, spoof and model. score is cosine similarity or null. See contracts/__init__.py. Display names only to authorised recipients after a match. UI fixtures must be visibly labelled DEMO and must never grant access.
