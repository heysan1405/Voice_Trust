# Person 3 (C) — WebRTC application and integration

First branch: `feat/call-demo`. Read the root AGENTS.md, contracts/README.md and contracts/__init__.py before editing. Own app/, tests/test_app*.py and docs/demo.md. Coordinate interface changes with A and B. Implement only the assigned milestone.

## First deliverable

1. Build a two-browser, one-to-one WebRTC audio demonstration. Request microphone permission and explicit participant consent before capture. Handle denial and hang-up. Stop tracks, close the connection and clear stale status on exit.
2. Render match, no_match, unverified and suspected_spoof from isolated fixtures in a clearly marked DEMO view. Simulated responses must never unlock access or display real employee details. Default live sessions to unverified.
3. Document startup, environment variables without secrets, and a two-browser test on localhost or HTTPS. Explain which parts are simulated.

## Integration milestones

- Implement authenticated accounts, organization creation and joining, admin approval, consent records, enrollment and deletion. Check membership, authorization and session identity on the server. Restrict signaling to approved peers. Protect versioned voice templates and keep them out of browser responses and logs.
- WebRTC signaling alone does not deliver audio to the backend. For the controlled demo, disclose the separate analysis upload and require consent from both peers. Bind a short remote-track window to the active session, validate size, duration and format, and decode to mono PCM. Treat browser-supplied audio as untrusted. Discard raw samples after processing.
- Call A's `signal_math.pipeline.prepare(pcm, rate)` for each clip. Pass enrollment clips to B's `speaker.engine.enroll(clips)`. For a call, resolve the remote employee and template server-side and call `speaker.engine.verify(x, template)`. Never accept client-supplied identity verdicts.
- Show directory details only after a live match for the current authorized peer. Missing checks, timeouts and unusable audio remain unverified. Discard late responses on hang-up, revocation or peer change. Do not use a match to authorize sensitive actions.

## Checks and handoff

From the root run `python -m unittest discover -s tests -v` plus applicable frontend tests. Check rejected membership, cross-organization access, denied microphone, revoked consent, timeout, stale results, deletion and a two-browser call. Report actual test results and distinguish capture time from processing latency. Use fictional identities, synthetic fixtures and sanitized screenshots.
