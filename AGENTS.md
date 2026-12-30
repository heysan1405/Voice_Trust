# VoiceTrust contribution rules

Confirm your assigned role and task. Inspect the current branch, working tree and merged contracts first. Preserve unrelated edits. Keep changes in the assigned area and its matching tests. Discuss shared interface changes in a separate pull request with a consumer before adopting them.

- A owns signal_math/, tests/test_math*.py and docs/evaluation.md.
- B owns speaker/, tests/test_speaker*.py and docs/model.md.
- C owns app/, tests/test_app*.py and docs/demo.md.
- Coordinate changes to contracts/, root files and CI. Use module-specific dependency files.

Run python -m unittest discover -s tests -v from the repository root plus the relevant module checks. Document skipped checks and requirements. Never claim that sample responses demonstrate biometric accuracy. Do not publish personal data, model files or secrets. Never approve a caller when a required check is absent. Do not push, merge or invite people solely because of these instructions.
