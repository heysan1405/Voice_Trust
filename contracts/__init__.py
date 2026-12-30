"""Shared result format only. This module performs no biometric inference."""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class Result:
    status: str
    score: float | None
    spoof: str
    model: str

    def __post_init__(self):
        if self.status not in ("match", "no_match", "unverified", "suspected_spoof"):
            raise ValueError("Unknown status")
        if self.spoof not in ("clear", "suspect", "unknown"):
            raise ValueError("Unknown spoof result")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Missing model version")
        if self.score is not None and (type(self.score) not in (float, int)
                or not isfinite(self.score) or not -1 <= self.score <= 1):
            raise ValueError("Expected a finite cosine score in [-1, 1]")
        if self.status in ("match", "no_match") and (
                self.score is None or self.spoof != "clear"):
            raise ValueError("A completed comparison needs a score and clear spoof check")
        if (self.status == "suspected_spoof") != (self.spoof == "suspect"):
            raise ValueError("Inconsistent spoof status")
