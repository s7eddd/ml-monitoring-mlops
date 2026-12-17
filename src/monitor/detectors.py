"""Streaming concept drift detection with the Page Hinkley test.

The detector watches the model's absolute error one observation at a time and
raises an alarm when the running error climbs well above its historical mean.
"""
from __future__ import annotations


class PageHinkley:
    def __init__(self, delta: float = 5.0, threshold: float = 2500.0, min_samples: int = 48):
        self.delta = delta
        self.threshold = threshold
        self.min_samples = min_samples
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.cumulative = 0.0
        self.minimum = 0.0

    def update(self, value: float) -> bool:
        """Add one observation. Returns True when drift is detected."""
        self.n += 1
        self.mean += (value - self.mean) / self.n
        self.cumulative += value - self.mean - self.delta
        self.minimum = min(self.minimum, self.cumulative)
        return self.n >= self.min_samples and (self.cumulative - self.minimum) > self.threshold
