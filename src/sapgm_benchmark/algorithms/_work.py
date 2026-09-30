"""Explicit, non-overlapping algorithm-stage counts for experiment reporting.

Accepted/null classifications are annotations, never added to event totals.
Primitive oracle calls and numerical QP iterations are separate work measures.
"""

from collections import Counter


class WorkLimit(RuntimeError):
    pass


class WorkCounter:
    def __init__(self, limit=None):
        if limit is not None and (int(limit) != limit or limit < 1):
            raise ValueError("max_total_steps must be a positive integer or None")
        self.limit = limit
        self.events = Counter()
        self.total = 0

    def step(self, event):
        if self.limit is not None and self.total >= self.limit:
            raise WorkLimit("total_step_budget")
        self.events[event] += 1
        self.total += 1

    def try_step(self, event):
        if self.limit is not None and self.total >= self.limit:
            return False
        self.step(event)
        return True

    def report(self):
        return {"total_steps": self.total, "step_counts": dict(self.events), "total_step_limit": self.limit}
