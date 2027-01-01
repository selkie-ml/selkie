"""Admission control for checks, with separate compile and shape limits."""
import math
import os
import time
from types import MappingProxyType

from .types import Tier, TierBudget


TIER_BUDGETS = MappingProxyType({
    Tier.QUICK: (TierBudget(45., 30., 3, 0, 0., 12, 1., 1.5, .5, 3) if os.name == "nt" else
                 TierBudget(30., 12., 3, 0, 0., 12, 1., 1.5, .5, 3)),
    Tier.STANDARD: TierBudget(90., 40., 12, 2, 8., 64, 5., 5., 1., 8),
    Tier.EXHAUSTIVE: TierBudget(600., 270., 64, 8, 60., 512, 30., 30., 2., 32),
})


class BudgetGovernor:
    def __init__(self, tier_budget, *, clock=time.monotonic, wall_override_s=None,
                 max_new_compiles_override=None):
        self.budget = tier_budget
        self.clock = clock
        wall = tier_budget.wall_s if wall_override_s is None else wall_override_s
        self.max_new_compiles = (tier_budget.max_new_compiles if max_new_compiles_override is None
                                 else max_new_compiles_override)
        if not math.isfinite(wall) or wall < 0 or self.max_new_compiles < 0:
            raise ValueError("invalid wall or compilation limit")
        self.start = clock()
        self.deadline = self.start + wall
        self.compile_count = self.extra_static_shapes = 0
        self.compile_s = self.extra_static_s = 0.
        self.skipped = []

    def remaining_s(self):
        return max(0., self.deadline - self.clock())

    def remaining_for_checks_s(self):
        return max(0., self.remaining_s() - self.budget.shrink_reserve_s
                   - self.budget.report_reserve_s)

    def can_start_check(self, est_s=0., needs_compile=False, is_extra_static=False):
        remaining = self.remaining_for_checks_s()
        if not 0 <= est_s <= remaining or remaining == 0:
            return False
        if needs_compile and (self.compile_count >= self.max_new_compiles
                              or self.compile_s >= self.budget.compile_s
                              or self.compile_s + est_s > self.budget.compile_s):
            return False
        if is_extra_static and (self.extra_static_shapes >= self.budget.extra_static_shapes
                                or self.extra_static_s >= self.budget.extra_static_s
                                or self.extra_static_s + est_s > self.budget.extra_static_s):
            return False
        return True

    def record_compile(self, elapsed_s, *, count=1):
        if type(count) is not int or count < 1:
            raise ValueError("invalid compile count")
        self.compile_s += _duration(elapsed_s)
        self.compile_count += count
        if self.compile_s > self.budget.compile_s or self.compile_count > self.max_new_compiles:
            self.mark_skipped("compile budget exceeded")

    def record_extra_static(self, elapsed_s):
        self.extra_static_s += _duration(elapsed_s)
        self.extra_static_shapes += 1
        if (self.extra_static_s > self.budget.extra_static_s
                or self.extra_static_shapes > self.budget.extra_static_shapes):
            self.mark_skipped("extra static budget exceeded")

    def mark_skipped(self, reason):
        self.skipped.append(reason)


def _duration(seconds):
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("expected nonnegative finite elapsed time")
    return seconds
