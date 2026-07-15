"""Seed discipline. INVARIANT 5: hidden seeds never touch training or tuning.

``PUBLIC_SEEDS`` ship to the teams for self-checking. ``HIDDEN_SEEDS`` are used
exclusively by the final scoring run.

The two sets are disjoint by construction (asserted below) and drawn from
non-overlapping ranges so a team cannot stumble onto a hidden seed by scanning
upward from 0.

For the real event, move ``HIDDEN_SEEDS`` into a file that is not distributed
with the student kit. Keeping it here is a convenience for the dry-run only,
and ``tier_d/tests/test_invariants.py`` will still catch a training run that reads it.
"""

from __future__ import annotations

PUBLIC_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
HIDDEN_SEEDS: tuple[int, ...] = (101, 102, 103, 104, 105, 106, 107, 108, 109, 110)

N_TREES: int = 16
TRAIN_BUDGET_EPISODES: int = 3000

assert not (set(PUBLIC_SEEDS) & set(HIDDEN_SEEDS)), "INVARIANT 5: seed sets overlap"
