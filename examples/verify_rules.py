"""Verify the documented MCM scoring example (synthetic 4-player case)."""
import os
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.q2_rule_comparison import eliminate_under_percentage, eliminate_under_rank

judges = np.array([30, 27, 24, 19])
fans = np.array([0.42, 0.06, 0.28, 0.24])
by_share, totals = eliminate_under_percentage(judges, fans)
by_rank, ranks = eliminate_under_rank(judges, fans)
np.testing.assert_allclose(totals, [0.72, 0.33, 0.52, 0.43])
np.testing.assert_array_equal(ranks, [2, 6, 5, 7])
assert (by_share, by_rank) == (1, 3)
print("percentage eliminated:", "ABCD"[by_share], "| rank eliminated:", "ABCD"[by_rank])
print("OK")
