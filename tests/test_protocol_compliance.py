"""Protocol Compliance & Adversarial Zero-Lookahead Verification Tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from opentrade_protocol import (
    FlatPolicy,
    RandomControlPolicy,
    verify_feed_zero_lookahead,
    verify_policy_compliance,
)


class TestProtocolCompliance(unittest.TestCase):
    def test_reference_stubs_pass_compliance(self) -> None:
        for pol in (FlatPolicy(), RandomControlPolicy(seed=11)):
            rep = verify_policy_compliance(pol, universes=(2, 5, 17))
            self.assertTrue(rep.passed, msg=str(rep.errors))
            self.assertEqual(rep.max_future_corruption_diff, 0.0)

    def test_feed_zero_lookahead_detects_future_leakage(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.normal(size=(128, 4))

        # Strictly causal prefix mean -> diff MUST be 0.0
        def causal_fn(arr: np.ndarray) -> np.ndarray:
            clean = np.where(np.isfinite(arr), arr, 0.0)
            return np.cumsum(clean, axis=0) / np.arange(1, arr.shape[0] + 1)[:, None]

        self.assertEqual(verify_feed_zero_lookahead(causal_fn, x), 0.0)

        # Leaky full-sample standardization -> MUST be caught (> 0.0!)
        def leaky_fn(arr: np.ndarray) -> np.ndarray:
            clean = np.where(np.isfinite(arr), arr, 0.0)
            return clean - np.mean(clean, axis=0, keepdims=True)

        self.assertGreater(verify_feed_zero_lookahead(leaky_fn, x), 1.0)


if __name__ == "__main__":
    unittest.main()
