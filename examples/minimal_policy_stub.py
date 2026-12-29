#!/usr/bin/env python3
"""Minimal 30-line example: implementing & verifying a custom `CausalPolicyModel` stub."""

from __future__ import annotations

import numpy as np

from opentrade_protocol import (
    CausalObservation,
    CausalPolicyModel,
    PolicyDecision,
    verify_policy_compliance,
)


class MinimalEqualWeightStub(CausalPolicyModel):
    """Trivial protocol-compliance stub (NOT a trading strategy)."""

    model_id = "minimal_equal_weight_stub"

    def act(self, obs: CausalObservation) -> PolicyDecision:
        n = obs.num_assets
        w = np.zeros(n, dtype=np.float32)
        valid_idx = np.flatnonzero(obs.asset_valid)
        if valid_idx.size >= 2:
            half = valid_idx.size // 2
            w[valid_idx[:half]] = 0.25 / half
            w[valid_idx[half : 2 * half]] = -0.25 / half
        return PolicyDecision(
            decision_ts_ms=obs.decision_ts_ms,
            symbols=obs.symbols,
            target_weights=w,
            confidence=np.full(n, 0.5, dtype=np.float32),
            order_style=np.zeros(n, dtype=np.float32),
            limit_offset_bp=np.full(n, 10.0, dtype=np.float32),
            sl_pct=np.full(n, 0.10, dtype=np.float32),
            tp_pct=np.full(n, 0.15, dtype=np.float32),
            value_est=0.0,
            model_id=self.model_id,
        )


if __name__ == "__main__":
    rep = verify_policy_compliance(MinimalEqualWeightStub())
    print(f"Compliance: passed={rep.passed} universes={rep.tested_universes} max_diff={rep.max_future_corruption_diff:.1e}")
    assert rep.passed
