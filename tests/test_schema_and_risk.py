"""Unit tests for `opentrade-io-v1.0` Schema & RiskProjector guardrails."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from opentrade_protocol import (
    AccountSnapshot,
    CausalLeakageError,
    CausalObservation,
    ContractSpec,
    PolicyDecision,
    PositionSnapshot,
    RiskLimits,
    RiskProjector,
    round_floor_step,
)


def _make_obs(ts_ms: int = 100_000, bar_ts: list[int] | None = None, n_assets: int = 4) -> CausalObservation:
    if bar_ts is None:
        bar_ts = [ts_ms - 7_200_000, ts_ms - 3_600_000, ts_ms]
    L = len(bar_ts)
    syms = tuple(f"SYM{i}USDT" for i in range(n_assets))
    return CausalObservation(
        decision_ts_ms=ts_ms,
        symbols=syms,
        bar_close_ts_ms=np.asarray(bar_ts, dtype=np.int64),
        market_seq=np.zeros((L, n_assets, 16), dtype=np.float32),
        feature_mask=np.ones((L, n_assets, 16), dtype=bool),
        asset_valid=np.ones(n_assets, dtype=bool),
        global_ctx=np.zeros((L, 7), dtype=np.float32),
        portfolio_state=np.zeros((n_assets, 6), dtype=np.float32),
        account_state=np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.46, 0.05], dtype=np.float32),
        reference_prices=np.full(n_assets, 10.0, dtype=np.float64),
    )


class TestSchemaAndRisk(unittest.TestCase):
    def test_future_bar_timestamp_raises_causal_leakage_error(self) -> None:
        with self.assertRaises(CausalLeakageError):
            _make_obs(ts_ms=100_000, bar_ts=[90_000, 100_000, 100_001])

    def test_non_monotonic_timestamps_raise_causal_leakage_error(self) -> None:
        with self.assertRaises(CausalLeakageError):
            _make_obs(ts_ms=100_000, bar_ts=[95_000, 90_000, 100_000])

    def test_observation_arrays_are_immutable(self) -> None:
        obs = _make_obs()
        with self.assertRaises(ValueError):
            obs.market_seq[0, 0, 0] = 99.0

    def test_round_floor_never_upsizes_below_min_notional(self) -> None:
        self.assertAlmostEqual(round_floor_step(0.499, 0.1), 0.4)
        obs = _make_obs(n_assets=2)
        specs = {
            s: ContractSpec(s, tick_size=0.01, step_size=0.1, min_qty=0.1, max_qty=1000.0, min_notional=5.0)
            for s in obs.symbols
        }
        acct = AccountSnapshot(ts_ms=obs.decision_ts_ms, equity=10.0, wallet_balance=10.0, available_balance=10.0, day_start_equity=10.0)
        dec = PolicyDecision(
            decision_ts_ms=obs.decision_ts_ms,
            symbols=obs.symbols,
            target_weights=np.array([0.45, -0.45], dtype=np.float32),
            confidence=np.array([0.8, 0.8], dtype=np.float32),
            order_style=np.array([0.0, 0.0], dtype=np.float32),
            limit_offset_bp=np.array([10.0, 10.0], dtype=np.float32),
            sl_pct=np.array([0.10, 0.10], dtype=np.float32),
            tp_pct=np.array([0.15, 0.15], dtype=np.float32),
        )
        intents, audits = RiskProjector(RiskLimits()).project(dec, obs, acct, specs)
        self.assertEqual(len(intents), 0)
        self.assertTrue(all(a.constraint_reason == "BELOW_MIN_NOTIONAL_ZERO_UPSIZE" for a in audits))

    def test_no_single_step_reversal_flattens_first(self) -> None:
        obs = _make_obs(n_assets=2)
        specs = {
            s: ContractSpec(s, tick_size=0.01, step_size=0.1, min_qty=0.1, max_qty=1000.0, min_notional=5.0)
            for s in obs.symbols
        }
        pos = {"SYM0USDT": PositionSnapshot("SYM0USDT", side=1, qty=2.0, entry_price=10.0, mark_price=10.0, unrealized_pnl=0.0, notional=20.0)}
        acct = AccountSnapshot(ts_ms=obs.decision_ts_ms, equity=100.0, wallet_balance=100.0, available_balance=96.0, day_start_equity=100.0, positions=pos)
        dec = PolicyDecision(
            decision_ts_ms=obs.decision_ts_ms,
            symbols=obs.symbols,
            target_weights=np.array([-0.30, 0.30], dtype=np.float32),
            confidence=np.array([0.9, 0.9], dtype=np.float32),
            order_style=np.array([1.0, 1.0], dtype=np.float32),
            limit_offset_bp=np.array([0.0, 0.0], dtype=np.float32),
            sl_pct=np.array([0.10, 0.10], dtype=np.float32),
            tp_pct=np.array([0.15, 0.15], dtype=np.float32),
        )
        intents, _ = RiskProjector(RiskLimits()).project(dec, obs, acct, specs)
        s0_intents = [x for x in intents if x.symbol == "SYM0USDT"]
        self.assertEqual(len(s0_intents), 1)
        self.assertTrue(s0_intents[0].reduce_only)
        self.assertEqual(s0_intents[0].side, "SELL")
        self.assertAlmostEqual(s0_intents[0].qty, 2.0)

    def test_daily_dd_halt_blocks_new_risk_only(self) -> None:
        obs = _make_obs(n_assets=2)
        specs = {
            s: ContractSpec(s, tick_size=0.01, step_size=0.1, min_qty=0.1, max_qty=1000.0, min_notional=5.0)
            for s in obs.symbols
        }
        pos = {"SYM0USDT": PositionSnapshot("SYM0USDT", side=1, qty=2.0, entry_price=10.0, mark_price=10.0, unrealized_pnl=0.0, notional=20.0)}
        acct = AccountSnapshot(ts_ms=obs.decision_ts_ms, equity=85.0, wallet_balance=85.0, available_balance=81.0, day_start_equity=100.0, positions=pos)
        dec = PolicyDecision(
            decision_ts_ms=obs.decision_ts_ms,
            symbols=obs.symbols,
            target_weights=np.array([0.0, 0.30], dtype=np.float32),
            confidence=np.array([0.9, 0.9], dtype=np.float32),
            order_style=np.array([1.0, 1.0], dtype=np.float32),
            limit_offset_bp=np.array([0.0, 0.0], dtype=np.float32),
            sl_pct=np.array([0.10, 0.10], dtype=np.float32),
            tp_pct=np.array([0.15, 0.15], dtype=np.float32),
        )
        intents, audits = RiskProjector(RiskLimits()).project(dec, obs, acct, specs)
        self.assertEqual([x.symbol for x in intents], ["SYM0USDT"])
        self.assertTrue(intents[0].reduce_only)
        self.assertTrue(any(a.symbol == "SYM1USDT" and a.constraint_reason == "RISK_HALT_ACTIVE" for a in audits))


if __name__ == "__main__":
    unittest.main()
