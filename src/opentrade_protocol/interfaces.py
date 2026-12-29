"""Abstract Model, Feed, and Broker Interfaces + Strictly-Causal Historical Bar Feed."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

import numpy as np

from .schema import (
    AccountSnapshot,
    CANONICAL_ACCOUNT_CHANNELS,
    CANONICAL_GLOBAL_CHANNELS,
    CANONICAL_MARKET_CHANNELS,
    CANONICAL_PORTFOLIO_CHANNELS,
    CausalObservation,
    ContractSpec,
    OrderIntent,
    OrderReceipt,
    PolicyDecision,
)


class CausalPolicyModel(ABC):
    """Any trading model (PyTorch, NumPy, JAX, ONNX, rule-based) implements this single contract."""

    model_id: str = "unnamed"

    @abstractmethod
    def act(self, obs: CausalObservation) -> PolicyDecision:
        """Infer target portfolio weights & execution preferences strictly from `obs` (<= t)."""
        ...


class FlatPolicy(CausalPolicyModel):
    """Always-flat cash baseline (valid risk-free protocol reference)."""

    model_id = "flat_cash"

    def act(self, obs: CausalObservation) -> PolicyDecision:
        return PolicyDecision.flat(obs, model_id=self.model_id)


class RandomControlPolicy(CausalPolicyModel):
    """Deterministic matched-gross random control for protocol verification & null benchmarking."""

    def __init__(self, gross_target: float = 1.60, seed: int = 0):
        self.gross_target = float(gross_target)
        self.seed = int(seed)
        self.model_id = f"random_ctrl_s{seed}"

    def act(self, obs: CausalObservation) -> PolicyDecision:
        N = obs.num_assets
        rng = np.random.default_rng((self.seed, int(obs.decision_ts_ms)))
        raw = rng.normal(0.0, 1.0, size=N).astype(np.float32)
        raw[~obs.asset_valid] = 0.0
        if np.any(obs.asset_valid):
            raw[obs.asset_valid] -= float(np.mean(raw[obs.asset_valid]))
        denom = float(np.sum(np.abs(raw)))
        w = (raw * (self.gross_target / denom)) if denom > 1e-8 else np.zeros(N, dtype=np.float32)
        return PolicyDecision(
            decision_ts_ms=obs.decision_ts_ms,
            symbols=obs.symbols,
            target_weights=w.astype(np.float32),
            confidence=np.full(N, 0.5, dtype=np.float32),
            order_style=np.zeros(N, dtype=np.float32),
            limit_offset_bp=np.full(N, 15.0, dtype=np.float32),
            sl_pct=np.full(N, 0.10, dtype=np.float32),
            tp_pct=np.full(N, 0.15, dtype=np.float32),
            value_est=0.0,
            model_id=self.model_id,
        )


class MarketFeed(ABC):
    """Exchange-agnostic strictly causal observation source."""

    @abstractmethod
    def current_ts_ms(self) -> int:
        ...

    @abstractmethod
    def get_contract_specs(self) -> Dict[str, ContractSpec]:
        ...

    @abstractmethod
    def build_observation(
        self,
        account: AccountSnapshot,
        cooldown_until_ms: Optional[Dict[str, int]] = None,
    ) -> CausalObservation:
        ...


class Broker(ABC):
    """Exchange-agnostic order execution & native protection interface."""

    @abstractmethod
    def get_account_snapshot(self) -> AccountSnapshot:
        ...

    @abstractmethod
    def submit_order(self, intent: OrderIntent) -> OrderReceipt:
        ...

    @abstractmethod
    def cancel_order(self, client_id: str, symbol: str) -> OrderReceipt:
        ...

    @abstractmethod
    def query_order(self, client_id: str, symbol: str) -> OrderReceipt:
        ...

    @abstractmethod
    def verify_or_attach_protection(
        self,
        symbol: str,
        side: int,
        qty: float,
        entry_price: float,
        sl_pct: float,
        tp_pct: float,
    ) -> Dict[str, object]:
        ...


class CausalBarFeed(MarketFeed):
    """Strictly monotonic bar-by-bar historical feed preventing future slicing by construction."""

    def __init__(
        self,
        *,
        symbols: Tuple[str, ...],
        ts_ms: np.ndarray,
        market_features: np.ndarray,
        feature_mask: np.ndarray,
        asset_valid: np.ndarray,
        global_ctx: np.ndarray,
        close_prices: np.ndarray,
        specs: Dict[str, ContractSpec],
        lookback: int = 32,
        start_idx: int = 31,
        end_idx: Optional[int] = None,
        market_channels: Tuple[str, ...] = CANONICAL_MARKET_CHANNELS,
        global_channels: Tuple[str, ...] = CANONICAL_GLOBAL_CHANNELS,
    ):
        T, N, _ = market_features.shape
        if lookback < 1:
            raise ValueError("lookback must be >= 1")
        if start_idx < lookback - 1 or start_idx >= T:
            raise ValueError(f"start_idx={start_idx} invalid for lookback={lookback}, T={T}")
        self._symbols = tuple(symbols)
        self._ts_ms = np.asarray(ts_ms, dtype=np.int64)
        self._market = np.asarray(market_features, dtype=np.float32)
        self._mask = np.asarray(feature_mask, dtype=bool)
        self._valid = np.asarray(asset_valid, dtype=bool)
        self._global = np.asarray(global_ctx, dtype=np.float32)
        self._close = np.asarray(close_prices, dtype=np.float64)
        self._specs = dict(specs)
        self._lookback = int(lookback)
        self._start_idx = int(start_idx)
        self._end_idx = int(T - 1 if end_idx is None else min(end_idx, T - 1))
        self._idx = self._start_idx
        self._market_channels = tuple(market_channels)
        self._global_channels = tuple(global_channels)
        self._median_min_notional = float(
            np.median([s.min_notional for s in self._specs.values()]) if self._specs else 5.0
        )

    @property
    def cursor(self) -> int:
        return self._idx

    @property
    def done(self) -> bool:
        return self._idx >= self._end_idx

    def reset(self, start_idx: Optional[int] = None) -> None:
        self._idx = self._start_idx if start_idx is None else int(start_idx)
        if self._idx < self._lookback - 1 or self._idx > self._end_idx:
            raise ValueError(f"Invalid reset index {self._idx}")

    def advance(self) -> int:
        if self._idx < self._end_idx:
            self._idx += 1
        return self._idx

    def current_ts_ms(self) -> int:
        return int(self._ts_ms[self._idx])

    def get_contract_specs(self) -> Dict[str, ContractSpec]:
        return dict(self._specs)

    def build_observation(
        self,
        account: AccountSnapshot,
        cooldown_until_ms: Optional[Dict[str, int]] = None,
    ) -> CausalObservation:
        t = self._idx
        s0 = t - self._lookback + 1
        ts_now = int(self._ts_ms[t])
        N = len(self._symbols)
        eq = max(float(account.equity), 1e-9)

        p_state = np.zeros((N, len(CANONICAL_PORTFOLIO_CHANNELS)), dtype=np.float32)
        gross_notl = 0.0
        net_notl = 0.0
        cd_map = cooldown_until_ms or {}
        bar_ms = int(self._ts_ms[t] - self._ts_ms[t - 1]) if t > 0 else 3_600_000
        bar_ms = max(bar_ms, 1)

        for i, sym in enumerate(self._symbols):
            pos = account.positions.get(sym)
            if pos is not None and pos.qty > 0.0:
                signed_notl = pos.side * pos.notional
                gross_notl += pos.notional
                net_notl += signed_notl
                p_state[i, 0] = float(np.clip(signed_notl / eq, -5.0, 5.0))
                p_state[i, 1] = float(np.clip(pos.unrealized_pnl / max(pos.notional, 1e-9), -1.0, 2.0))
                hold_bars = max(0.0, (ts_now - pos.opened_ts_ms) / float(bar_ms)) if pos.opened_ts_ms > 0 else 0.0
                p_state[i, 2] = float(min(hold_bars / 48.0, 2.0))
                if pos.sl_price is not None and pos.mark_price > 0.0:
                    d_sl = (pos.mark_price - pos.sl_price) / pos.mark_price if pos.side > 0 else (pos.sl_price - pos.mark_price) / pos.mark_price
                    p_state[i, 3] = float(np.clip(d_sl, -0.5, 1.0))
                if pos.tp_price is not None and pos.mark_price > 0.0:
                    d_tp = (pos.tp_price - pos.mark_price) / pos.mark_price if pos.side > 0 else (pos.mark_price - pos.tp_price) / pos.mark_price
                    p_state[i, 4] = float(np.clip(d_tp, -0.5, 1.0))
            in_cd = (ts_now < int(cd_map.get(f"{sym}:1", 0))) or (ts_now < int(cd_map.get(f"{sym}:-1", 0)))
            p_state[i, 5] = 1.0 if in_cd else 0.0

        cash_frac = float(np.clip(account.available_balance / eq, 0.0, 1.0))
        daily_dd = (
            max(0.0, (account.day_start_equity - eq) / max(account.day_start_equity, 1e-9))
            if account.day_start_equity > 0.0
            else 0.0
        )
        a_state = np.array(
            [
                cash_frac,
                float(np.clip(gross_notl / eq, 0.0, 10.0)),
                float(np.clip(net_notl / eq, -10.0, 10.0)),
                1.0 - cash_frac,
                float(np.clip(daily_dd, 0.0, 1.0)),
                float(np.log1p(max(eq, 0.0)) / 10.0),
                float(np.clip(self._median_min_notional / eq, 0.0, 5.0)),
            ],
            dtype=np.float32,
        )

        return CausalObservation(
            decision_ts_ms=ts_now,
            symbols=self._symbols,
            bar_close_ts_ms=self._ts_ms[s0 : t + 1].copy(),
            market_seq=self._market[s0 : t + 1].copy(),
            feature_mask=self._mask[s0 : t + 1].copy(),
            asset_valid=self._valid[t].copy(),
            global_ctx=self._global[s0 : t + 1].copy(),
            portfolio_state=p_state,
            account_state=a_state,
            reference_prices=self._close[t].copy(),
            market_channels=self._market_channels,
            global_channels=self._global_channels,
            portfolio_channels=CANONICAL_PORTFOLIO_CHANNELS,
            account_channels=CANONICAL_ACCOUNT_CHANNELS,
        )
