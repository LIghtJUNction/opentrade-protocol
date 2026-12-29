"""Universal Standardized Trading Protocol & Model I/O Schema (`opentrade-io-v1.0`).

Exchange-agnostic (Crypto Perps/Spot, Equities, FX, Commodities), timeframe-agnostic
(1m..1d), asset-count-agnostic (Arbitrary-N), and framework-agnostic (NumPy/PyTorch/JAX/ONNX).

Hard Causal Invariant:
  Every `CausalObservation` carries an explicit `decision_ts_ms` and `bar_close_ts_ms` array.
  Passing ANY bar with `bar_close_ts_ms > decision_ts_ms` raises `CausalLeakageError` immediately.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

SCHEMA_VERSION = "opentrade-io-v1.0"

CANONICAL_MARKET_CHANNELS: Tuple[str, ...] = (
    "log_ret_1",         # 0  [ODD]  1-bar causal log return
    "log_ret_6",         # 1  [ODD]  6-bar causal log return
    "log_ret_24",        # 2  [ODD]  24-bar causal log return
    "log_ret_72",        # 3  [ODD]  72-bar causal log return
    "vol_24",            # 4  [EVEN] 24-bar causal realized volatility
    "vol_72",            # 5  [EVEN] 72-bar causal realized volatility
    "hl_range_norm",     # 6  [EVEN] causal normalized high-low range
    "oc_body_norm",      # 7  [ODD]  causal normalized open-close body
    "log_vol_z",         # 8  [EVEN] causal rolling log-volume z-score
    "funding_24",        # 9  [ODD]  causal 24-bar cumulative funding/carry (mask=False if N/A)
    "funding_72_daily",  # 10 [ODD]  causal 72-bar daily-avg funding/carry (mask=False if N/A)
    "oi_log_chg_24",     # 11 [EVEN] causal 24-bar log open-interest change (mask=False if N/A)
    "oi_x_ret_24",       # 12 [ODD]  causal OI-return interaction (mask=False if N/A)
    "whale_ls_z",        # 13 [ODD]  causal top-account L/S z-score (mask=False if N/A)
    "whale_ls_chg_24",   # 14 [ODD]  causal 24-bar top-account L/S change (mask=False if N/A)
    "retail_ls_z",       # 15 [ODD]  causal retail-account L/S z-score (mask=False if N/A)
)

# Exact 1/P price-inversion parity signs (-1 = odd, +1 = even)
CANONICAL_MARKET_PARITY: Tuple[float, ...] = (
    -1.0, -1.0, -1.0, -1.0,
    +1.0, +1.0, +1.0,
    -1.0, +1.0,
    -1.0, -1.0,
    +1.0, -1.0,
    -1.0, -1.0, -1.0,
)

CANONICAL_GLOBAL_CHANNELS: Tuple[str, ...] = (
    "mkt_med_vol_72",
    "mkt_ret_24_mean",
    "mkt_ret_24_disp",
    "mkt_fund_24_mean",
    "valid_frac",
    "clock_sin_24",
    "clock_cos_24",
)

CANONICAL_GLOBAL_PARITY: Tuple[float, ...] = (+1.0, -1.0, +1.0, -1.0, +1.0, +1.0, +1.0)

CANONICAL_PORTFOLIO_CHANNELS: Tuple[str, ...] = (
    "cur_weight",
    "unrealized_pnl",
    "hold_bars_norm",
    "dist_to_sl",
    "dist_to_tp",
    "in_cooldown",
)

CANONICAL_ACCOUNT_CHANNELS: Tuple[str, ...] = (
    "cash_frac",
    "gross_exposure",
    "net_exposure",
    "margin_util",
    "daily_drawdown_pct",
    "log_equity_norm",
    "min_order_weight",
)


class CausalLeakageError(RuntimeError):
    """Raised whenever future data (`bar_close_ts_ms > decision_ts_ms`) is detected in an observation."""


@dataclass(frozen=True)
class ContractSpec:
    """Exchange-agnostic tradable instrument filter & execution specification."""

    symbol: str
    tick_size: float
    step_size: float
    min_qty: float
    max_qty: float
    min_notional: float
    maker_fee_bp: float = 2.0
    taker_fee_bp: float = 5.0
    max_leverage: float = 5.0
    maintenance_margin_rate: float = 0.01
    quote_asset: str = "USDT"
    venue: str = "generic"


@dataclass(frozen=True)
class PositionSnapshot:
    """Standardized point-in-time position record."""

    symbol: str
    side: int                # +1 long, -1 short
    qty: float               # positive quantity
    entry_price: float
    mark_price: float
    unrealized_pnl: float
    notional: float
    opened_ts_ms: int = 0
    sl_price: Optional[float] = None
    tp_price: Optional[float] = None


@dataclass(frozen=True)
class AccountSnapshot:
    """Standardized point-in-time account state."""

    ts_ms: int
    equity: float
    wallet_balance: float
    available_balance: float
    day_start_equity: float
    positions: Dict[str, PositionSnapshot] = field(default_factory=dict)
    valid: bool = True
    error: str = ""


@dataclass(frozen=True)
class CausalObservation:
    """Universal, strictly causal input frame passed to ANY trading/RL model."""

    decision_ts_ms: int
    symbols: Tuple[str, ...]
    bar_close_ts_ms: np.ndarray
    market_seq: np.ndarray
    feature_mask: np.ndarray
    asset_valid: np.ndarray
    global_ctx: np.ndarray
    portfolio_state: np.ndarray
    account_state: np.ndarray
    reference_prices: np.ndarray
    market_channels: Tuple[str, ...] = CANONICAL_MARKET_CHANNELS
    global_channels: Tuple[str, ...] = CANONICAL_GLOBAL_CHANNELS
    portfolio_channels: Tuple[str, ...] = CANONICAL_PORTFOLIO_CHANNELS
    account_channels: Tuple[str, ...] = CANONICAL_ACCOUNT_CHANNELS
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.validate()
        for arr in (
            self.bar_close_ts_ms,
            self.market_seq,
            self.feature_mask,
            self.asset_valid,
            self.global_ctx,
            self.portfolio_state,
            self.account_state,
            self.reference_prices,
        ):
            arr.setflags(write=False)

    def validate(self) -> None:
        if self.bar_close_ts_ms.ndim != 1 or len(self.bar_close_ts_ms) == 0:
            raise ValueError("bar_close_ts_ms must be a non-empty 1D array")
        if int(np.max(self.bar_close_ts_ms)) > int(self.decision_ts_ms):
            raise CausalLeakageError(
                f"CAUSAL VIOLATION: max bar_close_ts_ms ({int(np.max(self.bar_close_ts_ms))}) "
                f"> decision_ts_ms ({int(self.decision_ts_ms)})"
            )
        if len(self.bar_close_ts_ms) > 1 and np.any(np.diff(self.bar_close_ts_ms) < 0):
            raise CausalLeakageError("CAUSAL VIOLATION: bar_close_ts_ms is not monotonically non-decreasing")

        L = len(self.bar_close_ts_ms)
        N = len(self.symbols)
        if self.market_seq.ndim != 3 or self.market_seq.shape[:2] != (L, N):
            raise ValueError(f"market_seq must have shape ({L}, {N}, F_m), got {self.market_seq.shape}")
        if self.feature_mask.shape != self.market_seq.shape:
            raise ValueError(f"feature_mask shape {self.feature_mask.shape} != market_seq {self.market_seq.shape}")
        if self.asset_valid.shape != (N,):
            raise ValueError(f"asset_valid must have shape ({N},), got {self.asset_valid.shape}")
        if self.global_ctx.ndim != 2 or self.global_ctx.shape[0] != L:
            raise ValueError(f"global_ctx must have shape ({L}, F_g), got {self.global_ctx.shape}")
        if self.portfolio_state.ndim != 2 or self.portfolio_state.shape[0] != N:
            raise ValueError(f"portfolio_state must have shape ({N}, F_p), got {self.portfolio_state.shape}")
        if self.account_state.ndim != 1:
            raise ValueError(f"account_state must be 1D, got {self.account_state.shape}")
        if self.reference_prices.shape != (N,):
            raise ValueError(f"reference_prices must have shape ({N},), got {self.reference_prices.shape}")
        if not np.all(np.isfinite(self.market_seq)):
            raise ValueError("market_seq contains NaN/Inf; encode missing entries as 0.0 with feature_mask=False")
        if not np.all(np.isfinite(self.global_ctx)) or not np.all(np.isfinite(self.portfolio_state)) or not np.all(np.isfinite(self.account_state)):
            raise ValueError("global_ctx / portfolio_state / account_state contains NaN/Inf")

    @property
    def seq_len(self) -> int:
        return int(self.market_seq.shape[0])

    @property
    def num_assets(self) -> int:
        return int(self.market_seq.shape[1])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "decision_ts_ms": int(self.decision_ts_ms),
            "symbols": list(self.symbols),
            "bar_close_ts_ms": self.bar_close_ts_ms.tolist(),
            "market_channels": list(self.market_channels),
            "global_channels": list(self.global_channels),
            "portfolio_channels": list(self.portfolio_channels),
            "account_channels": list(self.account_channels),
            "market_seq": self.market_seq.tolist(),
            "feature_mask": self.feature_mask.tolist(),
            "asset_valid": self.asset_valid.tolist(),
            "global_ctx": self.global_ctx.tolist(),
            "portfolio_state": self.portfolio_state.tolist(),
            "account_state": self.account_state.tolist(),
            "reference_prices": self.reference_prices.tolist(),
        }


@dataclass(frozen=True)
class PolicyDecision:
    """Universal, exchange-agnostic model output frame."""

    decision_ts_ms: int
    symbols: Tuple[str, ...]
    target_weights: np.ndarray        # (N,) float32: signed notional / equity (0.0 = flat/cash)
    confidence: np.ndarray            # (N,) float32 in [0, 1]
    order_style: np.ndarray           # (N,) float32 in [0, 1] (0=passive maker, 1=market/aggressive)
    limit_offset_bp: np.ndarray       # (N,) float32 >= 0 (passive quote offset in bps)
    sl_pct: np.ndarray                # (N,) float32 > 0 (requested stop-loss distance)
    tp_pct: np.ndarray                # (N,) float32 > 0 (requested take-profit distance)
    value_est: Optional[float] = None
    model_id: str = "unnamed"
    aux: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        N = len(self.symbols)
        for name, arr in (
            ("target_weights", self.target_weights),
            ("confidence", self.confidence),
            ("order_style", self.order_style),
            ("limit_offset_bp", self.limit_offset_bp),
            ("sl_pct", self.sl_pct),
            ("tp_pct", self.tp_pct),
        ):
            if arr.shape != (N,):
                raise ValueError(f"{name} must have shape ({N},), got {arr.shape}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains non-finite values")
            arr.setflags(write=False)
        if np.any(self.confidence < -1e-6) or np.any(self.confidence > 1.0 + 1e-6):
            raise ValueError("confidence must lie in [0, 1]")
        if np.any(self.order_style < -1e-6) or np.any(self.order_style > 1.0 + 1e-6):
            raise ValueError("order_style must lie in [0, 1]")
        if np.any(self.limit_offset_bp < -1e-6):
            raise ValueError("limit_offset_bp must be non-negative")
        if np.any(self.sl_pct <= 0.0) or np.any(self.tp_pct <= 0.0):
            raise ValueError("sl_pct and tp_pct must be strictly positive")

    @classmethod
    def flat(cls, obs: CausalObservation, model_id: str = "flat") -> "PolicyDecision":
        N = obs.num_assets
        return cls(
            decision_ts_ms=obs.decision_ts_ms,
            symbols=obs.symbols,
            target_weights=np.zeros(N, dtype=np.float32),
            confidence=np.zeros(N, dtype=np.float32),
            order_style=np.zeros(N, dtype=np.float32),
            limit_offset_bp=np.full(N, 15.0, dtype=np.float32),
            sl_pct=np.full(N, 0.10, dtype=np.float32),
            tp_pct=np.full(N, 0.15, dtype=np.float32),
            value_est=0.0,
            model_id=model_id,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "decision_ts_ms": int(self.decision_ts_ms),
            "model_id": self.model_id,
            "symbols": list(self.symbols),
            "target_weights": [round(float(x), 6) for x in self.target_weights],
            "confidence": [round(float(x), 4) for x in self.confidence],
            "order_style": [round(float(x), 4) for x in self.order_style],
            "limit_offset_bp": [round(float(x), 2) for x in self.limit_offset_bp],
            "sl_pct": [round(float(x), 4) for x in self.sl_pct],
            "tp_pct": [round(float(x), 4) for x in self.tp_pct],
            "value_est": None if self.value_est is None else round(float(self.value_est), 6),
        }


@dataclass(frozen=True)
class RiskLimits:
    """Hard execution guardrails enforced by RiskProjector."""

    max_order_notional: float = 950.0
    max_gross_leverage: float = 3.50
    max_net_exposure: float = 0.50
    max_single_weight: float = 0.90
    min_free_margin_frac: float = 0.15
    default_leverage: float = 5.0
    daily_drawdown_halt: float = 0.12
    rebalance_deadband_weight: float = 0.02
    sl_pct_bounds: Tuple[float, float] = (0.02, 0.25)
    tp_pct_bounds: Tuple[float, float] = (0.03, 0.40)


@dataclass(frozen=True)
class OrderIntent:
    """Executable, filter-quantized order intent produced by RiskProjector."""

    client_id: str
    symbol: str
    side: str                  # "BUY" | "SELL"
    order_type: str            # "LIMIT_MAKER" | "MARKET"
    qty: float                 # Strictly ROUND_FLOOR quantized
    price: float               # Strictly tick quantized
    notional: float
    reduce_only: bool
    sl_pct: float
    tp_pct: float
    reason: str = ""


@dataclass(frozen=True)
class OrderReceipt:
    client_id: str
    status: str                # "NEW" | "FILLED" | "CANCELED" | "REJECTED" | "TIMEOUT_UNKNOWN"
    order_id: Optional[str] = None
    filled_qty: float = 0.0
    avg_price: float = 0.0
    fee_paid: float = 0.0
    error: str = ""


@dataclass(frozen=True)
class FillEvent:
    ts_ms: int
    symbol: str
    side: str
    qty: float
    price: float
    fee: float
    is_maker: bool
    reason: str


@dataclass(frozen=True)
class ProjectionAudit:
    """Transparent audit record of raw model target -> safe executable plan."""

    symbol: str
    raw_target_notional: float
    current_notional: float
    planned_delta_notional: float
    constraint_reason: str
