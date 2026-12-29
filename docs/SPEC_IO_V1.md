# OpenTrade Universal Causal Model I/O Standard (`opentrade-io-v1.0`)

## 1. Scope & Design Principles

This specification defines a universal, exchange-agnostic, framework-agnostic protocol connecting **market feeds**, **decision models**, **risk projection**, and **execution brokers**. It intentionally specifies **only interfaces, tensor contracts, invariants, and verification tests**—not trading strategies or model architectures.

1. **Universal & Arbitrary-N**: Works identically across Crypto Perpetuals/Spot, Equities, FX, and Commodities, any bar timeframe (`1m`..`1d`), and any asset count $N \ge 1$.
2. **Provably Causal (Zero Lookahead)**: Every observation carries `decision_ts_ms` and `bar_close_ts_ms[0..L-1]`. Implementations MUST reject any observation where `max(bar_close_ts_ms) > decision_ts_ms` or where `bar_close_ts_ms` is not monotonically non-decreasing.
3. **Explicit Missingness**: Missing, stale, or unavailable channels MUST set `feature_mask[t, i, f] = False` and `market_seq[t, i, f] = 0.0`. Missing values MUST NEVER be silently disguised as observed zeros.
4. **Model Decides Target Exposure; Execution Projects Safely**:
   - Models output `PolicyDecision(target_weights, confidence, order_style, limit_offset_bp, sl_pct, tp_pct, value_est)`.
   - `RiskProjector` projects strictly downward (or skips) to satisfy verified `tick_size`, `step_size`, `min_notional` (**strict `ROUND_FLOOR`, zero upsizing**), free-margin buffer, gross/net exposure caps, daily drawdown halt, and two-step reversal safety.
5. **Identical Contract Across Research, Paper, and Live**: The exact same `CausalObservation -> PolicyDecision` signature applies across offline replay, paper trading, and live execution.

---

## 2. Input Contract (`CausalObservation`)

| Field | Shape | Dtype | Semantics |
| :--- | :---: | :---: | :--- |
| `schema_version` | scalar | `str` | Protocol identifier (`"opentrade-io-v1.0"`) |
| `decision_ts_ms` | scalar | `int64` | Causal clock boundary $t$ (UTC milliseconds) |
| `symbols` | `(N,)` | `Tuple[str, ...]` | Ordered asset identifiers |
| `bar_close_ts_ms` | `(L,)` | `int64` | Monotonically non-decreasing bar close timestamps, **all $\le t$** |
| `market_seq` | `(L, N, F_m)` | `float32` | Strictly causal market features (finite; missing encoded as `0.0`) |
| `feature_mask` | `(L, N, F_m)` | `bool` | Explicit validity mask (`True` = causally observed, `False` = missing) |
| `asset_valid` | `(N,)` | `bool` | Asset tradability and data-freshness flag at $t$ |
| `global_ctx` | `(L, F_g)` | `float32` | Strictly causal macro / cross-sectional context |
| `portfolio_state` | `(N, F_p)` | `float32` | Current per-asset position state |
| `account_state` | `(F_a,)` | `float32` | Current account balance, exposure, drawdown, and min-order ratio |
| `reference_prices` | `(N,)` | `float64` | Last observed causal close/mid price at $t$ |

### Optional Canonical Channel Names
Implementations may supply custom channel names via `market_channels` / `global_channels`, or adopt the canonical layout:
- **Market (`F_m = 16`, with optional derivatives masked `False` when absent)**: `log_ret_1`, `log_ret_6`, `log_ret_24`, `log_ret_72`, `vol_24`, `vol_72`, `hl_range_norm`, `oc_body_norm`, `log_vol_z`, `funding_24`, `funding_72_daily`, `oi_log_chg_24`, `oi_x_ret_24`, `whale_ls_z`, `whale_ls_chg_24`, `retail_ls_z`.
- **Global (`F_g = 7`)**: `mkt_med_vol_72`, `mkt_ret_24_mean`, `mkt_ret_24_disp`, `mkt_fund_24_mean`, `valid_frac`, `clock_sin_24`, `clock_cos_24`.
- **Portfolio (`F_p = 6`)**: `cur_weight`, `unrealized_pnl`, `hold_bars_norm`, `dist_to_sl`, `dist_to_tp`, `in_cooldown`.
- **Account (`F_a = 7`)**: `cash_frac`, `gross_exposure`, `net_exposure`, `margin_util`, `daily_drawdown_pct`, `log_equity_norm`, `min_order_weight`.

---

## 3. Output Contract (`PolicyDecision`)

| Field | Shape | Dtype | Constraints |
| :--- | :---: | :---: | :--- |
| `decision_ts_ms` | scalar | `int64` | MUST equal `obs.decision_ts_ms` |
| `symbols` | `(N,)` | `Tuple[str, ...]` | MUST equal `obs.symbols` |
| `target_weights` | `(N,)` | `float32` | Signed target notional / equity (`0.0` = cash/flat), all finite |
| `confidence` | `(N,)` | `float32` | Finite, $\in [0, 1]$ |
| `order_style` | `(N,)` | `float32` | Finite, $\in [0, 1]$ (`0` = passive maker, `1` = aggressive/market) |
| `limit_offset_bp` | `(N,)` | `float32` | Finite, $\ge 0$ (passive quote offset in bps) |
| `sl_pct` | `(N,)` | `float32` | Finite, $> 0$ (requested stop-loss fraction) |
| `tp_pct` | `(N,)` | `float32` | Finite, $> 0$ (requested take-profit fraction) |
| `value_est` | scalar / `None` | `float` | Optional state-value estimate |

---

## 4. Risk Projection & Execution Laws

A compliant `RiskProjector` MUST enforce:
1. **Zero Upsizing (`ROUND_FLOOR`)**: Order quantity is always floored to `ContractSpec.step_size`. If projected notional falls below `min_notional`, the order MUST be skipped and logged in `ProjectionAudit`, never enlarged.
2. **Two-Step Reversal Safety**: If `target_weights[i]` has opposite sign to an open position, the projector MUST emit ONLY a `reduce_only` flatten order first—never reverse in a single instruction.
3. **Reductions Before New Risk**: Risk-reducing intents are emitted before risk-increasing opens/adds.
4. **Halt Semantics**: Under `halted=True` or `daily_drawdown >= daily_drawdown_halt`, all new risk-increasing orders MUST be blocked while risk-reducing closes remain allowed.
5. **Fail-Closed Order Uncertainty**: Any `OrderReceipt(status="TIMEOUT_UNKNOWN")` MUST be reconciled via `Broker.query_order()` before submitting new orders.

---

## 5. Mandatory Compliance Verification Protocol

Any compliant feed or policy model MUST pass:
1. **Adversarial Future-Corruption Test**: Corrupting ALL raw inputs strictly after probe index $t$ (`t' > t`) to extreme values (`±1e6`, `NaN`) MUST produce:
   $$\max |f(X_{\le t}, X_{>t}) - f(X_{\le t}, \tilde{X}_{>t})| = 0.0$$
2. **Arbitrary-N Compliance**: A universal policy MUST produce valid, finite `PolicyDecision` outputs across varying universe sizes (e.g., $N \in \{2, 5, 17\}$) and masked/invalid assets.
3. **Immutability & Leakage Guard**: Attempting to construct a `CausalObservation` with `max(bar_close_ts_ms) > decision_ts_ms` MUST raise `CausalLeakageError`, and mutating observation arrays MUST fail.

---

## 6. Full-Duplex Bidirectional Streaming Extension (`opentrade-duplex-v1.1`)

To support continuous, non-blocking simultaneous input and output (e.g., streaming ticks/fills/account updates into a model while asynchronously emitting portfolio updates, cancel intents, or heartbeats), OpenTrade defines a **Full-Duplex Bidirectional Protocol** over two independent asynchronous channels (`ingress` and `egress`):

### 6.1 Wire Framing (`StreamEnvelope` — NDJSON / WebSocket / IPC)
Every frame on either direction uses a self-describing JSON envelope:

```json
{"protocol_version":"opentrade-duplex-v1.1","seq":0,"direction":"in","kind":"observation","ts_ms":1700000000000,"payload":{...}}
{"protocol_version":"opentrade-duplex-v1.1","seq":0,"direction":"out","kind":"decision","ts_ms":1700000000000,"payload":{...}}
```

- **Inbound (`direction="in"`) kinds**: `observation`, `fill`, `account`, `control` (`ping`, `halt`).
- **Outbound (`direction="out"`) kinds**: `decision`, `cancel`, `heartbeat`.

### 6.2 Concurrent Causality & Full-Duplex Invariants
1. **True Simultaneous I/O**: `ingress` (`feed/broker -> model`) and `egress` (`model -> risk/broker`) MUST operate on independent bounded queues/streams so inbound events never block on model inference and outbound emissions never wait for a half-duplex request turn.
2. **Causal Clock Fence**: Under concurrent async streaming, `DuplexChannel` MUST enforce:
   - Monotonic ingress timestamps (`ts_ms >= latest_ingress_ts_ms`), and
   - Outbound decision fence: `decision.decision_ts_ms <= latest_ingress_ts_ms` (raising `CausalLeakageError` otherwise).
3. **Backward Compatibility**: Synchronous `CausalPolicyModel` implementations integrate seamlessly via `HalfDuplexAdapter(policy)`, while native async models implement `FullDuplexPolicyModel.run_duplex(channel)` with independent reader/writer tasks.
4. **Automated Full-Duplex Verification**: `verify_duplex_compliance(model)` proves overlapping ingress/egress wall-clock execution (`min(egress_ns) < max(ingress_ns)`), causal clock fencing, and lossless NDJSON wire round-trip framing.

