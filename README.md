# OpenTrade Protocol (`opentrade-io-v1.0`)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](pyproject.toml)
[![Zero ML Framework Lock-in](https://img.shields.io/badge/Dependencies-NumPy%20Only-orange.svg)](pyproject.toml)

**OpenTrade Protocol** is a lightweight, exchange-agnostic, framework-agnostic **Universal Strictly-Causal Trading Model I/O Standard** (`opentrade-io-v1.0`).

It defines **only the open protocol, data contracts, risk-projection guardrails, broker/feed interfaces, and automated compliance verifiers** — intentionally containing **zero proprietary trading models, zero alpha formulas, and zero ML framework lock-in** (pure `numpy` only). Plug in any model written in PyTorch, JAX, NumPy, ONNX, Rust, or rule-based logic.

---

## Core Design Laws

1. **Universal Model I/O Contract (`CausalObservation -> PolicyDecision`)**:
   - **Asset-class agnostic**: Crypto Perpetuals/Spot, Equities, FX, Commodities.
   - **Arbitrary-N & Timeframe agnostic**: Works identically for any universe size $N \ge 1$ and any bar cadence (`1m`..`1d`).
   - **Explicit Missingness**: Mandatory `feature_mask` tensor (`False` for missing/stale data); missing observations are **never** disguised as real zeros.
2. **Provable Zero-Lookahead Causality**:
   - Every `CausalObservation` enforces `max(bar_close_ts_ms) <= decision_ts_ms` at construction time (raising `CausalLeakageError` immediately on any violation) and freezes all NumPy buffers read-only.
   - `CausalBarFeed` advances strictly monotonically via `advance()` and physically prevents future slicing.
   - Built-in `verify_feed_zero_lookahead()` & `verify_policy_compliance()` run automated **Adversarial Future-Corruption Checks** (`max_abs_diff == 0.0`).
3. **Strict Separation of Model & Execution Risk (`RiskProjector`)**:
   - Models express **target portfolio weights** and **execution/protection preferences** (`PolicyDecision`), never raw exchange quantities or hardcoded leverage overrides.
   - `RiskProjector` projects downward or skips to enforce verified exchange filters (`tick_size`, `step_size`, `min_notional`), **strict `ROUND_FLOOR` (zero upsizing)**, free-margin buffers, gross/net caps, daily drawdown halts, and **two-step reversal safety** (always flattens before reversing), producing a full `ProjectionAudit` trail.
4. **Standardized Feed & Broker Interfaces**:
   - `CausalPolicyModel`, `MarketFeed`, and `Broker` ABCs decouple research, simulation, paper trading, and live execution behind one contract.

---

## Architecture

```text
Historical Bars (<= t) / Live Market Feed
                │
                ▼
┌──────────────────────────────────────────────────────────┐
│  MarketFeed / CausalBarFeed                              │
│  • Hard guard: max(bar_close_ts_ms) <= decision_ts_ms    │
│  • Explicit feature_mask, read-only frozen arrays        │
└───────────────────────────┬──────────────────────────────┘
                            │ CausalObservation (opentrade-io-v1.0)
                            ▼
┌──────────────────────────────────────────────────────────┐
│  CausalPolicyModel.act(obs) -> PolicyDecision            │
│  • Bring your own model (PyTorch / JAX / NumPy / ONNX)   │
│  • Arbitrary-N target_weights, order_style, SL/TP        │
└───────────────────────────┬──────────────────────────────┘
                            │ PolicyDecision (opentrade-io-v1.0)
                            ▼
┌──────────────────────────────────────────────────────────┐
│  RiskProjector (Exchange-Agnostic Guardrails)            │
│  • Strict ROUND_FLOOR (zero upsizing), margin buffer     │
│  • Gross/Net caps, daily DD halt, two-step reversal      │
└───────────────────────────┬──────────────────────────────┘
                            │ List[OrderIntent] + List[ProjectionAudit]
                            ▼
┌──────────────────────────────────────────────────────────┐
│  Broker (Sim / Paper / Exchange Adapter)                 │
│  • submit_order, cancel_order, query_order, SL/TP verify │
└──────────────────────────────────────────────────────────┘
```

---

## Quickstart

```bash
pip install -e ".[dev]"

# 1. Run built-in protocol & compliance self-check
opentrade-verify

# 2. Run full test suite
python -m unittest discover -s tests -p "test_*.py" -v

# 3. Run minimal custom-policy stub example
python examples/minimal_policy_stub.py
```

### Implement Your Own Model (Any Framework)

```python
import numpy as np
from opentrade_protocol import (
    CausalObservation,
    CausalPolicyModel,
    PolicyDecision,
    verify_policy_compliance,
)

class MyModel(CausalPolicyModel):
    model_id = "my_custom_model"

    def act(self, obs: CausalObservation) -> PolicyDecision:
        # Read strictly causal history <= obs.decision_ts_ms
        # obs.market_seq: (L, N, F_m), obs.feature_mask: (L, N, F_m)
        return PolicyDecision.flat(obs, model_id=self.model_id)

report = verify_policy_compliance(MyModel())
assert report.passed
```

---

## Specification & Documentation

- Formal Protocol Specification: [docs/SPEC_IO_V1.md](docs/SPEC_IO_V1.md)
- License: [MIT](LICENSE)
