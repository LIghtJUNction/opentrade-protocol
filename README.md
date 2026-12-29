# OpenTrade Protocol (`opentrade-io-v1.0` / `opentrade-duplex-v1.1`)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](pyproject.toml)
[![Full-Duplex Async](https://img.shields.io/badge/Mode-Full--Duplex%20Streaming-brightgreen.svg)](docs/SPEC_IO_V1.md)
[![Zero ML Framework Lock-in](https://img.shields.io/badge/Dependencies-NumPy%20Only-orange.svg)](pyproject.toml)

**OpenTrade Protocol** is a lightweight, **full-duplex**, exchange-agnostic, framework-agnostic **Universal Strictly-Causal Trading Protocol** (`opentrade-io-v1.0` + `opentrade-duplex-v1.1`).

It defines **only the open protocol, full-duplex bidirectional streaming channels, data contracts, risk-projection guardrails, broker/feed interfaces, and automated compliance verifiers** — intentionally containing **zero proprietary trading models, zero alpha formulas, and zero ML framework lock-in** (Python stdlib `asyncio` + `numpy` only). Plug in any model written in PyTorch, JAX, NumPy, ONNX, Rust, or rule-based logic.

---

## Core Design Laws

1. **True Full-Duplex Bidirectional Streaming (`opentrade-duplex-v1.1`)**:
   - **Simultaneous Input & Output**: Independent bounded async `ingress` (`observation / fill / account / control`) and `egress` (`decision / cancel / heartbeat`) channels run concurrently with zero half-duplex request-response blocking.
   - **Causal Clock Fence**: Even under concurrent async I/O, every emitted decision MUST satisfy `decision_ts_ms <= latest_observed_ingress_ts_ms` (raising `CausalLeakageError` otherwise).
   - **Language-Agnostic Wire Framing**: NDJSON `StreamEnvelope` (`to_ndjson` / `from_ndjson`) works across stdio, Unix sockets, TCP, gRPC, or WebSockets.
2. **Universal Model I/O Contract (`CausalObservation -> PolicyDecision`)**:
   - **Asset-class, Timeframe & Arbitrary-N agnostic**: Crypto Perps/Spot, Equities, FX, Commodities; `1m`..`1d`; any $N \ge 1$.
   - **Explicit Missingness**: Mandatory `feature_mask` (`False` for missing/stale data); missing observations are **never** disguised as real zeros.
3. **Provable Zero-Lookahead Causality**:
   - `CausalObservation` enforces `max(bar_close_ts_ms) <= decision_ts_ms` (`CausalLeakageError`) and freezes arrays read-only.
   - Built-in `verify_policy_compliance()`, `verify_duplex_compliance()`, and `verify_feed_zero_lookahead()` verify overlapping full-duplex I/O and `0.00e+00` adversarial future-corruption invariance.
4. **Strict Separation of Model & Execution Risk (`RiskProjector`)**:
   - Models output desired target weights & execution preferences; `RiskProjector` projects strictly downward or skips (`ROUND_FLOOR`, zero upsizing, free-margin buffer, gross/net caps, daily DD halt, two-step reversal safety).

---

## Full-Duplex Architecture

```text
          Ingress Stream (direction="in", async & non-blocking)
          [observation | fill | account | control]
   ───────────────────────────────────────────────────────────────►
┌─────────────────────────────┐      ┌──────────────────────────────┐
│  MarketFeed / Broker Feed   │      │  FullDuplexPolicyModel       │
│  + RiskProjector Consumer   │      │  • Concurrent reader/writer  │
│  (ROUND_FLOOR, 2-step rev)  │      │  • Bring ANY model/framework │
└─────────────────────────────┘      └──────────────────────────────┘
   ◄───────────────────────────────────────────────────────────────
          Egress Stream (direction="out", async & simultaneous)
          [decision | cancel | heartbeat]  + Causal Clock Fence
```

---

## Quickstart

```bash
pip install -e ".[dev]"

# 1. Run built-in sync + full-duplex protocol self-check
opentrade-verify

# 2. Run full test suite (schema, risk, zero-lookahead, full-duplex concurrency)
python -m unittest discover -s tests -p "test_*.py" -v

# 3. Run native full-duplex simultaneous I/O example
python examples/full_duplex_stub.py
```

### Implement a Native Full-Duplex Model (Simultaneous Input & Output)

```python
import asyncio
from opentrade_protocol import (
    DuplexChannel,
    FullDuplexPolicyModel,
    PolicyDecision,
    verify_duplex_compliance,
)

class MyFullDuplexModel(FullDuplexPolicyModel):
    model_id = "my_duplex_model"

    async def run_duplex(self, channel: DuplexChannel) -> None:
        latest_obs = None
        done = asyncio.Event()
        ready = asyncio.Event()

        async def reader() -> None:
            nonlocal latest_obs
            async for ev in channel.iter_ingress():
                if ev.kind == "observation" and ev.observation is not None:
                    latest_obs = ev.observation
                    ready.set()
            done.set()

        async def writer() -> None:
            await ready.wait()
            while not done.is_set():
                dec = PolicyDecision.flat(latest_obs, model_id=self.model_id)
                await channel.emit_egress("decision", dec.decision_ts_ms, decision=dec)
                await asyncio.sleep(0.002)

        try:
            await asyncio.gather(reader(), writer())
        finally:
            await channel.close_egress()

report = verify_duplex_compliance(MyFullDuplexModel())
assert report.passed and report.overlapped_io
```

---

## Specification & Documentation

- Formal Protocol Specification (Sync + Full-Duplex v1.1): [docs/SPEC_IO_V1.md](docs/SPEC_IO_V1.md)
- License: [MIT](LICENSE)
