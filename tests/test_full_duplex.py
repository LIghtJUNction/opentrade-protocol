"""Unit tests for Full-Duplex Bidirectional Streaming Protocol (`opentrade-duplex-v1.1`)."""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path
from typing import Optional

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from opentrade_protocol import (
    CausalLeakageError,
    CausalObservation,
    DuplexChannel,
    FlatPolicy,
    FullDuplexPolicyModel,
    HalfDuplexAdapter,
    PolicyDecision,
    RandomControlPolicy,
    StreamEnvelope,
    verify_duplex_compliance,
)


class _ConcurrentDuplexStub(FullDuplexPolicyModel):
    model_id = "concurrent_duplex_stub"

    async def run_duplex(self, channel: DuplexChannel) -> None:
        latest_obs: Optional[CausalObservation] = None
        done = asyncio.Event()
        ready = asyncio.Event()

        async def _reader() -> None:
            nonlocal latest_obs
            async for ev in channel.iter_ingress():
                if ev.kind == "observation" and ev.observation is not None:
                    latest_obs = ev.observation
                    ready.set()
                elif ev.kind == "control" and ev.data.get("cmd") == "ping":
                    await channel.emit_egress("heartbeat", ev.ts_ms, data={"pong": True})
            done.set()

        async def _writer() -> None:
            await ready.wait()
            while not done.is_set():
                if latest_obs is not None:
                    dec = PolicyDecision.flat(latest_obs, model_id=self.model_id)
                    await channel.emit_egress("decision", dec.decision_ts_ms, decision=dec)
                await asyncio.sleep(0.001)

        try:
            await asyncio.gather(_reader(), _writer())
        finally:
            await channel.close_egress()


class TestFullDuplexProtocol(unittest.TestCase):
    def test_native_concurrent_duplex_simultaneous_io(self) -> None:
        rep = verify_duplex_compliance(_ConcurrentDuplexStub(), n_steps=10, step_delay_s=0.002)
        self.assertTrue(rep.passed, msg=str(rep.errors))
        self.assertTrue(rep.overlapped_io)
        self.assertTrue(rep.wire_roundtrip_ok)
        self.assertGreaterEqual(rep.egress_count, 2)

    def test_half_duplex_adapter_passes_duplex_compliance(self) -> None:
        for pol in (FlatPolicy(), RandomControlPolicy(seed=3)):
            rep = verify_duplex_compliance(HalfDuplexAdapter(pol), n_steps=8, step_delay_s=0.002)
            self.assertTrue(rep.passed, msg=str(rep.errors))
            self.assertTrue(rep.overlapped_io)

    def test_causal_clock_fence_blocks_future_egress_and_ingress_regression(self) -> None:
        async def _run() -> None:
            ch = DuplexChannel()
            await ch.push_ingress("control", ts_ms=100_000, data={"ok": True})
            # Ingress clock regression MUST raise CausalLeakageError
            with self.assertRaises(CausalLeakageError):
                await ch.push_ingress("control", ts_ms=99_999, data={"bad": True})

            # Egress decision stamped strictly in the future (> latest ingress ts) MUST raise!
            future_dec = PolicyDecision(
                decision_ts_ms=100_001,
                symbols=("BTCUSDT",),
                target_weights=np.zeros(1, dtype=np.float32),
                confidence=np.zeros(1, dtype=np.float32),
                order_style=np.zeros(1, dtype=np.float32),
                limit_offset_bp=np.full(1, 10.0, dtype=np.float32),
                sl_pct=np.full(1, 0.10, dtype=np.float32),
                tp_pct=np.full(1, 0.15, dtype=np.float32),
            )
            with self.assertRaises(CausalLeakageError):
                await ch.emit_egress("decision", ts_ms=100_001, decision=future_dec)

        asyncio.run(_run())

    def test_ndjson_wire_envelope_roundtrip(self) -> None:
        env = StreamEnvelope(seq=42, direction="out", kind="cancel", ts_ms=1_700_000_000_000, payload={"symbol": "BTCUSDT"})
        wire = env.to_ndjson()
        decoded = StreamEnvelope.from_ndjson(wire)
        self.assertEqual(decoded, env)


if __name__ == "__main__":
    unittest.main()
