#!/usr/bin/env python3
"""Minimal native full-duplex streaming example (simultaneous async input & output)."""

from __future__ import annotations

import asyncio
from typing import Optional

from opentrade_protocol import (
    CausalObservation,
    DuplexChannel,
    FullDuplexPolicyModel,
    PolicyDecision,
    verify_duplex_compliance,
)


class NativeFullDuplexStub(FullDuplexPolicyModel):
    """Demonstrates true full-duplex concurrency: independent reader & writer tasks (NOT a strategy)."""

    model_id = "native_full_duplex_stub"

    async def run_duplex(self, channel: DuplexChannel) -> None:
        latest_obs: Optional[CausalObservation] = None
        ingress_done = asyncio.Event()
        obs_ready = asyncio.Event()

        async def _ingress_reader() -> None:
            nonlocal latest_obs
            async for ev in channel.iter_ingress():
                if ev.kind == "observation" and ev.observation is not None:
                    latest_obs = ev.observation
                    obs_ready.set()
                elif ev.kind == "control" and ev.data.get("cmd") == "ping":
                    await channel.emit_egress("heartbeat", ev.ts_ms, data={"pong": True})
            ingress_done.set()

        async def _egress_writer() -> None:
            # Emits decisions asynchronously on its own cadence while ingress keeps streaming!
            await obs_ready.wait()
            while not ingress_done.is_set():
                if latest_obs is not None:
                    dec = PolicyDecision.flat(latest_obs, model_id=self.model_id)
                    await channel.emit_egress("decision", dec.decision_ts_ms, decision=dec)
                await asyncio.sleep(0.0015)

        try:
            await asyncio.gather(_ingress_reader(), _egress_writer())
        finally:
            await channel.close_egress()


if __name__ == "__main__":
    rep = verify_duplex_compliance(NativeFullDuplexStub())
    print(
        f"Full-Duplex Compliance: passed={rep.passed} in={rep.ingress_count} "
        f"out={rep.egress_count} overlapped_io={rep.overlapped_io} wire_ok={rep.wire_roundtrip_ok}"
    )
    assert rep.passed
