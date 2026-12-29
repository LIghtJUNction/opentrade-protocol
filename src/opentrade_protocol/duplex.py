"""Full-Duplex Bidirectional Streaming Protocol (`opentrade-io-v1.1`).

Enables simultaneous, non-blocking, asynchronous input (market/fill/account/control events)
and output (target decisions, cancel intents, heartbeats) over independent ingress/egress
channels — using ONLY Python stdlib `asyncio` + `numpy` (zero external dependencies,
zero model/architecture coupling).

Key Guarantees:
  1. True Full-Duplex Concurrency: ingress and egress run independently and simultaneously
     without half-duplex request-response blocking.
  2. Causal Clock Fence: every emitted decision MUST satisfy
     `decision_ts_ms <= latest_observed_ingress_ts_ms` (zero future leakage under async I/O).
  3. Wire-Ready Framing: language-agnostic NDJSON (`encode_envelope` / `decode_envelope`)
     for stdio, Unix sockets, TCP, gRPC, or WebSockets.
"""

from __future__ import annotations

import asyncio
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

import numpy as np

from .interfaces import CausalPolicyModel
from .risk import RiskProjector
from .schema import (
    AccountSnapshot,
    CausalLeakageError,
    CausalObservation,
    ContractSpec,
    OrderIntent,
    PolicyDecision,
    ProjectionAudit,
    RiskLimits,
    SCHEMA_VERSION,
)

DUPLEX_PROTOCOL_VERSION = "opentrade-duplex-v1.1"


@dataclass(frozen=True)
class StreamEnvelope:
    """Language-agnostic full-duplex wire frame (NDJSON / WebSocket / IPC compatible)."""

    seq: int
    direction: str          # "in" (feed/broker -> model) | "out" (model -> risk/broker)
    kind: str               # "observation" | "fill" | "account" | "control" | "decision" | "cancel" | "heartbeat"
    ts_ms: int
    payload: Dict[str, Any] = field(default_factory=dict)
    protocol_version: str = DUPLEX_PROTOCOL_VERSION

    def __post_init__(self) -> None:
        if self.direction not in ("in", "out"):
            raise ValueError(f"direction must be 'in' or 'out', got {self.direction!r}")
        if self.seq < 0:
            raise ValueError(f"seq must be >= 0, got {self.seq}")
        if self.ts_ms < 0:
            raise ValueError(f"ts_ms must be >= 0, got {self.ts_ms}")

    def to_ndjson(self) -> str:
        return json.dumps(
            {
                "protocol_version": self.protocol_version,
                "seq": int(self.seq),
                "direction": self.direction,
                "kind": self.kind,
                "ts_ms": int(self.ts_ms),
                "payload": self.payload,
            },
            separators=(",", ":"),
            sort_keys=True,
        )

    @classmethod
    def from_ndjson(cls, line: str) -> "StreamEnvelope":
        raw = json.loads(line)
        return cls(
            seq=int(raw["seq"]),
            direction=str(raw["direction"]),
            kind=str(raw["kind"]),
            ts_ms=int(raw["ts_ms"]),
            payload=dict(raw.get("payload", {})),
            protocol_version=str(raw.get("protocol_version", DUPLEX_PROTOCOL_VERSION)),
        )


@dataclass(frozen=True)
class IngressEvent:
    """Typed inbound event delivered concurrently to a full-duplex model."""

    seq: int
    kind: str  # "observation" | "fill" | "account" | "control"
    ts_ms: int
    observation: Optional[CausalObservation] = None
    account: Optional[AccountSnapshot] = None
    data: Dict[str, Any] = field(default_factory=dict)

    def to_envelope(self) -> StreamEnvelope:
        if self.kind == "observation" and self.observation is not None:
            payload = self.observation.to_dict()
        else:
            payload = dict(self.data)
        return StreamEnvelope(seq=self.seq, direction="in", kind=self.kind, ts_ms=self.ts_ms, payload=payload)


@dataclass(frozen=True)
class EgressEvent:
    """Typed outbound event emitted asynchronously by a full-duplex model."""

    seq: int
    kind: str  # "decision" | "cancel" | "heartbeat"
    ts_ms: int
    decision: Optional[PolicyDecision] = None
    data: Dict[str, Any] = field(default_factory=dict)

    def to_envelope(self) -> StreamEnvelope:
        if self.kind == "decision" and self.decision is not None:
            payload = self.decision.to_dict()
        else:
            payload = dict(self.data)
        return StreamEnvelope(seq=self.seq, direction="out", kind=self.kind, ts_ms=self.ts_ms, payload=payload)


class DuplexChannel:
    """Bounded, non-blocking bidirectional async channel with causal clock fencing.

    Ingress (`feed -> model`) and egress (`model -> execution`) operate on independent
    asyncio queues so inputs and outputs flow simultaneously with zero half-duplex locking.
    """

    def __init__(self, max_queue_size: int = 256, *, strict_monotonic_ingress: bool = True):
        self._in_q: asyncio.Queue[Optional[IngressEvent]] = asyncio.Queue(maxsize=max_queue_size)
        self._out_q: asyncio.Queue[Optional[EgressEvent]] = asyncio.Queue(maxsize=max_queue_size)
        self._strict_monotonic_ingress = bool(strict_monotonic_ingress)
        self._in_seq = 0
        self._out_seq = 0
        self._latest_in_ts_ms = -1
        self._in_closed = False
        self._out_closed = False
        self.ingress_timestamps_ns: List[int] = []
        self.egress_timestamps_ns: List[int] = []

    @property
    def latest_ingress_ts_ms(self) -> int:
        return self._latest_in_ts_ms

    async def push_ingress(
        self,
        kind: str,
        ts_ms: int,
        *,
        observation: Optional[CausalObservation] = None,
        account: Optional[AccountSnapshot] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> IngressEvent:
        """Push an inbound event onto the ingress stream without waiting for model output."""
        if self._in_closed:
            raise RuntimeError("Ingress stream is already closed")
        if self._strict_monotonic_ingress and self._latest_in_ts_ms >= 0 and ts_ms < self._latest_in_ts_ms:
            raise CausalLeakageError(
                f"Ingress clock regression: ts_ms={ts_ms} < latest_ingress_ts_ms={self._latest_in_ts_ms}"
            )
        if observation is not None and observation.decision_ts_ms > ts_ms:
            raise CausalLeakageError(
                f"Observation ts ({observation.decision_ts_ms}) > ingress envelope ts ({ts_ms})"
            )
        self._latest_in_ts_ms = max(self._latest_in_ts_ms, int(ts_ms))
        ev = IngressEvent(
            seq=self._in_seq,
            kind=kind,
            ts_ms=int(ts_ms),
            observation=observation,
            account=account,
            data=dict(data or {}),
        )
        self._in_seq += 1
        self.ingress_timestamps_ns.append(time.monotonic_ns())
        await self._in_q.put(ev)
        return ev

    async def close_ingress(self) -> None:
        if not self._in_closed:
            self._in_closed = True
            await self._in_q.put(None)

    async def iter_ingress(self) -> AsyncIterator[IngressEvent]:
        while True:
            item = await self._in_q.get()
            if item is None:
                return
            yield item

    async def emit_egress(
        self,
        kind: str,
        ts_ms: int,
        *,
        decision: Optional[PolicyDecision] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> EgressEvent:
        """Emit an outbound event concurrently while ingress continues streaming."""
        if self._out_closed:
            raise RuntimeError("Egress stream is already closed")
        if kind == "decision":
            if decision is None:
                raise ValueError("kind='decision' requires a PolicyDecision")
            if self._latest_in_ts_ms >= 0 and decision.decision_ts_ms > self._latest_in_ts_ms:
                raise CausalLeakageError(
                    f"CAUSAL FENCE VIOLATION: decision_ts_ms ({decision.decision_ts_ms}) "
                    f"> latest observed ingress ts ({self._latest_in_ts_ms})"
                )
        ev = EgressEvent(
            seq=self._out_seq,
            kind=kind,
            ts_ms=int(ts_ms),
            decision=decision,
            data=dict(data or {}),
        )
        self._out_seq += 1
        self.egress_timestamps_ns.append(time.monotonic_ns())
        await self._out_q.put(ev)
        return ev

    async def close_egress(self) -> None:
        if not self._out_closed:
            self._out_closed = True
            await self._out_q.put(None)

    async def iter_egress(self) -> AsyncIterator[EgressEvent]:
        while True:
            item = await self._out_q.get()
            if item is None:
                return
            yield item


class FullDuplexPolicyModel(ABC):
    """Native full-duplex streaming model interface (simultaneous async input & output)."""

    model_id: str = "unnamed_duplex"

    @abstractmethod
    async def run_duplex(self, channel: DuplexChannel) -> None:
        """Concurrently consume `channel.iter_ingress()` and emit via `channel.emit_egress()`.

        Implementations may launch independent reader/writer tasks inside `run_duplex`
        (e.g., updating internal state on ticks/fills while emitting decisions or cancels
        on a separate async cadence). MUST close egress (`await channel.close_egress()`)
        before returning.
        """
        ...


class HalfDuplexAdapter(FullDuplexPolicyModel):
    """Wraps any synchronous `CausalPolicyModel` to operate inside a `FullDuplexSession`."""

    def __init__(self, policy: CausalPolicyModel):
        self.policy = policy
        self.model_id = f"duplex({policy.model_id})"

    async def run_duplex(self, channel: DuplexChannel) -> None:
        try:
            async for ev in channel.iter_ingress():
                if ev.kind == "observation" and ev.observation is not None:
                    dec = self.policy.act(ev.observation)
                    await channel.emit_egress("decision", dec.decision_ts_ms, decision=dec)
                elif ev.kind == "control" and ev.data.get("cmd") == "ping":
                    await channel.emit_egress("heartbeat", ev.ts_ms, data={"pong": True})
        finally:
            await channel.close_egress()


@dataclass(frozen=True)
class DuplexSessionStats:
    ingress_count: int
    egress_count: int
    decisions_projected: int
    intents_emitted: int
    overlapped_io: bool


class FullDuplexSession:
    """Orchestrates concurrent ingress feeding, full-duplex model execution, and egress risk projection."""

    def __init__(
        self,
        model: FullDuplexPolicyModel,
        *,
        projector: Optional[RiskProjector] = None,
        specs: Optional[Dict[str, ContractSpec]] = None,
        max_queue_size: int = 256,
    ):
        self.model = model
        self.projector = projector or RiskProjector(RiskLimits())
        self.specs = dict(specs or {})
        self.channel = DuplexChannel(max_queue_size=max_queue_size)
        self._latest_obs: Optional[CausalObservation] = None
        self._latest_acct: Optional[AccountSnapshot] = None
        self.projected_batches: List[Tuple[EgressEvent, List[OrderIntent], List[ProjectionAudit]]] = []

    async def run(
        self,
        ingress_driver: Callable[[DuplexChannel], Any],
        *,
        on_egress: Optional[Callable[[EgressEvent, List[OrderIntent], List[ProjectionAudit]], Any]] = None,
    ) -> DuplexSessionStats:
        """Run ingress driver, full-duplex model, and egress risk consumer SIMULTANEOUSLY."""
        in_count = 0
        out_count = 0
        dec_count = 0
        intent_count = 0

        # Intercept observations/accounts as driver pushes them via a lightweight wrapper
        orig_push = self.channel.push_ingress

        async def _tracked_push(
            kind: str,
            ts_ms: int,
            *,
            observation: Optional[CausalObservation] = None,
            account: Optional[AccountSnapshot] = None,
            data: Optional[Dict[str, Any]] = None,
        ) -> IngressEvent:
            nonlocal in_count
            if observation is not None:
                self._latest_obs = observation
            if account is not None:
                self._latest_acct = account
            in_count += 1
            return await orig_push(kind, ts_ms, observation=observation, account=account, data=data)

        self.channel.push_ingress = _tracked_push  # type: ignore[method-assign]

        async def _egress_consumer() -> None:
            nonlocal out_count, dec_count, intent_count
            async for ev in self.channel.iter_egress():
                out_count += 1
                intents: List[OrderIntent] = []
                audits: List[ProjectionAudit] = []
                if (
                    ev.kind == "decision"
                    and ev.decision is not None
                    and self._latest_obs is not None
                    and self._latest_acct is not None
                    and ev.decision.decision_ts_ms == self._latest_obs.decision_ts_ms
                    and ev.decision.symbols == self._latest_obs.symbols
                ):
                    intents, audits = self.projector.project(
                        ev.decision, self._latest_obs, self._latest_acct, self.specs
                    )
                    dec_count += 1
                    intent_count += len(intents)
                self.projected_batches.append((ev, intents, audits))
                if on_egress is not None:
                    res = on_egress(ev, intents, audits)
                    if asyncio.iscoroutine(res):
                        await res

        try:
            await asyncio.gather(
                ingress_driver(self.channel),
                self.model.run_duplex(self.channel),
                _egress_consumer(),
            )
        finally:
            self.channel.push_ingress = orig_push  # type: ignore[method-assign]

        in_ts = self.channel.ingress_timestamps_ns
        out_ts = self.channel.egress_timestamps_ns
        overlapped = bool(in_ts and out_ts and min(out_ts) < max(in_ts))
        return DuplexSessionStats(
            ingress_count=in_count,
            egress_count=out_count,
            decisions_projected=dec_count,
            intents_emitted=intent_count,
            overlapped_io=overlapped,
        )
