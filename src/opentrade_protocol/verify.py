"""Automated Protocol Compliance & Adversarial Zero-Lookahead Verifiers."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from .duplex import DuplexChannel, FullDuplexPolicyModel, FullDuplexSession, StreamEnvelope
from .interfaces import CausalBarFeed, CausalPolicyModel
from .risk import RiskProjector
from .schema import (
    AccountSnapshot,
    CANONICAL_GLOBAL_CHANNELS,
    CANONICAL_MARKET_CHANNELS,
    ContractSpec,
    RiskLimits,
)


@dataclass(frozen=True)
class ComplianceReport:
    """Result of running the OpenTrade Protocol compliance suite on a policy model."""

    model_id: str
    passed: bool
    tested_universes: Tuple[int, ...]
    max_future_corruption_diff: float
    checks: Dict[str, bool] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


def _make_synthetic_feed_arrays(
    n_bars: int, n_assets: int, seed: int
) -> Tuple[Tuple[str, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, ContractSpec]]:
    rng = np.random.default_rng(seed)
    symbols = tuple(f"ASSET{i}USDT" for i in range(n_assets))
    ts_ms = (1_700_000_000_000 + np.arange(n_bars, dtype=np.int64) * 3_600_000)
    f_m = len(CANONICAL_MARKET_CHANNELS)
    f_g = len(CANONICAL_GLOBAL_CHANNELS)
    mkt = rng.normal(0.0, 1.0, size=(n_bars, n_assets, f_m)).astype(np.float32)
    mask = np.ones((n_bars, n_assets, f_m), dtype=bool)
    # Deliberately introduce realistic missing optional channels & partial asset outages
    mask[:, :, 9:] = rng.random(size=(n_bars, n_assets, f_m - 9)) > 0.20
    mkt[~mask] = 0.0
    valid = np.ones((n_bars, n_assets), dtype=bool)
    if n_assets >= 3:
        valid[:, -1] = rng.random(size=n_bars) > 0.15
    glob = rng.normal(0.0, 0.5, size=(n_bars, f_g)).astype(np.float32)
    close = np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(n_bars, n_assets)), axis=0)) * 100.0
    specs = {
        s: ContractSpec(s, tick_size=0.01, step_size=0.001, min_qty=0.001, max_qty=1e6, min_notional=5.0)
        for s in symbols
    }
    return symbols, ts_ms, mkt, mask, valid, glob, close, specs


def verify_feed_zero_lookahead(
    feature_fn: Callable[[np.ndarray], np.ndarray],
    raw_series: np.ndarray,
    probe_indices: Sequence[int] = (32, 64, 96),
) -> float:
    """Adversarial Future-Corruption Test for ANY causal feature/transform function.

    Corrupts all entries strictly after `t` (`t' > t`) to `+1e6` / `NaN` and returns
    the maximum absolute difference observed at `<= t` (MUST be `0.0`).
    """
    base = np.asarray(feature_fn(raw_series.copy()), dtype=np.float64)
    max_diff = 0.0
    for t in probe_indices:
        if t < 0 or t >= raw_series.shape[0] - 1:
            continue
        corrupted = raw_series.copy().astype(np.float64)
        corrupted[t + 1 :] = 1e6
        if t + 2 < raw_series.shape[0]:
            corrupted[t + 2 :] = np.nan
        out_c = np.asarray(feature_fn(corrupted), dtype=np.float64)
        diff = float(np.max(np.abs(base[: t + 1] - out_c[: t + 1])))
        if np.isnan(diff):
            return float("inf")
        max_diff = max(max_diff, diff)
    return max_diff


def verify_policy_compliance(
    policy: CausalPolicyModel,
    *,
    universes: Tuple[int, ...] = (2, 5, 17),
    lookback: int = 16,
    seed: int = 42,
) -> ComplianceReport:
    """Verify that ANY `CausalPolicyModel` complies with `opentrade-io-v1.0`."""
    checks: Dict[str, bool] = {}
    errors: List[str] = []
    max_corr_diff = 0.0
    projector = RiskProjector(RiskLimits())

    for n_assets in universes:
        try:
            n_bars = max(lookback + 16, 48)
            t_probe = lookback + 4
            syms, ts_ms, mkt, mask, valid, glob, close, specs = _make_synthetic_feed_arrays(
                n_bars, n_assets, seed + n_assets
            )
            feed_clean = CausalBarFeed(
                symbols=syms, ts_ms=ts_ms, market_features=mkt, feature_mask=mask,
                asset_valid=valid, global_ctx=glob, close_prices=close,
                specs=specs, lookback=lookback, start_idx=t_probe,
            )
            # Corrupt ALL bars strictly after t_probe
            mkt_c = mkt.copy(); mask_c = mask.copy(); valid_c = valid.copy(); glob_c = glob.copy(); close_c = close.copy()
            mkt_c[t_probe + 1 :] = 1e6
            mask_c[t_probe + 1 :] = False
            valid_c[t_probe + 1 :] = False
            glob_c[t_probe + 1 :] = -1e6
            close_c[t_probe + 1 :] = 1e9
            feed_corrupt = CausalBarFeed(
                symbols=syms, ts_ms=ts_ms, market_features=mkt_c, feature_mask=mask_c,
                asset_valid=valid_c, global_ctx=glob_c, close_prices=close_c,
                specs=specs, lookback=lookback, start_idx=t_probe,
            )
            acct = AccountSnapshot(
                ts_ms=feed_clean.current_ts_ms(), equity=1000.0,
                wallet_balance=1000.0, available_balance=1000.0, day_start_equity=1000.0,
            )
            obs1 = feed_clean.build_observation(acct)
            obs2 = feed_corrupt.build_observation(acct)

            d1 = policy.act(obs1)
            d2 = policy.act(obs2)
            if d1.decision_ts_ms != obs1.decision_ts_ms or d1.symbols != obs1.symbols:
                raise ValueError("Decision metadata does not match CausalObservation")

            diff_w = float(np.max(np.abs(d1.target_weights - d2.target_weights)))
            diff_c = float(np.max(np.abs(d1.confidence - d2.confidence)))
            max_corr_diff = max(max_corr_diff, diff_w, diff_c)

            # Verify RiskProjector executes cleanly on decision
            projector.project(d1, obs1, acct, specs)
            checks[f"arbitrary_N_{n_assets}"] = (diff_w == 0.0 and diff_c == 0.0)
            if not checks[f"arbitrary_N_{n_assets}"]:
                errors.append(f"N={n_assets}: future corruption altered decision (diff_w={diff_w}, diff_c={diff_c})")
        except Exception as exc:
            checks[f"arbitrary_N_{n_assets}"] = False
            errors.append(f"N={n_assets}: {type(exc).__name__}: {exc}")

    passed = bool(checks) and all(checks.values()) and (max_corr_diff == 0.0)
    return ComplianceReport(
        model_id=getattr(policy, "model_id", type(policy).__name__),
        passed=passed,
        tested_universes=tuple(universes),
        max_future_corruption_diff=max_corr_diff,
        checks=checks,
        errors=errors,
    )


@dataclass(frozen=True)
class DuplexComplianceReport:
    """Result of verifying true full-duplex simultaneous I/O & causal clock fencing."""

    model_id: str
    passed: bool
    ingress_count: int
    egress_count: int
    overlapped_io: bool
    wire_roundtrip_ok: bool
    errors: List[str] = field(default_factory=list)


def verify_duplex_compliance(
    model: FullDuplexPolicyModel,
    *,
    n_steps: int = 8,
    n_assets: int = 6,
    lookback: int = 8,
    step_delay_s: float = 0.002,
    seed: int = 77,
) -> DuplexComplianceReport:
    """Verify simultaneous full-duplex I/O, causal clock fencing, and NDJSON wire framing."""
    errors: List[str] = []
    syms, ts_ms, mkt, mask, valid, glob, close, specs = _make_synthetic_feed_arrays(
        lookback + n_steps + 4, n_assets, seed
    )
    feed = CausalBarFeed(
        symbols=syms, ts_ms=ts_ms, market_features=mkt, feature_mask=mask,
        asset_valid=valid, global_ctx=glob, close_prices=close,
        specs=specs, lookback=lookback, start_idx=lookback,
    )
    session = FullDuplexSession(model, specs=specs)

    async def _driver(ch: DuplexChannel) -> None:
        try:
            for step in range(n_steps):
                acct = AccountSnapshot(
                    ts_ms=feed.current_ts_ms(), equity=1000.0,
                    wallet_balance=1000.0, available_balance=1000.0, day_start_equity=1000.0,
                )
                obs = feed.build_observation(acct)
                await ch.push_ingress("observation", obs.decision_ts_ms, observation=obs, account=acct)
                if step == n_steps // 2:
                    await ch.push_ingress("control", obs.decision_ts_ms, data={"cmd": "ping"})
                await asyncio.sleep(step_delay_s)
                feed.advance()
        finally:
            await ch.close_ingress()

    wire_ok = True
    try:
        stats = asyncio.run(session.run(_driver))
        if not stats.overlapped_io:
            errors.append("Egress did not overlap concurrently with active ingress streaming")
        if stats.egress_count == 0:
            errors.append("Model emitted zero egress events")
        for ev, _, _ in session.projected_batches:
            env = ev.to_envelope()
            rt = StreamEnvelope.from_ndjson(env.to_ndjson())
            if rt.seq != env.seq or rt.kind != env.kind or rt.ts_ms != env.ts_ms or rt.direction != "out":
                wire_ok = False
                errors.append(f"NDJSON wire roundtrip mismatch on seq={env.seq}")
    except Exception as exc:
        return DuplexComplianceReport(
            model_id=getattr(model, "model_id", type(model).__name__),
            passed=False,
            ingress_count=0,
            egress_count=0,
            overlapped_io=False,
            wire_roundtrip_ok=False,
            errors=[f"{type(exc).__name__}: {exc}"],
        )

    passed = (len(errors) == 0) and stats.overlapped_io and wire_ok
    return DuplexComplianceReport(
        model_id=getattr(model, "model_id", type(model).__name__),
        passed=passed,
        ingress_count=stats.ingress_count,
        egress_count=stats.egress_count,
        overlapped_io=stats.overlapped_io,
        wire_roundtrip_ok=wire_ok,
        errors=errors,
    )
