"""Exchange-Agnostic Risk Projector: PolicyDecision -> Safe, Filter-Compliant OrderIntents.

Enforces strict separation of concerns:
  - Models output desired target portfolio weights (`PolicyDecision.target_weights`).
  - `RiskProjector` ONLY projects downward or skips to satisfy verified exchange filters,
    free-margin buffers, exposure ceilings, daily drawdown halts, and two-step reversal safety.
  - NEVER upsizes a signal below `min_notional`, NEVER reverses a position in a single order.
"""

from __future__ import annotations

import hashlib
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP
from typing import Dict, List, Tuple

import numpy as np

from .schema import (
    AccountSnapshot,
    CausalObservation,
    ContractSpec,
    OrderIntent,
    PolicyDecision,
    ProjectionAudit,
    RiskLimits,
)


def round_floor_step(value: float, step: float) -> float:
    """Strictly round quantity DOWN to exchange LOT_SIZE step (ZERO upsizing)."""
    if step <= 0.0 or not np.isfinite(value) or value <= 0.0:
        return 0.0
    d_val = Decimal(str(value))
    d_step = Decimal(str(step)).normalize()
    q = (d_val / d_step).to_integral_value(rounding=ROUND_FLOOR) * d_step
    return float(q)


def round_price_tick(price: float, tick: float, side: str) -> float:
    """Round price conservatively to exchange PRICE_FILTER tick."""
    if tick <= 0.0 or not np.isfinite(price) or price <= 0.0:
        return 0.0
    d_val = Decimal(str(price))
    d_tick = Decimal(str(tick)).normalize()
    mode = ROUND_FLOOR if side == "BUY" else ROUND_HALF_UP
    q = (d_val / d_tick).to_integral_value(rounding=mode) * d_tick
    return float(max(q, d_tick))


def make_deterministic_client_id(prefix: str, symbol: str, ts_ms: int, side: str) -> str:
    h = hashlib.sha256(f"{prefix}:{symbol}:{ts_ms}:{side}".encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{ts_ms % 100000}_{h}"


class RiskProjector:
    """Projects `PolicyDecision` onto the safe, filter-compliant set of `OrderIntent`s."""

    def __init__(self, limits: RiskLimits = RiskLimits()):
        self.limits = limits

    def project(
        self,
        decision: PolicyDecision,
        obs: CausalObservation,
        account: AccountSnapshot,
        specs: Dict[str, ContractSpec],
        *,
        halted: bool = False,
    ) -> Tuple[List[OrderIntent], List[ProjectionAudit]]:
        if decision.decision_ts_ms != obs.decision_ts_ms:
            raise ValueError(
                f"Timestamp mismatch: decision ({decision.decision_ts_ms}) != obs ({obs.decision_ts_ms})"
            )
        if decision.symbols != obs.symbols:
            raise ValueError("Symbol ordering mismatch between PolicyDecision and CausalObservation")

        eq = float(account.equity)
        if not account.valid or not np.isfinite(eq) or eq <= 0.0:
            return [], [ProjectionAudit("*", 0.0, 0.0, 0.0, "INVALID_ACCOUNT_SNAPSHOT")]

        daily_dd = (
            max(0.0, (account.day_start_equity - eq) / max(account.day_start_equity, 1e-9))
            if account.day_start_equity > 0.0
            else 0.0
        )
        block_new_risk = halted or (daily_dd >= self.limits.daily_drawdown_halt)

        w = np.array(decision.target_weights, dtype=np.float64, copy=True)
        w[~obs.asset_valid] = 0.0
        w = np.clip(w, -self.limits.max_single_weight, self.limits.max_single_weight)

        gross = float(np.sum(np.abs(w)))
        if gross > self.limits.max_gross_leverage and gross > 1e-12:
            w *= self.limits.max_gross_leverage / gross

        net = float(np.sum(w))
        if abs(net) > self.limits.max_net_exposure:
            excess = abs(net) - self.limits.max_net_exposure
            if net > 0.0:
                pos_mask = w > 0.0
                pos_sum = float(np.sum(w[pos_mask]))
                if pos_sum > 1e-12:
                    w[pos_mask] *= max(0.0, (pos_sum - excess) / pos_sum)
            else:
                neg_mask = w < 0.0
                neg_sum = float(np.sum(np.abs(w[neg_mask])))
                if neg_sum > 1e-12:
                    w[neg_mask] *= max(0.0, (neg_sum - excess) / neg_sum)

        intents: List[OrderIntent] = []
        audits: List[ProjectionAudit] = []

        avail_rem = float(account.available_balance)
        min_free_margin = self.limits.min_free_margin_frac * eq

        reduce_pass: List[Tuple[int, str]] = []
        open_pass: List[Tuple[int, str]] = []

        for i, sym in enumerate(obs.symbols):
            pos = account.positions.get(sym)
            cur_signed = (pos.side * pos.notional) if pos is not None else 0.0
            raw_tgt = float(w[i]) * eq
            if pos is not None and (
                (cur_signed > 0.0 and raw_tgt < cur_signed)
                or (cur_signed < 0.0 and raw_tgt > cur_signed)
            ):
                reduce_pass.append((i, sym))
            else:
                open_pass.append((i, sym))

        for _pass_name, bucket in (("REDUCE", reduce_pass), ("OPEN", open_pass)):
            for i, sym in bucket:
                spec = specs.get(sym)
                ref_px = float(obs.reference_prices[i])
                pos = account.positions.get(sym)
                cur_signed = (pos.side * pos.notional) if pos is not None else 0.0
                raw_tgt = float(w[i]) * eq

                if spec is None or not np.isfinite(ref_px) or ref_px <= 0.0:
                    if abs(raw_tgt) > 1e-6:
                        audits.append(ProjectionAudit(sym, raw_tgt, cur_signed, 0.0, "MISSING_SPEC_OR_PRICE"))
                    continue

                if pos is not None and (
                    (pos.side > 0 and raw_tgt < 0.0) or (pos.side < 0 and raw_tgt > 0.0)
                ):
                    delta = -cur_signed
                    reduce_only = True
                    reason = "FLATTEN_BEFORE_REVERSE"
                else:
                    delta = raw_tgt - cur_signed
                    reduce_only = (
                        pos is not None
                        and ((pos.side > 0 and delta < 0.0) or (pos.side < 0 and delta > 0.0))
                    )
                    reason = "REDUCE_POSITION" if reduce_only else "OPEN_OR_INCREASE"

                if not reduce_only and block_new_risk:
                    if abs(delta) > self.limits.rebalance_deadband_weight * eq:
                        audits.append(ProjectionAudit(sym, raw_tgt, cur_signed, 0.0, "RISK_HALT_ACTIVE"))
                    continue

                if abs(delta) < self.limits.rebalance_deadband_weight * eq and not (reduce_only and abs(raw_tgt) < 1e-6):
                    continue

                side_str = "BUY" if delta > 0.0 else "SELL"
                abs_delta = min(abs(delta), self.limits.max_order_notional)
                if reduce_only and pos is not None:
                    abs_delta = min(abs_delta, pos.notional)

                is_market = float(decision.order_style[i]) >= 0.5
                off_frac = float(max(0.0, decision.limit_offset_bp[i])) * 1e-4
                if is_market:
                    raw_px = ref_px
                    otype = "MARKET"
                else:
                    raw_px = ref_px * (1.0 - off_frac) if side_str == "BUY" else ref_px * (1.0 + off_frac)
                    otype = "LIMIT_MAKER"
                px = round_price_tick(raw_px, spec.tick_size, side_str)
                if px <= 0.0:
                    audits.append(ProjectionAudit(sym, raw_tgt, cur_signed, 0.0, "INVALID_PRICE_TICK"))
                    continue

                eff_lev = max(1.0, min(self.limits.default_leverage, spec.max_leverage))
                if not reduce_only:
                    max_notl_by_margin = max(0.0, (avail_rem - min_free_margin) * eff_lev)
                    if max_notl_by_margin < spec.min_notional:
                        audits.append(ProjectionAudit(sym, raw_tgt, cur_signed, 0.0, "INSUFFICIENT_FREE_MARGIN_BUFFER"))
                        continue
                    abs_delta = min(abs_delta, max_notl_by_margin)

                if reduce_only and pos is not None and abs(raw_tgt) < 1e-6:
                    qty = round_floor_step(pos.qty, spec.step_size)
                else:
                    qty = round_floor_step(min(abs_delta / px, spec.max_qty), spec.step_size)
                notl = qty * px

                if qty < spec.min_qty - 1e-12:
                    audits.append(ProjectionAudit(sym, raw_tgt, cur_signed, 0.0, "BELOW_MIN_QTY_ROUND_FLOOR"))
                    continue
                if not reduce_only and notl < spec.min_notional - 1e-9:
                    audits.append(ProjectionAudit(sym, raw_tgt, cur_signed, 0.0, "BELOW_MIN_NOTIONAL_ZERO_UPSIZE"))
                    continue
                if notl > self.limits.max_order_notional + 1e-6:
                    audits.append(ProjectionAudit(sym, raw_tgt, cur_signed, 0.0, "EXCEEDS_MAX_ORDER_NOTIONAL"))
                    continue

                sl_p = float(np.clip(decision.sl_pct[i], self.limits.sl_pct_bounds[0], self.limits.sl_pct_bounds[1]))
                tp_p = float(np.clip(decision.tp_pct[i], self.limits.tp_pct_bounds[0], self.limits.tp_pct_bounds[1]))

                cid = make_deterministic_client_id("ot", sym, obs.decision_ts_ms, side_str)
                intents.append(
                    OrderIntent(
                        client_id=cid,
                        symbol=sym,
                        side=side_str,
                        order_type=otype,
                        qty=qty,
                        price=px,
                        notional=round(notl, 6),
                        reduce_only=reduce_only,
                        sl_pct=sl_p,
                        tp_pct=tp_p,
                        reason=reason,
                    )
                )
                signed_planned = notl if side_str == "BUY" else -notl
                audits.append(ProjectionAudit(sym, raw_tgt, cur_signed, signed_planned, f"OK:{reason}"))
                if not reduce_only:
                    avail_rem -= notl / eff_lev
                else:
                    avail_rem += notl / eff_lev

        return intents, audits
