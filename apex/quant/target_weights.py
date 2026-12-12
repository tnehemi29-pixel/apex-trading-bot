"""Target-weight layer (Phase 12, sections 12.2-12.3) -- an ANALYSIS capability, not a new order-generating path.

`ANALYSIS_LABEL` marks every output of this module. It is deliberately NOT one of `apex.research_lab.common.PortfolioType`'s
values (ACTIVE_PAPER / SHADOW / HISTORICAL_RESEARCH): a `TargetPortfolio` and its `PortfolioAdjustment`s are a pure,
read-only re-expression of signals in weight terms, computed from data that already exists (this session's own
`SignalObservation`s and the portfolio's own recorded holdings/equity) -- they never accumulate P&L, never get submitted
as orders, and are not a portfolio in the accounting sense at all. This module imports no order-submission code
(`apex.intraday.entry_engine`, `apex.intraday.exit_engine`, `apex.intraday.execution_model`), and
`tests/test_p12_quant_architecture.py::test_target_weight_layer_cannot_submit_an_order` enforces that with a static check,
the same discipline `apex/research_lab/shadow.py` already uses for shadow isolation.

The weight construction here (`naive_vol_target_weights`) is an INDEPENDENT, simple projection -- sign(signal), scaled by
confidence and inverse forecast volatility, vol-targeted and gross-capped -- and is explicitly NOT the frozen APEX-V1
sizing rule (that rule lives in `apex.intraday.strategy_gate` and `apex.intraday.entry_engine`, and is untouched by this
module). It exists to give the translator and later phases (shadow candidates, the vectorized accelerator, Fincept's
portfolio screen) a common weight vocabulary to work with; it is never compared to, or substituted for, V1's own decisions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from apex.intraday.risk_engine import RiskLimits

ANALYSIS_LABEL = "TARGET_WEIGHT_ANALYSIS"


class TargetWeightError(ValueError):
    pass


@dataclass(frozen=True)
class TargetPortfolio:
    """weights sums with `cash_weight` to 1.0 (within `tol`); no single weight's magnitude exceeds `max_position_weight`."""
    weights: dict[str, float]
    cash_weight: float
    as_of: str
    label: str = ANALYSIS_LABEL
    max_position_weight: float = 1.0
    tol: float = 1e-6

    def __post_init__(self) -> None:
        if self.label != ANALYSIS_LABEL:
            raise TargetWeightError(f"a TargetPortfolio must carry label={ANALYSIS_LABEL!r}, got {self.label!r}")
        total = sum(abs(w) for w in self.weights.values()) + abs(self.cash_weight)
        if abs(total - 1.0) > max(self.tol, 1e-6) * max(1, len(self.weights)):
            raise TargetWeightError(f"weights + cash_weight must sum (in absolute value) to 1.0, got {total:.6f}")
        over = {k: v for k, v in self.weights.items() if abs(v) > self.max_position_weight + self.tol}
        if over:
            raise TargetWeightError(f"weight(s) exceed max_position_weight={self.max_position_weight}: {over}")


def naive_vol_target_weights(observations: list, *, vol_target: float = 0.05, max_gross: float = 0.5, max_position_weight: float = 0.25,
                              vol_floor: float = 1e-4, as_of: str = "") -> TargetPortfolio:
    """`observations`: objects with `.ticker`, `.signal`, `.confidence`, `.forecast_vol` (a `SignalObservation` or any
    structurally-compatible stand-in). `raw_i = sign(signal_i) * min(1, confidence_i) * vol_target / max(forecast_vol_i,
    vol_floor)`, then uniformly scaled down (never up) if gross exposure would exceed `max_gross`, then clipped per-asset
    to `max_position_weight` with the freed weight returned to cash -- so the result is always a valid `TargetPortfolio`."""
    raw = {}
    for o in observations:
        if o.signal == 0 or not (o.confidence == o.confidence) or o.confidence <= 0:  # NaN-safe: NaN != NaN
            continue
        sign = 1.0 if o.signal > 0 else -1.0
        raw[o.ticker] = sign * min(1.0, float(o.confidence)) * vol_target / max(float(o.forecast_vol), vol_floor)
    gross = sum(abs(w) for w in raw.values())
    scale = min(1.0, max_gross / gross) if gross > max_gross else 1.0
    scaled = {k: v * scale for k, v in raw.items()}
    clipped = {k: max(-max_position_weight, min(max_position_weight, v)) for k, v in scaled.items()}
    cash = 1.0 - sum(abs(w) for w in clipped.values())
    return TargetPortfolio(weights=clipped, cash_weight=cash, as_of=as_of, max_position_weight=max_position_weight)


@dataclass(frozen=True)
class PortfolioAdjustment:
    symbol: str
    current_weight: float
    target_weight: float
    delta_weight: float
    requested_value: float
    requested_quantity: float
    reason: str
    label: str = ANALYSIS_LABEL

    def __post_init__(self) -> None:
        if self.label != ANALYSIS_LABEL:
            raise TargetWeightError(f"a PortfolioAdjustment must carry label={ANALYSIS_LABEL!r}, got {self.label!r}")


class TargetWeightTranslator:
    """Computes the ANALYSIS-only adjustment from current holdings to a `TargetPortfolio`, overlaid with the frozen
    `RiskLimits` (read-only: this never calls `RiskEngine.approve_entry`, it only reuses the same numeric limits so the
    analysis is not more permissive than the real risk engine would be). It never places, routes, or returns anything
    resembling a `PaperOrder`; `requested_quantity` is a plain float, deliberately not `apex.intraday.order.PaperOrder`."""

    def __init__(self, limits: RiskLimits = RiskLimits()) -> None:
        self.limits = limits

    def translate(self, target: TargetPortfolio, current_prices: Mapping[str, float], current_quantities: Mapping[str, float], equity: float) -> list[PortfolioAdjustment]:
        if equity <= 0:
            raise TargetWeightError("equity must be positive")
        out: list[PortfolioAdjustment] = []
        symbols = sorted(set(target.weights) | set(current_quantities))
        for sym in symbols:
            price = current_prices.get(sym)
            cur_qty = current_quantities.get(sym, 0.0)
            cur_value = cur_qty * price if price else 0.0
            cur_w = cur_value / equity
            tgt_w = target.weights.get(sym, 0.0)
            capped_w = max(-self.limits.max_position_weight_pct, min(self.limits.max_position_weight_pct, tgt_w))
            reason = "target" if capped_w == tgt_w else f"clipped to max_position_weight_pct={self.limits.max_position_weight_pct}"
            delta_w = capped_w - cur_w
            req_value = delta_w * equity
            if self.limits.max_single_position_value and abs(capped_w * equity) > self.limits.max_single_position_value:
                capped_w = (self.limits.max_single_position_value / equity) * (1.0 if capped_w >= 0 else -1.0)
                delta_w, req_value, reason = capped_w - cur_w, (capped_w - cur_w) * equity, f"clipped to max_single_position_value={self.limits.max_single_position_value}"
            req_qty = (req_value / price) if price else 0.0
            out.append(PortfolioAdjustment(symbol=sym, current_weight=cur_w, target_weight=capped_w, delta_weight=delta_w, requested_value=req_value,
                                            requested_quantity=req_qty, reason=reason))
        gross_after = sum(abs(a.target_weight) for a in out)
        if gross_after > self.limits.max_gross_exposure_pct + 1e-9:
            scale = self.limits.max_gross_exposure_pct / gross_after
            out = [PortfolioAdjustment(a.symbol, a.current_weight, a.target_weight * scale, a.target_weight * scale - a.current_weight,
                                       (a.target_weight * scale - a.current_weight) * equity, ((a.target_weight * scale - a.current_weight) * equity / current_prices[a.symbol]) if current_prices.get(a.symbol) else 0.0,
                                       f"scaled by {scale:.4f} to respect max_gross_exposure_pct={self.limits.max_gross_exposure_pct}") for a in out]
        return out
