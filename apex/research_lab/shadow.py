"""Shadow mode and the SHADOW research portfolio (spec sections 21, 22, 32).

A SHADOW model receives the same market data as the active strategy and produces
HYPOTHETICAL signals and trades -- and nothing else. This module imports no
order, execution, broker or portfolio-engine code (enforced by
tests/test_research_isolation.py). The shadow portfolio is a separate, simple
return-accounting ledger stored in its own files; its P&L is never added to, or
reported alongside as part of, the active paper portfolio. Every record carries
`portfolio_type = SHADOW`; constructing one with any other type raises.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from apex.research import metrics as rm
from apex.research_lab.common import Clock, GovernanceError, JsonlStore, ModelState, PortfolioType, to_plain, utc_now
from apex.research_lab.lifecycle import ModelVersionRegistry
from apex.research_lab.models import ModelAdapter
from apex.research_lab.spec import ArmSpec
from apex.research_lab.walkforward import make_positions


@dataclass(frozen=True)
class ShadowRecord:
    timestamp: str
    asset: str
    shadow_model_version: str
    active_model_version: str | None
    active_signal: float | None  # the active strategy's target position (what it actually did / would do)
    shadow_signal: float | None  # the shadow model's target position
    active_prediction: float | None  # active model's expected return
    shadow_prediction: float | None
    regime: str | None
    hypothetical_trade: dict
    portfolio_type: str = PortfolioType.SHADOW.value

    def __post_init__(self) -> None:
        if self.portfolio_type != PortfolioType.SHADOW.value:
            raise GovernanceError(f"a shadow record must carry portfolio_type=SHADOW, got {self.portfolio_type!r}")


@dataclass
class ShadowPortfolio:
    """Separate research ledger. Equity evolves only from the shadow model's own hypothetical positions."""
    model_version: str
    initial_equity: float = 1.0
    equity: float = 1.0
    positions: dict[str, float] = field(default_factory=dict)
    last_close: dict[str, float] = field(default_factory=dict)
    portfolio_type: str = PortfolioType.SHADOW.value

    def __post_init__(self) -> None:
        if self.portfolio_type != PortfolioType.SHADOW.value:
            raise GovernanceError("ShadowPortfolio.portfolio_type must be SHADOW")
        self.equity = self.initial_equity if self.equity == 1.0 else self.equity

    def step(self, asset: str, close: float, target_position: float, cost_bps: float) -> dict:
        """Accounting identical to apex.research.backtest.net_strategy_returns: the position held INTO this bar earns
        this bar's return; the change to the new target pays turnover cost. Return is a fraction of equity."""
        prev_pos = self.positions.get(asset, 0.0)
        prev_close = self.last_close.get(asset)
        ret = (close / prev_close - 1) if prev_close else 0.0
        turnover = abs(target_position - prev_pos)
        pnl_fraction = prev_pos * ret - turnover * cost_bps / 10_000
        self.equity *= (1 + pnl_fraction)
        self.positions[asset], self.last_close[asset] = target_position, close
        return {"prev_position": prev_pos, "new_position": target_position, "asset_return": ret, "turnover": turnover, "cost_fraction": turnover * cost_bps / 10_000,
                "period_return": pnl_fraction, "shadow_equity": self.equity}


class ShadowStore:
    def __init__(self, directory: Path) -> None:
        self.records = JsonlStore(Path(directory) / "shadow_records.jsonl")
        self.portfolio = JsonlStore(Path(directory) / "shadow_portfolio.jsonl")

    def append(self, rec: ShadowRecord, ledger_row: Mapping[str, Any]) -> None:
        self.records.append(to_plain(rec))
        self.portfolio.append({"portfolio_type": PortfolioType.SHADOW.value, "timestamp": rec.timestamp, "asset": rec.asset,
                               "shadow_model_version": rec.shadow_model_version, **to_plain(ledger_row)})

    def load_records(self, model_version: str | None = None) -> list[dict]:
        return [r for r in self.records.read_all() if model_version is None or r["shadow_model_version"] == model_version]

    def load_ledger(self, model_version: str | None = None) -> list[dict]:
        return [r for r in self.portfolio.read_all() if model_version is None or r["shadow_model_version"] == model_version]

    def observation_count(self, model_version: str) -> int:
        return len(self.load_records(model_version))


class ShadowRunner:
    def __init__(self, model_version: str, adapters: Mapping[str, ModelAdapter], arm: ArmSpec, versions: ModelVersionRegistry, store: ShadowStore,
                 active_model_version: str | None = None, clock: Clock = utc_now) -> None:
        self.model_version = model_version
        self.adapters = dict(adapters)
        self.arm = arm
        self.versions = versions
        self.store = store
        self.active_model_version = active_model_version
        self.portfolio = ShadowPortfolio(model_version)
        self._clock = clock

    def record_bar(self, asset: str, features: pd.DataFrame, close: pd.Series, regime: str | None, active_signal: float | None,
                   active_prediction: float | None) -> ShadowRecord:
        """Called with the SAME history the active strategy used (through the current bar). Produces a hypothetical
        trade and stores it. Never places, routes or cancels an order."""
        if self.versions.get(self.model_version).state != ModelState.SHADOW:
            raise GovernanceError(f"{self.model_version} is not in SHADOW state; only SHADOW models may record shadow decisions")
        adapter = self.adapters[asset]
        out = adapter.predict(features, close)
        ts = close.index[-1]
        window = close.index[-1:]
        regimes = pd.Series([regime], index=window, dtype=object)  # an unknown regime never satisfies a configured regime gate
        pos = float(make_positions(out, regimes, self.arm, window).iloc[0])
        pred = out.expected_return.iloc[-1]
        prev = self.portfolio.positions.get(asset, 0.0)
        ledger = self.portfolio.step(asset, float(close.iloc[-1]), pos, self.arm.cost_bps)
        action = "HOLD" if pos == prev else ("BUY" if pos > prev else "SELL")
        rec = ShadowRecord(
            timestamp=pd.Timestamp(ts).isoformat(), asset=asset, shadow_model_version=self.model_version, active_model_version=self.active_model_version,
            active_signal=active_signal, shadow_signal=pos, active_prediction=active_prediction, shadow_prediction=None if pd.isna(pred) else float(pred), regime=regime,
            hypothetical_trade={"action": action, "from_position": prev, "to_position": pos, "hypothetical": True, "orders_placed": 0},
        )
        self.store.append(rec, ledger)
        return rec


def shadow_performance(store: ShadowStore, model_version: str) -> dict:
    """Metrics of the SHADOW portfolio only (its own equity path). Not comparable-by-addition to the active portfolio."""
    rows = [r for r in store.load_ledger(model_version)]
    if not rows:
        return {"portfolio_type": "SHADOW", "model_version": model_version, "observations": 0, "note": "no shadow observations yet"}
    r = pd.Series([x["period_return"] for x in rows])
    return {"portfolio_type": "SHADOW", "model_version": model_version, "observations": int(len(r)), "total_return": float((1 + r).prod() - 1),
            "max_drawdown": float(rm.max_drawdown(r)), "final_shadow_equity": rows[-1]["shadow_equity"],
            "note": "hypothetical; never combined with ACTIVE_PAPER P&L"}
