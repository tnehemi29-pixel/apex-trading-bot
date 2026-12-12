"""Signal production for the paper loop (Phase 10, sections 5 and 8).

The Phase 3 signal-state engine never had a producer ("an upstream caller, not yet built"). `FrozenV1SignalSource` is that caller for APEX-V1.
It introduces no rule: models, parameters, regime method and universe come from the ACTIVE ARTIFACT (the content-addressed frozen definition
the manifest points at), and the eligibility / sizing gate stays `apex.intraday.strategy_gate`.

Mapping of the frozen daily rule onto an intraday evaluation (documented, not tuned):
  * the models are fitted ONCE per trading day on COMPLETED daily closes strictly before the session date (no partial-session data in the fit);
  * the signal series is those completed closes plus the current session's latest VALIDATED intraday close as today's provisional close --
    which is what running the frozen daily job intraday does (a daily provider returns the partial current bar);
  * regime = `threshold_regime` on that same series; confidence / forecast_vol / expected_return come from the same EnsembleModel.
No later timestamp is used: the history callback may only return closes before the session date.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np
import pandas as pd

from apex.ensemble.aggregation import EnsembleModel
from apex.intraday.portfolio_engine import MarketDataSlice
from apex.intraday.signal_state import SignalObservation
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel
from apex.ops.timeutil import require_aware, session_date
from apex.regime.labeling import threshold_regime
from apex.research_lab.common import GovernanceError

History = Callable[[str, str], pd.Series]  # (ticker, session_date 'YYYY-MM-DD') -> completed daily closes strictly before that date, tz-naive index


class SignalSource(Protocol):
    universe: tuple[str, ...]
    model_version: str
    strategy_version: str

    def observations(self, now: pd.Timestamp, slices: dict[str, MarketDataSlice]) -> list[SignalObservation]: ...


def load_frozen_definition(gov: Any, artifact_hash: str) -> dict:
    """Reads the manifest's CONFIG artifact, verifying its content hash first (fail closed)."""
    if not gov.artifacts.verify_config(artifact_hash):
        raise GovernanceError(f"active artifact {artifact_hash[:12]} is missing or fails its content hash; refusing to build signals from it")
    payload = json.loads(gov.artifacts.path_for(artifact_hash).read_text(encoding="utf-8"))
    if payload.get("kind") != "CONFIG" or "strategy" not in payload.get("config", {}):
        raise GovernanceError("active artifact is not a frozen strategy definition")
    return payload["config"]


@dataclass
class FrozenV1SignalSource:
    definition: dict
    history: History
    model_version: str
    strategy_version: str
    universe: tuple[str, ...] = ()
    skipped: dict[str, str] = field(default_factory=dict)  # ticker -> why no observation was produced in the last call
    _fits: dict[tuple[str, str], EnsembleModel] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        s = self.definition["strategy"]
        if s["strategy_version"] != self.strategy_version:
            raise GovernanceError(f"signal source built for {s['strategy_version']} but the session runs {self.strategy_version}")
        self.universe = tuple(s["universe"])
        self._rw, self._vw = int(s["regime_method"]["return_window"]), int(s["regime_method"]["vol_window"])
        self._mom, self._mr = dict(s["model"]["momentum"]), dict(s["model"]["mean_reversion"])

    def _fit(self, ticker: str, day: str, closes: pd.Series) -> EnsembleModel:
        key = (ticker, day)
        if key not in self._fits:
            for k in [k for k in self._fits if k[1] != day]:  # bounded: only today's fits are kept
                del self._fits[k]
            model = EnsembleModel([MomentumModel(**self._mom), MeanReversionModel(**self._mr)])
            model.fit(pd.DataFrame(index=closes.index), closes)
            self._fits[key] = model
        return self._fits[key]

    def observations(self, now: pd.Timestamp, slices: dict[str, MarketDataSlice]) -> list[SignalObservation]:
        now = require_aware(now, "now")
        day = session_date(now)
        self.skipped = {}
        out: list[SignalObservation] = []
        for ticker in self.universe:
            sl = slices.get(ticker)
            if sl is None or sl.bar is None:
                self.skipped[ticker] = "no validated bar"
                continue
            try:
                closes = self.history(ticker, day)
            except Exception as exc:  # noqa: BLE001 -- one asset's daily history failing (a vendor gap, a network error) must not disable every other asset: fail closed for THAT asset only
                self.skipped[ticker] = f"daily history unavailable ({type(exc).__name__}: {exc})"[:200]
                continue
            if closes is None or len(closes) < max(self._rw, self._vw, 2 * max(self._mom.get("lookback", 20), self._mr.get("window", 20))) + 5:
                self.skipped[ticker] = "insufficient completed daily history"
                continue
            if len(closes) and pd.Timestamp(closes.index[-1]) >= pd.Timestamp(day):
                raise GovernanceError(f"history for {ticker} contains a close on/after the session date {day}: look-ahead")
            model = self._fit(ticker, day, closes)
            ext = pd.concat([closes, pd.Series([float(sl.bar.close)], index=[pd.Timestamp(day)])])
            o = model.predict(pd.DataFrame(index=ext.index), ext)
            er, conf, fv = float(o.expected_return.iloc[-1]), float(o.confidence.iloc[-1]), float(o.expected_volatility.iloc[-1])
            if not all(np.isfinite(x) for x in (er, conf, fv)):
                self.skipped[ticker] = "model output not finite"
                continue
            regime = str(threshold_regime(ext, self._rw, self._vw).iloc[-1])
            out.append(SignalObservation(
                ticker=ticker, market_timestamp=sl.bar.market_timestamp, evaluation_timestamp=now, signal=er, confidence=conf, forecast_vol=fv, regime=regime,
                model_version=self.model_version, strategy_version=self.strategy_version, received_timestamp=sl.bar.received_timestamp,
            ))
        return out
