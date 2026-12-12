"""Prospective drift monitoring against a FROZEN historical reference (Phase 11, sections 24-25).

Drift is a RESEARCH OBSERVATION: it is recorded as a Phase 8 `ResearchEvent` (and may queue a research task through the human-approved playbook), and it can never
change the active strategy, model, thresholds, universe, sizing or limits. Nothing here interprets drift as model failure.

Reference (frozen at deployment, content-hashed, immutable): for every asset, the V1 rule's own signal / confidence / forecast-vol series and regime labels over the
completed daily history before the first prospective session (the ensemble fitted once on that history, its in-sample daily outputs -- documented, not
out-of-sample), plus closes and, when a volume history is available, daily volume. Current: ONE observation per asset per prospective session (the closing
observation), so detectors stay `INSUFFICIENT_DATA` until enough sessions exist (`DriftConfig.min_obs`, 30) -- a small sample is never forced into a verdict.

Not monitored, and said so: FEATURE drift (V1 has no features), and PERFORMANCE drift until a frozen performance baseline is explicitly registered from a validated
research result (`register_performance_baseline`) -- inventing one from prospective results would be circular.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from apex.ensemble.aggregation import EnsembleModel
from apex.models.mean_reversion import MeanReversionModel
from apex.models.momentum import MomentumModel
from apex.ops.context import OpsContext
from apex.regime.labeling import threshold_regime
from apex.research_lab.common import IntegrityError, JsonlStore, canonical_json, hash_of, to_plain
from apex.research_lab.drift import (DEFAULT_DRIFT_CONFIG, DriftConfig, DriftResult, ResearchEventStore, detect_liquidity_drift, detect_model_confidence_drift, detect_regime_drift,
                                     detect_signal_drift, detect_volatility_drift, event_from_drift)
from apex.research_lab.triggers import ResearchQueue, trigger_from_event

History = Callable[[str, str], pd.Series]
DETECTORS = ("feature", "regime", "signal", "confidence", "volatility", "liquidity", "performance")


def reference_path(ops: OpsContext) -> Path:
    return ops.gov.root / "drift_reference.json"


def build_reference(definition: dict, history: History, tickers: list[str], as_of_date: str, volume_history: History | None = None, max_points: int = 1500) -> dict:
    """Compute the frozen reference from completed history strictly before `as_of_date`. Pure: writes nothing."""
    s = definition["strategy"]
    rw, vw = int(s["regime_method"]["return_window"]), int(s["regime_method"]["vol_window"])
    per: dict[str, dict] = {}
    for tk in tickers:
        closes = history(tk, as_of_date)
        if closes is None or len(closes) < 120:
            per[tk] = {"status": "UNAVAILABLE", "reason": "insufficient completed daily history"}
            continue
        model = EnsembleModel([MomentumModel(**s["model"]["momentum"]), MeanReversionModel(**s["model"]["mean_reversion"])])
        feats = pd.DataFrame(index=closes.index)
        model.fit(feats, closes)
        out = model.predict(feats, closes)
        reg = threshold_regime(closes, rw, vw)
        keep = lambda x: [None if not np.isfinite(v) else round(float(v), 9) for v in pd.Series(x).iloc[-max_points:]]  # noqa: E731
        per[tk] = {"status": "OK", "signal": keep(out.expected_return), "confidence": keep(out.confidence), "forecast_vol": keep(out.expected_volatility),
                   "regime": [str(v) for v in reg.iloc[-max_points:]], "close": keep(closes)}
        if volume_history is not None:
            vol = volume_history(tk, as_of_date)
            if vol is not None and len(vol) >= 30:
                per[tk]["volume"] = keep(vol)
    body = {"schema": 1, "as_of_date": as_of_date, "strategy_version": s["strategy_version"], "method": "V1 ensemble fitted once on completed daily history; in-sample daily outputs",
            "assets": per}
    return {**body, "reference_hash": hash_of(body)}


def save_reference(ops: OpsContext, ref: dict) -> Path:
    p = reference_path(ops)
    if p.exists():
        old = json.loads(p.read_text())
        if old.get("reference_hash") != ref["reference_hash"]:
            raise IntegrityError("a frozen drift reference already exists with different content; the reference is never replaced")
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(canonical_json(ref), encoding="utf-8")
    return p


def load_reference(ops: OpsContext) -> dict | None:
    p = reference_path(ops)
    if not p.exists():
        return None
    ref = json.loads(p.read_text())
    body = {k: v for k, v in ref.items() if k != "reference_hash"}
    if hash_of(body) != ref["reference_hash"]:
        raise IntegrityError("the frozen drift reference was modified (hash mismatch)")
    return ref


@dataclass
class DriftReport:
    date: str
    results: list[dict] = field(default_factory=list)
    new_events: list[str] = field(default_factory=list)
    queued_tasks: list[str] = field(default_factory=list)
    status: str = "OK"  # OK | NO_REFERENCE
    active_strategy_modified: bool = False  # always False by construction

    def summary(self) -> dict:
        by: dict[str, dict] = {}
        for r in self.results:
            d = by.setdefault(r["detector"], {"OK": 0, "INSUFFICIENT_DATA": 0, "UNAVAILABLE": 0, "drifted": 0})
            d[r["status"]] = d.get(r["status"], 0) + 1
            d["drifted"] += int(bool(r.get("drifted")))
        return {"date": self.date, "status": self.status, "by_detector": by, "new_events": self.new_events, "queued_tasks": self.queued_tasks, "active_strategy_modified": False}


class DriftMonitor:
    def __init__(self, ops: OpsContext, config: DriftConfig = DEFAULT_DRIFT_CONFIG) -> None:
        self.ops, self.config = ops, config
        self.obs = JsonlStore(ops.root / "prospective" / "drift_observations.jsonl")
        self.events = ResearchEventStore(ops.gov.root / "research_events.jsonl", ops.clock)
        self.queue = ResearchQueue(ops.gov.root / "research_queue.jsonl", ops.clock)
        self.perf_baseline_path = ops.gov.root / "performance_baseline.json"

    def record_observations(self, session_id: str, date: str, rows: list[dict]) -> int:
        have = {(r["date"], r["ticker"]) for r in self.obs.read_all()}
        n = 0
        for r in rows:
            if (date, r["ticker"]) not in have:
                self.obs.append({"session_id": session_id, "date": date, **to_plain(r)})
                n += 1
        return n

    def register_performance_baseline(self, baseline: Any) -> None:
        if self.perf_baseline_path.exists():
            raise IntegrityError("a frozen performance baseline is already registered")
        self.perf_baseline_path.write_text(canonical_json(to_plain(baseline)), encoding="utf-8")

    def run(self, date: str, performance_result: Any = None) -> DriftReport:
        ref = load_reference(self.ops)
        rep = DriftReport(date)
        if ref is None:
            rep.status = "NO_REFERENCE"
            return rep
        cur = pd.DataFrame(self.obs.read_all())
        results: list[DriftResult] = []
        for tk, r in ref["assets"].items():
            if r.get("status") != "OK":
                continue
            c = cur[cur["ticker"] == tk] if len(cur) else pd.DataFrame(columns=["signal", "confidence", "regime", "close", "volume"])
            col = lambda name, c=c: c[name] if name in c else pd.Series(dtype=float)  # noqa: E731
            results += [replace_target(x, tk) for x in detect_signal_drift(pd.Series(r["signal"], dtype=float), pd.to_numeric(col("signal"), errors="coerce"), self.config)]
            results += [replace_target(x, tk) for x in detect_model_confidence_drift(pd.Series(r["confidence"], dtype=float), pd.to_numeric(col("confidence"), errors="coerce"), self.config)]
            results += [replace_target(x, tk) for x in detect_regime_drift(pd.Series(r["regime"]), pd.Series(col("regime").dropna().astype(str)), self.config)]
            results += [replace_target(x, tk) for x in detect_volatility_drift(pd.Series(r["close"], dtype=float), pd.to_numeric(col("close"), errors="coerce"), self.config)]
            if "volume" in r:
                results += [replace_target(x, tk) for x in detect_liquidity_drift(pd.Series(r["volume"], dtype=float), pd.to_numeric(col("volume"), errors="coerce"), self.config)]
            else:
                results.append(DriftResult("liquidity", tk, "PSI+KS", None, None, None, "NONE", 0, 0, "UNAVAILABLE", "no volume history was available when the reference was frozen", "LIQUIDITY_DRIFT"))
        results.append(DriftResult("feature", "-", "PSI+KS", None, None, None, "NONE", 0, 0, "UNAVAILABLE", "APEX-V1 uses no engineered features", "FEATURE_DRIFT"))
        if performance_result is not None and self.perf_baseline_path.exists():
            from apex.research_lab.performance_drift import PerformanceBaseline, detect_performance_drift, performance_event_to_research_event
            b = PerformanceBaseline(**json.loads(self.perf_baseline_path.read_text()))
            for pe in detect_performance_drift(performance_result, b):
                results.append(DriftResult("performance", pe.metric, pe.methodology[:40], None, None, pe.status == "OK" and pe.severity != "NONE", pe.severity, 0, 0, pe.status, "", "PERFORMANCE_DRIFT"))
                ev = performance_event_to_research_event(pe, f"{date}T00:00:00+00:00")
                if ev is not None and self.events.record(ev):
                    rep.new_events.append(ev.event_id)
        else:
            results.append(DriftResult("performance", "-", "baseline", None, None, None, "NONE", 0, 0, "UNAVAILABLE", "no frozen performance baseline registered", "PERFORMANCE_DRIFT"))
        rep.results = [to_plain(x) for x in results]
        for x in results:
            ev = event_from_drift(x, f"{date}T00:00:00+00:00", context="prospective")
            if ev is not None and self.events.record(ev):
                rep.new_events.append(ev.event_id)
                trig = trigger_from_event(ev)
                if trig is not None:
                    rep.queued_tasks.append(self.queue.enqueue(trig).task_id)  # QUEUED only: running it needs a worker and a human-approved playbook entry
        return rep


def replace_target(r: DriftResult, ticker: str) -> DriftResult:
    import dataclasses
    return dataclasses.replace(r, target=f"{ticker}:{r.target}")
