"""Phase 17 -- wiring Phases 12-16 into the real prospective paper session, in SHADOW / OBSERVE-ONLY mode.

Attached to `PaperSystem` exactly like Phase 11's `ProspectiveService` (`system.integration: Phase17Integration | None`,
`None` by default -- so a home that does not explicitly opt in sees ZERO code-path change). Every hook here is
READ-ONLY over the real engine/session state (`rt.engine.position_registry`, `rt.engine.ledger`, the cycle's own
already-computed `out.result.portfolio_state`); nothing here can call an order-submission, risk-decision, or model-
activation function (`apex.ops.static_audit.integration_cannot_mutate_paper_state` proves that by import closure, the
same discipline as `target_weights.py`/`research_factory.py`/etc). The DEFINITIVE proof is behavioral:
`tests/test_p17_integration.py::test_a_deterministic_session_is_byte_identical_with_integration_on_or_off` runs the
identical session twice, once with every flag on and once with `integration=None`, and asserts every real paper store
is byte-identical.

Every hook is wrapped so a failure here can NEVER halt or corrupt the real session -- it is recorded as an incident
(reusing `apex.ops.incidents.IncidentLog`, the same pattern `ProspectiveService` already uses) and the real cycle/close
proceeds exactly as it would have with `integration=None`.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

from apex.ops.health import ComponentStatus, HealthRegistry
from apex.ops.incidents import IncidentClass, IncidentLog, IssueType, Severity
from apex.quant.event_bus import EventBus
from apex.quant.events import from_fill, from_paper_order, from_portfolio_row, from_position_row, from_signal_observation
from apex.quant.learning_safety import LearningConfig
from apex.quant.provenance import VersionStamp
from apex.quant.research_case import ResearchCaseStore
from apex.quant.research_factory import ResearchIdeaGenerator, StructuredHypothesis
from apex.quant.target_weights import TargetWeightTranslator, naive_vol_target_weights
from apex.quant.trade_learning import TradeLearningError, TradeLearningStore, build_trade_learning_record
from apex.research_lab.common import JsonlStore, hash_of, to_plain

INTEGRATION_COMPONENTS = ("event_projection", "target_weight_shadow", "research_triggering", "research_factory", "research_council", "vector_accelerator", "research_memory", "api_server")
DIFFERENCE_CATEGORIES = ("NO_DIFFERENCE", "WEIGHT_SIZING_DIFFERENCE", "RISK_DIFFERENCE", "TIMING_DIFFERENCE", "POSITION_STATE_DIFFERENCE", "DATA_DIFFERENCE", "SIGNAL_DIFFERENCE", "UNAVAILABLE")
SHADOW_MODE = "TARGET_WEIGHT_SHADOW"


@dataclass(frozen=True)
class IntegrationConfig:
    """Section 45's kill switches. Every flag defaults OFF: importing or attaching this module changes nothing until a
    deployment explicitly opts in, one integration at a time. `LIVE_SESSION_PROJECTION` mode is implied by
    `enable_event_projection=True` during a real running session (as opposed to `HISTORICAL_REPLAY`, which is
    `apex.quant.replay.project_session` run afterward over completed stores -- section 5)."""
    enable_event_projection: bool = False
    enable_target_weight_shadow: bool = False
    enable_research_triggers: bool = False  # the STRUCTURED-hypothesis + case-linking layer on top of the drift->ResearchTrigger->ResearchQueue chain that already exists (Phase 11)
    enable_research_factory_draft: bool = False
    enable_ai_council_scheduling: bool = False  # records a schedule DECISION only; the council itself always runs offline (sections 17, 26)
    enable_vector_screening_hook: bool = False  # records availability/schedule only; screening itself always runs offline (section 24)
    enable_api: bool = False  # provenance flag: whether an API server MAY be started against this deployment (starting one is a separate, explicit action)

    def config_version(self) -> str:
        return "ICFG-" + hash_of(dataclasses.asdict(self))[:16]

    def enabled(self) -> tuple[str, ...]:
        pairs = (("event_projection", self.enable_event_projection), ("target_weight_shadow", self.enable_target_weight_shadow),
                 ("research_triggering", self.enable_research_triggers), ("research_factory", self.enable_research_factory_draft),
                 ("research_council", self.enable_ai_council_scheduling), ("vector_accelerator", self.enable_vector_screening_hook),
                 ("api_server", self.enable_api))
        return tuple(n for n, on in pairs if on)

    def disabled(self) -> tuple[str, ...]:
        return tuple(n for n in INTEGRATION_COMPONENTS if n not in self.enabled() and n != "research_memory")


@dataclass(frozen=True)
class TargetWeightShadowRecord:
    """Section 8's exact field list. `mode` is always `TARGET_WEIGHT_SHADOW` -- constructing one with any other value
    is refused, mirroring the discipline `apex.research_lab.shadow.ShadowRecord` already uses for a different (model
    candidate) shadow concept; the two are deliberately separate classes so they are never confused."""
    timestamp: str
    session_id: str
    asset: str
    current_weight: float
    target_weight: float
    delta_weight: float
    current_position: float
    existing_signal: float | None
    existing_order_action: str
    risk_state: str
    mode: str = SHADOW_MODE

    def __post_init__(self) -> None:
        if self.mode != SHADOW_MODE:
            raise ValueError(f"a TargetWeightShadowRecord must carry mode={SHADOW_MODE!r}, got {self.mode!r}")


@dataclass(frozen=True)
class ShadowComparison:
    asset: str
    category: str
    detail: str

    def __post_init__(self) -> None:
        if self.category not in DIFFERENCE_CATEGORIES:
            raise ValueError(f"category must be one of {DIFFERENCE_CATEGORIES}, got {self.category!r}")


def classify_shadow_difference(asset: str, existing_order_action: str, target_delta_weight: float, current_signal_available: bool, risk_halted: bool, data_stale: bool,
                               weight_tol: float = 0.02) -> ShadowComparison:
    """Deterministic classification (section 10). Never labels a difference a bug -- it names a CATEGORY, and the
    evidence needed to investigate it is in the `TargetWeightShadowRecord` this accompanies."""
    if data_stale:
        return ShadowComparison(asset, "DATA_DIFFERENCE", "market data was stale or unavailable for this evaluation")
    if not current_signal_available:
        return ShadowComparison(asset, "UNAVAILABLE", "no signal observation was produced this cycle")
    if risk_halted:
        return ShadowComparison(asset, "RISK_DIFFERENCE", "the risk engine is halted; the existing pipeline could not act regardless of target weight")
    traded = existing_order_action != "HOLD"
    wants_trade = abs(target_delta_weight) > weight_tol
    if traded == wants_trade:
        return ShadowComparison(asset, "NO_DIFFERENCE" if not wants_trade else "WEIGHT_SIZING_DIFFERENCE",
                                "both agree on trade/no-trade" if not wants_trade else "both would trade; sizing may differ")
    return ShadowComparison(asset, "SIGNAL_DIFFERENCE", f"existing pipeline action={existing_order_action!r} vs target-weight intent-to-trade={wants_trade}")


class Phase17Integration:
    """Attached to `PaperSystem` as `system.integration`. `ops`, `version` (a `VersionStamp` derived from the session's
    own manifest, never guessed -- Phase 12's own principle) and `config` are fixed at construction; everything else is
    per-cycle/per-close state."""

    def __init__(self, ops: Any, config: IntegrationConfig, session_id: str, version: VersionStamp | None = None,
                learning_config: LearningConfig | None = None) -> None:
        self.ops, self.config, self.session_id = ops, config, session_id
        self._version = version  # usually None at construction: the session manifest does not exist yet (Phase17Integration is built before run_session starts)
        self.incidents = IncidentLog(ops)
        self._pdir = ops.root / "prospective"
        self._pdir.mkdir(parents=True, exist_ok=True)
        self.events = EventBus(self._pdir / "events" / f"{session_id}.jsonl") if config.enable_event_projection else None
        self.shadow_store = JsonlStore(self._pdir / "target_weight_shadow.jsonl") if config.enable_target_weight_shadow else None
        self.cases = ResearchCaseStore(self._pdir / "research_cases.jsonl")
        self.health = HealthRegistry(self._pdir / "integration_health.jsonl", ops.clock, components=INTEGRATION_COMPONENTS)
        for name in INTEGRATION_COMPONENTS:
            if name not in config.enabled() and name != "research_memory":
                self.health.disable(name, "disabled by IntegrationConfig")
        # Phase 18: OBSERVATION-layer recording only (never pattern detection, hypothesis generation, or anything
        # downstream of it -- that stays a separate, offline workflow, exactly like Phase 17 keeps research
        # EXECUTION offline while only queueing here). A completely separate health registry, so a Phase 18 failure
        # can never be confused with, or silently absorbed into, Phase 17's own health keys.
        self.learning_config = learning_config
        self._learning_enabled = learning_config is not None and learning_config.enable_continuous_learning
        self.learning_store = TradeLearningStore(self._pdir / "learning_records.jsonl") if self._learning_enabled else None
        self.learning_health = HealthRegistry(self._pdir / "learning_health.jsonl", ops.clock, components=("continuous_learning",)) if self._learning_enabled else None

    def _version_from(self, rt: Any) -> VersionStamp | None:
        """Derived from `rt.session` (the session's own manifest, already in memory) the first time a real `rt` is
        available -- never guessed, and computed only once per session (Phase 12's own provenance principle)."""
        if self._version is None and getattr(rt, "session", None) is not None:
            m = rt.session
            code = m.code_version if m.working_tree_clean else f"dirty:{m.code_version}"
            self._version = VersionStamp(code_version=code, system_version=m.system_version, strategy_version=m.strategy_version, model_version=m.model_version,
                                         feature_version=m.feature_set_version, config_version=m.config_version)
        return self._version

    @property
    def version(self) -> VersionStamp | None:
        return self._version

    # ------------------------------------------------------------------ safety wrapper
    def _guarded(self, component: str, fn: Callable[[], None]) -> None:
        try:
            fn()
            self.health.report_success(component)
        except Exception as exc:  # noqa: BLE001 -- an integration failure is recorded; it NEVER raises into the real session
            self.health.report_error(component, f"{type(exc).__name__}: {exc}")
            self.incidents.open(component, IncidentClass.INFRASTRUCTURE, IssueType.IMPLEMENTATION_BUG, Severity.WARNING,
                                f"Phase 17 {component} failed: {type(exc).__name__}: {exc}"[:220], session_id=self.session_id, dedupe_key=f"p17-{component}-{self.session_id}")

    # ------------------------------------------------------------------ per-cycle (section 3, 7-10)
    def on_cycle(self, rt: Any, t: pd.Timestamp, obs: list, slices: dict, out: Any) -> None:
        self._version_from(rt)
        if self.config.enable_event_projection:
            self._guarded("event_projection", lambda: self._project_cycle(rt, t, obs, slices, out))
        if self.config.enable_target_weight_shadow:
            self._guarded("target_weight_shadow", lambda: self._shadow_cycle(rt, t, obs, slices, out))

    def _project_cycle(self, rt: Any, t: pd.Timestamp, obs: list, slices: dict, out: Any) -> None:
        assert self.events is not None
        for o in obs:
            self.events.append(from_signal_observation(o, now=t, session_id=self.session_id, version=self.version))
        result = getattr(out, "result", None)
        if result is None:
            return
        for ticker, er in list(result.entry_results.items()) + list(result.exit_results.items()):
            order = getattr(er, "order", None)
            if order is None:
                continue
            self.events.append(from_paper_order(order, now=t, session_id=self.session_id, version=self.version))
            for fill in order.fills:
                self.events.append(from_fill(fill, ticker, session_id=self.session_id, version=self.version))
        prices = {tk: s.bar.close for tk, s in slices.items() if s.bar is not None}
        for rec in rt.engine.position_registry.open_positions():
            mark = prices.get(rec.ticker, rec.entry_price)
            row = {"timestamp": str(t), "ticker": rec.ticker, "quantity": rec.quantity, "entry_price": rec.entry_price, "mark_price": mark,
                  "market_value": rec.quantity * rec.contract_multiplier * mark}
            self.events.append(from_position_row(row, session_id=self.session_id, version=self.version))
        ps = result.portfolio_state
        prow = {"timestamp": str(t), "prov_session_id": self.session_id, "cash": ps.cash, "equity": ps.equity, "long_exposure": ps.long_exposure,
               "short_exposure": ps.short_exposure, "realized_pnl": ps.realized_pnl, "unrealized_pnl": ps.unrealized_pnl}
        self.events.append(from_portfolio_row(prow, version=self.version))

    def _shadow_cycle(self, rt: Any, t: pd.Timestamp, obs: list, slices: dict, out: Any) -> None:
        result = getattr(out, "result", None)
        if result is None or not obs:
            return
        target = naive_vol_target_weights(obs, as_of=str(t))
        translator = TargetWeightTranslator(rt.engine.risk_engine.limits)
        prices = {tk: s.bar.close for tk, s in slices.items() if s.bar is not None}
        positions = {rec.ticker: rec.quantity * (1.0 if rec.direction == "long" else -1.0) for rec in rt.engine.position_registry.open_positions()}
        equity = float(result.portfolio_state.equity)
        if equity <= 0:
            return
        adjustments = translator.translate(target, prices, positions, equity)
        risk_state = result.portfolio_state.risk_state.value if hasattr(result.portfolio_state.risk_state, "value") else str(result.portfolio_state.risk_state)
        by_ticker_signal = {o.ticker: o for o in obs}
        rows = []
        for adj in adjustments:
            er, xr = result.entry_results.get(adj.symbol), result.exit_results.get(adj.symbol)
            action = "BUY" if (er and er.order is not None and getattr(er.order, "direction", "") == "buy") else \
                     "SELL" if ((er and er.order is not None and getattr(er.order, "direction", "") == "sell") or (xr and xr.order is not None)) else "HOLD"
            sig = by_ticker_signal.get(adj.symbol)
            rec = TargetWeightShadowRecord(timestamp=str(t), session_id=self.session_id, asset=adj.symbol, current_weight=adj.current_weight, target_weight=adj.target_weight,
                                           delta_weight=adj.delta_weight, current_position=positions.get(adj.symbol, 0.0), existing_signal=(sig.signal if sig else None),
                                           existing_order_action=action, risk_state=risk_state)
            comparison = classify_shadow_difference(adj.symbol, action, adj.delta_weight, sig is not None, risk_state != "NORMAL", data_stale=adj.symbol not in prices)
            rows.append((rec, comparison))
        assert self.shadow_store is not None
        for rec, cmp in rows:
            self.shadow_store.append({**to_plain(rec), "difference_category": cmp.category, "difference_detail": cmp.detail})

    # ------------------------------------------------------------------ close (sections 13-15, 26)
    def on_close(self, rt: Any, plan: Any, drift_new_events: list | None = None) -> dict:
        """Called from the daily close. `drift_new_events` are the `ResearchEvent`s the Phase 11 drift monitor ALREADY
        recorded this close (the drift->trigger->queue chain itself is untouched and unchanged); this method only adds
        the structured-hypothesis + linked-case layer on top of events that chain already produced."""
        self._version_from(rt)
        out: dict = {"integration_config_version": self.config.config_version(), "enabled": list(self.config.enabled()), "disabled": list(self.config.disabled())}
        if self.config.enable_research_triggers and drift_new_events:
            cases: list[str] = []
            self._guarded("research_triggering", lambda: cases.extend(self._link_cases(drift_new_events)))
            out["research_case_ids"] = cases
        if self.events is not None:
            out["event_count"] = len(self.events.read_all())
            out["ordering_problems"] = [dataclasses.asdict(p) for p in self.events.verify_order()]
        if self.shadow_store is not None:
            rows = [r for r in self.shadow_store.read_all() if r["session_id"] == self.session_id]
            out["target_weight_shadow_count"] = len(rows)
            out["target_weight_shadow_categories"] = {c: sum(1 for r in rows if r["difference_category"] == c) for c in DIFFERENCE_CATEGORIES}
        if self.learning_store is not None:
            n = [0]
            self._guarded_learning(lambda: n.__setitem__(0, self._learning_cycle()))
            out["continuous_learning_records"] = n[0]
        return out

    def _guarded_learning(self, fn: Callable[[], None]) -> None:
        """A separate guard from `_guarded` (Phase 17's own), reporting to `learning_health`/an independent incident
        dedupe key -- a Phase 18 recording failure is never confused with a Phase 17 one, and, exactly like every
        other hook here, can never halt or corrupt the real session."""
        assert self.learning_health is not None
        try:
            fn()
            self.learning_health.report_success("continuous_learning")
        except Exception as exc:  # noqa: BLE001 -- recorded as an incident; never raises into the real session
            self.learning_health.report_error("continuous_learning", f"{type(exc).__name__}: {exc}")
            self.incidents.open("continuous_learning", IncidentClass.INFRASTRUCTURE, IssueType.IMPLEMENTATION_BUG, Severity.WARNING,
                                f"Phase 18 continuous_learning failed: {type(exc).__name__}: {exc}"[:220], session_id=self.session_id,
                                dedupe_key=f"p18-continuous_learning-{self.session_id}")

    def _learning_cycle(self) -> int:
        """OBSERVATION only: for every position that CLOSED this session, build and store its
        `TradeLearningRecord` (`apex.quant.trade_learning`, unmodified). Never runs pattern detection, hypothesis
        generation, or anything that could propose a strategy change -- that stays a separate, explicitly-invoked,
        offline workflow, so the daily close's own latency is bounded and a single trade can never, even in
        principle, trigger research from inside the close itself."""
        assert self.learning_store is not None
        closed_path = self.ops.paper_dir / "stores" / "closed_trades.csv"
        if not closed_path.exists():
            return 0
        closed = pd.read_csv(closed_path)
        rows = closed[closed["prov_session_id"] == self.session_id]
        n = 0
        for _, row in rows.iterrows():
            try:
                rec = build_trade_learning_record(self.ops, row["prov_session_id"], row["position_id"])
            except TradeLearningError:
                continue  # an incomplete or unjoinable row is skipped, not fabricated
            if self.learning_store.record(rec):
                n += 1
        return n

    def _link_cases(self, drift_new_events: list) -> list[str]:
        gen = ResearchIdeaGenerator()
        ids = []
        for event in drift_new_events:
            hyp: StructuredHypothesis | None
            try:
                hyp = gen.from_drift_event(event)
            except Exception:  # noqa: BLE001 -- a malformed event yields no hypothesis, not a crash (section 21's quality gate)
                hyp = None
            case = self.cases.open_case(trigger_event_id=event.event_id, hypothesis_id=hyp.hypothesis_id if hyp else None)  # idempotent: same event -> same case, never duplicated
            ids.append(case.case_id)
        return ids

    # ------------------------------------------------------------------ scorecard (section 33)
    def scorecard(self) -> dict:
        snap = self.health.snapshot()

        def status(name: str) -> str:
            if name not in self.config.enabled() and name != "research_memory":
                return "NOT_APPLICABLE"
            s = snap[name]["status"]
            return "PASS" if s == ComponentStatus.HEALTHY.value else ("INSUFFICIENT_DATA" if s == ComponentStatus.DISABLED.value else "FAIL")
        out = {"event_projection_status": status("event_projection"), "target_weight_shadow_status": status("target_weight_shadow"),
              "research_trigger_status": status("research_triggering"), "research_factory_status": status("research_factory"),
              "AI_council_status": status("research_council"), "vector_screen_status": status("vector_accelerator"),
              "api_status": status("api_server")}
        if self.learning_config is not None:  # the key itself only appears for a caller that has explicitly opted into Phase 18 wiring at all --
            if self.learning_health is not None:  # a caller that never mentions `learning_config` sees the EXACT old scorecard shape, unchanged
                s = self.learning_health.snapshot()["continuous_learning"]["status"]
                out["continuous_learning_status"] = "PASS" if s == ComponentStatus.HEALTHY.value else "FAIL"
            else:
                out["continuous_learning_status"] = "NOT_APPLICABLE"
        return out
