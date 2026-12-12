"""Phase 18 -- the error/success attribution engine (sections 11-13). `TradeErrorAnalyzer.diagnose` reads ONLY a
`TradeLearningRecord` (built from real, already-recorded data -- `apex.quant.trade_learning`) and returns a
`TradeDiagnosis` whose every statement is explicitly tagged `OBSERVED_FACT`, `INFERENCE` or `HYPOTHESIS`. This is not
decoration: `TradeDiagnosis.__post_init__` REJECTS a statement whose kind and confidence are inconsistent (a
`HYPOTHESIS` can never carry confidence `CERTAIN`; an `OBSERVED_FACT` is always `CERTAIN`, since it is read directly
off the record, not inferred). The analyzer is entirely deterministic and rule-based -- no model, no LLM -- so a
diagnosis is exactly reproducible from the same `TradeLearningRecord`, and it analyzes wins the same way it analyzes
losses (section 11): the same statements, the same honesty about what is fact versus guess either way.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from apex.quant.trade_learning import EXPLANATORY_CATEGORIES, TradeLearningRecord
from apex.research_lab.common import hash_of, to_plain

CONFIDENCE_LEVELS = ("CERTAIN", "HIGH", "MODERATE", "LOW")
STATEMENT_KINDS = ("OBSERVED_FACT", "INFERENCE", "HYPOTHESIS")

#: costs (fees+slippage) at or above this fraction of |gross_pnl| are flagged as a material contributor to a loss
EXECUTION_COST_FRACTION = 0.25
#: a signal/confidence pair this strong that still lost is worth flagging as a possible misfire, not a routine loss
HIGH_CONFIDENCE_THRESHOLD = 0.7


class TradeDiagnosisError(ValueError):
    pass


@dataclass(frozen=True)
class DiagnosisStatement:
    kind: str  # OBSERVED_FACT | INFERENCE | HYPOTHESIS
    text: str
    confidence: str  # CERTAIN | HIGH | MODERATE | LOW

    def __post_init__(self) -> None:
        if self.kind not in STATEMENT_KINDS:
            raise TradeDiagnosisError(f"kind must be one of {STATEMENT_KINDS}, got {self.kind!r}")
        if self.confidence not in CONFIDENCE_LEVELS:
            raise TradeDiagnosisError(f"confidence must be one of {CONFIDENCE_LEVELS}, got {self.confidence!r}")
        if self.kind == "OBSERVED_FACT" and self.confidence != "CERTAIN":
            raise TradeDiagnosisError("an OBSERVED_FACT is read directly off the record; it is always CERTAIN, never inferred")
        if self.kind == "HYPOTHESIS" and self.confidence == "CERTAIN":
            raise TradeDiagnosisError("a HYPOTHESIS can never be CERTAIN -- that would make it an observed fact")
        if not self.text.strip():
            raise TradeDiagnosisError("a diagnosis statement must have text")


@dataclass(frozen=True)
class TradeDiagnosis:
    learning_id: str
    primary_factors: tuple[str, ...]  # from EXPLANATORY_CATEGORIES
    secondary_factors: tuple[str, ...]
    evidence: tuple[DiagnosisStatement, ...]
    confidence: str  # the diagnosis's OWN overall confidence -- the weakest of its HYPOTHESIS-kind statements, never invented separately
    uncertainty: tuple[str, ...] = ()  # named, explicit unknowns -- never silently dropped
    diagnosis_id: str = field(default="")

    def __post_init__(self) -> None:
        bad = (set(self.primary_factors) | set(self.secondary_factors)) - set(EXPLANATORY_CATEGORIES)
        if bad:
            raise TradeDiagnosisError(f"unknown explanatory categor{'y' if len(bad) == 1 else 'ies'} {sorted(bad)}")
        if self.confidence not in CONFIDENCE_LEVELS:
            raise TradeDiagnosisError(f"confidence must be one of {CONFIDENCE_LEVELS}, got {self.confidence!r}")
        if not self.diagnosis_id:
            object.__setattr__(self, "diagnosis_id", "DIAG-" + hash_of({"learning_id": self.learning_id, "evidence": [to_plain(e) for e in self.evidence]})[:16])

    def as_dict(self) -> dict:
        return to_plain(self)


_CONF_RANK = {"LOW": 0, "MODERATE": 1, "HIGH": 2, "CERTAIN": 3}


class TradeErrorAnalyzer:
    """Deterministic, rule-based. Every method call is a pure function of the `TradeLearningRecord` it is given --
    no state, no randomness, no model. A single trade can and usually does surface MULTIPLE contributing factors
    (section 5: never forced into one explanation)."""

    def diagnose(self, record: TradeLearningRecord) -> TradeDiagnosis:
        facts: list[DiagnosisStatement] = []
        hyps: list[DiagnosisStatement] = []
        primary: list[str] = []
        secondary: list[str] = []
        uncertainty: list[str] = []

        e, o, a = record.entry, record.outcome, record.analysis
        loss = a.trade_outcome == "LOSS"
        win = a.trade_outcome == "WIN"

        facts.append(DiagnosisStatement("OBSERVED_FACT", f"{record.asset} {a.trade_outcome.lower()}: net P&L {o.net_pnl:+.2f} ({o.return_pct:+.4%}) over {o.holding_period_seconds / 3600:.1f}h.",
                                        "CERTAIN"))
        facts.append(DiagnosisStatement("OBSERVED_FACT", f"Entry regime {e.entry_regime!r}, exit regime {o.exit_regime!r}.", "CERTAIN"))

        # regime mismatch: a FACT that the regime changed; an INFERENCE (not certain) about its relevance. On a LOSS
        # this is a primary candidate factor; on a WIN the same fact is worth keeping (it may explain the win, or may
        # simply be incidental) but is not promoted to "the reason it went wrong", since nothing went wrong.
        if e.entry_regime is not None and o.exit_regime is not None and e.entry_regime != o.exit_regime:
            (primary if loss else secondary).append("REGIME_MISMATCH")
            hyps.append(DiagnosisStatement("INFERENCE", f"The regime changed from {e.entry_regime!r} to {o.exit_regime!r} during the holding period, which may have "
                                          f"invalidated the entry's own regime-conditional assumption.", "MODERATE"))

        # execution cost: a FACT about the magnitude; promoted to a primary factor only past a materiality threshold,
        # kept as a secondary (observed but not decisive) factor below it.
        cost = o.fees + o.slippage
        if abs(o.gross_pnl) > 0:
            cost_frac = cost / abs(o.gross_pnl)
            facts.append(DiagnosisStatement("OBSERVED_FACT", f"Fees + slippage were {cost:.2f}, {cost_frac:.1%} of gross P&L {o.gross_pnl:+.2f}.", "CERTAIN"))
            if loss and cost_frac >= EXECUTION_COST_FRACTION:
                primary.append("EXECUTION_COST")
                hyps.append(DiagnosisStatement("INFERENCE", f"Costs consumed {cost_frac:.1%} of the gross result; on a smaller adverse move this trade would have been a "
                                              f"win rather than a loss.", "MODERATE"))
            elif loss and cost > 0:
                secondary.append("EXECUTION_COST")

        # signal misfire: high-confidence signal that lost -- a genuine HYPOTHESIS, low confidence, never asserted as fact
        if loss and e.confidence >= HIGH_CONFIDENCE_THRESHOLD:
            primary.append("SIGNAL_MISFIRE")
            hyps.append(DiagnosisStatement("HYPOTHESIS", f"The entry signal ({e.entry_signal:+.4f}) carried confidence {e.confidence:.2f} (>= {HIGH_CONFIDENCE_THRESHOLD}) yet the trade "
                                          f"lost; the signal may have misfired, or this may be ordinary variance at this confidence level -- one trade cannot distinguish them.", "LOW"))

        # sizing: the frozen strategy's OWN vol-target sizing routinely approves less than it requests (a systematic,
        # expected reduction, not a per-trade anomaly) -- so this is only flagged when the reduction is an outlier
        # relative to that normal pattern, and even then only as a SECONDARY factor: a smaller position changes the
        # magnitude of a P&L, not whether the trade was right, so it is never promoted to primary on its own.
        if e.requested_size > 0:
            size_ratio = e.approved_size / e.requested_size
            facts.append(DiagnosisStatement("OBSERVED_FACT", f"Requested size {e.requested_size:.2f}, approved size {e.approved_size:.2f} ({size_ratio:.0%} of requested).", "CERTAIN"))
            if size_ratio < 0.3:  # well below the strategy's typical ~50% vol-target reduction
                secondary.append("RISK_BLOCK_SIDE_EFFECT")
                hyps.append(DiagnosisStatement("INFERENCE", f"The approved size ({size_ratio:.0%} of requested) is markedly smaller than this strategy's typical reduction; "
                                              f"whatever constrained it (a position or notional cap) materially reduced this trade's exposure.", "MODERATE"))

        # benchmark-relative: FACT is the numbers; the analyzer explicitly refuses to treat underperformance as proof (section 7)
        if a.excess_vs_benchmark is not None:
            facts.append(DiagnosisStatement("OBSERVED_FACT", f"Asset return over the hold was {a.asset_return_over_hold:+.4%} vs benchmark {a.benchmark_return_over_hold:+.4%} "
                                            f"(excess {a.excess_vs_benchmark:+.4%}).", "CERTAIN"))
            if loss and a.excess_vs_benchmark > 0:
                uncertainty.append("the trade lost but beat its benchmark over the same window -- broad market movement, not strategy-specific error, may be the larger factor")

        # success analysis (section 11): the SAME rigor for a strong winner -- never assumed to validate the strategy generally
        if win and e.confidence >= HIGH_CONFIDENCE_THRESHOLD:
            hyps.append(DiagnosisStatement("HYPOTHESIS", f"A high-confidence signal ({e.confidence:.2f}) produced a win; this is consistent with, but does not by itself confirm, the "
                                          f"signal's calibration -- a single winning trade is not evidence the strategy should be left unchanged.", "LOW"))

        if not primary:
            primary = ["UNEXPLAINED"] if loss else []
            if loss:
                uncertainty.append("no specific contributing factor crossed this analyzer's thresholds; the loss may be ordinary variance")

        overall = min((_CONF_RANK[s.confidence] for s in hyps if s.kind != "OBSERVED_FACT"), default=_CONF_RANK["MODERATE"])
        overall_conf = {v: k for k, v in _CONF_RANK.items()}[overall]
        primary_u = list(dict.fromkeys(primary))
        secondary_u = [c for c in dict.fromkeys(secondary) if c not in primary_u]
        return TradeDiagnosis(learning_id=record.learning_id, primary_factors=tuple(primary_u), secondary_factors=tuple(secondary_u),
                              evidence=tuple(facts + hyps), confidence=overall_conf, uncertainty=tuple(uncertainty))
