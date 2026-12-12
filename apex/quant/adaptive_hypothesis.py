"""Phase 18 -- turning an actionable pattern into research, without flooding the research queue (sections 23,
37-42). `AdaptiveHypothesisGenerator` produces Phase 14's OWN `StructuredHypothesis` (`apex.quant.research_factory`)
-- there is no second hypothesis schema here, and every field is grounded in a real `TradePattern`'s own recorded
numbers (never fabricated). Duplicate detection reuses Phase 14.5's `classify_hypothesis`/`ResearchMemory.find_similar`
verbatim (NEW / RELATED / DUPLICATE), so a hypothesis this pattern already produced -- or one an unrelated process
already drafted with near-identical wording -- is recognized as the SAME thing, not redrafted.

Two independent throttles, both deterministic (no wall-clock cooldown, since a paper session's own cadence already
sets the pace):
  - PER-PATTERN cooldown (`HypothesisCooldownLedger`): a pattern that already produced a hypothesis must gain
    `min_new_observations` more matching trades before it can produce another -- one loss cannot retrigger research
    on its own pattern indefinitely.
  - PER-FAMILY throttle (`generate_batch`): of several patterns sharing the same leading explanatory category (a
    broad "category=X" and several narrower "category=X+dimension=Y" variants), only the single highest-priority one
    is drafted per batch -- the rest are reported `FAMILY_THROTTLED`, not silently dropped.

Priority (`rank_patterns_for_research`) is by evidence BREADTH -- unique sessions, unique assets, observation count
-- and explicitly NEVER by P&L magnitude or win rate: a bigger loss is not a stronger case for research, broader and
more diverse evidence is. `UNEXPLAINED` has no mapped improvement category on purpose -- a loss with no rule-based
factor gives no actionable direction to hypothesize about, and forcing one would fabricate a mechanism.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from apex.quant.research_factory import ResearchIdeaGenerator, ResearchMemory, StructuredHypothesis
from apex.quant.trade_patterns import TradePattern
from apex.research_lab.common import Clock, JsonlStore, utc_now

HYPOTHESIS_CATEGORIES = ("SIGNAL_IMPROVEMENT", "REGIME_IMPROVEMENT", "TIMING_IMPROVEMENT", "SIZING_IMPROVEMENT", "EXECUTION_IMPROVEMENT",
                        "LIQUIDITY_IMPROVEMENT", "DATA_QUALITY_IMPROVEMENT", "MODEL_IMPROVEMENT")

#: UNEXPLAINED is deliberately absent -- it names no factor, so there is nothing to hypothesize an improvement about
_CATEGORY_BY_FACTOR = {
    "SIGNAL_MISFIRE": "SIGNAL_IMPROVEMENT", "REGIME_MISMATCH": "REGIME_IMPROVEMENT", "TIMING_ERROR": "TIMING_IMPROVEMENT",
    "SIZING_ERROR": "SIZING_IMPROVEMENT", "RISK_BLOCK_SIDE_EFFECT": "SIZING_IMPROVEMENT", "EXECUTION_COST": "EXECUTION_IMPROVEMENT",
    "LIQUIDITY_ISSUE": "LIQUIDITY_IMPROVEMENT", "DATA_ISSUE": "DATA_QUALITY_IMPROVEMENT", "MODEL_ERROR": "MODEL_IMPROVEMENT",
}

_MECHANISM_BY_FACTOR = {
    "SIGNAL_MISFIRE": "the entry signal's confidence calibration may not hold in the conditions this pattern captures, producing confident-looking entries that are not",
    "REGIME_MISMATCH": "the strategy's regime-conditional assumption may be violated specifically when the regime changes mid-hold, in the way this pattern captures",
    "TIMING_ERROR": "entry or exit timing relative to the signal may be systematically suboptimal in the conditions this pattern captures",
    "SIZING_ERROR": "the sizing rule may not be well matched to the risk actually realized in the conditions this pattern captures",
    "RISK_BLOCK_SIDE_EFFECT": "a risk or position limit may bind unusually often in the conditions this pattern captures, reducing size well below the strategy's typical amount",
    "EXECUTION_COST": "realized costs (fees plus slippage) may be structurally larger than assumed in the conditions this pattern captures",
    "LIQUIDITY_ISSUE": "liquidity conditions may be systematically different in the conditions this pattern captures, affecting achievable execution",
    "DATA_ISSUE": "an input data quality problem may be systematically present in the conditions this pattern captures",
    "MODEL_ERROR": "the model's own assumptions may not hold in the conditions this pattern captures",
}

OUTCOMES = ("GENERATED", "NOT_ACTIONABLE", "NO_MAPPED_FACTOR", "COOLING_DOWN", "SUPPRESSED_DUPLICATE", "FAMILY_THROTTLED", "HALTED")

DEFAULT_MIN_NEW_OBSERVATIONS = 10


class AdaptiveHypothesisError(ValueError):
    pass


@dataclass(frozen=True)
class HypothesisResult:
    pattern_id: str
    hypothesis: StructuredHypothesis | None
    outcome: str
    classification: str | None = None  # NEW | RELATED | DUPLICATE -- set only when a hypothesis was actually drafted and classified

    def __post_init__(self) -> None:
        if self.outcome not in OUTCOMES:
            raise AdaptiveHypothesisError(f"outcome must be one of {OUTCOMES}, got {self.outcome!r}")
        if self.outcome == "GENERATED" and self.hypothesis is None:
            raise AdaptiveHypothesisError("a GENERATED result must carry the hypothesis it generated")


class HypothesisCooldownLedger:
    """Append-only record of which pattern last produced a hypothesis, and how much evidence it had at the time --
    the per-pattern cooldown compares against this, never against wall-clock time."""

    def __init__(self, path: Path, clock: Clock = utc_now) -> None:
        self._store = JsonlStore(Path(path))
        self._clock = clock

    def record_generation(self, pattern_id: str, n_observations: int, hypothesis_id: str) -> None:
        self._store.append({"pattern_id": pattern_id, "n_observations": n_observations, "hypothesis_id": hypothesis_id, "at": self._clock().isoformat()})

    def last_generation(self, pattern_id: str) -> dict | None:
        rows = [r for r in self._store.read_all() if r["pattern_id"] == pattern_id]
        return rows[-1] if rows else None


def rank_patterns_for_research(patterns: Sequence[TradePattern]) -> list[TradePattern]:
    """Deterministic priority order for research attention. Sort key never touches `avg_net_pnl` or `win_rate` --
    evidence BREADTH (distinct sessions, distinct assets, then raw observation count) is what makes a pattern worth
    researching, not the size of the P&L it produced. Ties broken by `pattern_id` for reproducibility."""
    return sorted(patterns, key=lambda p: (not p.actionable, -p.n_unique_sessions, -p.n_unique_assets, -p.n_observations, p.pattern_id))


class AdaptiveHypothesisGenerator:
    def __init__(self, memory: ResearchMemory, cooldown: HypothesisCooldownLedger, idea_generator: ResearchIdeaGenerator | None = None,
                min_new_observations: int = DEFAULT_MIN_NEW_OBSERVATIONS, halt: Any = None) -> None:
        self.memory = memory
        self.cooldown = cooldown
        self.idea_generator = idea_generator or ResearchIdeaGenerator()
        self.min_new_observations = min_new_observations
        # duck-typed on purpose (only `.is_halted()` is used) so this module never has to import
        # apex.quant.learning_safety -- avoiding a cycle, since that module imports HypothesisResult from here
        self.halt = halt

    def generate(self, pattern: TradePattern, existing_experiments: Sequence[Any] = ()) -> HypothesisResult:
        if self.halt is not None and self.halt.is_halted():
            return HypothesisResult(pattern.pattern_id, None, "HALTED")
        if not pattern.actionable:
            return HypothesisResult(pattern.pattern_id, None, "NOT_ACTIONABLE")
        factor = pattern.condition[0][1]
        category = _CATEGORY_BY_FACTOR.get(factor)
        if category is None:
            return HypothesisResult(pattern.pattern_id, None, "NO_MAPPED_FACTOR")
        last = self.cooldown.last_generation(pattern.pattern_id)
        if last is not None and (pattern.n_observations - last["n_observations"]) < self.min_new_observations:
            return HypothesisResult(pattern.pattern_id, None, "COOLING_DOWN")

        h = self.idea_generator.from_finding(
            statement=f"In {pattern.dimension}, a {category.replace('_', ' ').lower()} may address the {factor} pattern observed in {pattern.n_observations} "
                     f"completed trades across {pattern.n_unique_sessions} sessions and {pattern.n_unique_assets} assets.",
            motivation=f"Pattern {pattern.pattern_id} ({pattern.dimension}) cleared this system's configured minimum-evidence thresholds: "
                      f"{pattern.n_observations} matching trades, {pattern.n_unique_sessions} distinct sessions, {pattern.n_unique_assets} distinct assets, "
                      f"win rate {pattern.win_rate:.0%}, avg net P&L {pattern.avg_net_pnl:+.2f}. This is evidence to INVESTIGATE, not proof of a strategy defect.",
            expected_mechanism=_MECHANISM_BY_FACTOR[factor],
            what_data=f"trade-level records matching {pattern.condition} (apex.quant.trade_learning.TradeLearningRecord / apex.quant.trade_diagnosis.TradeDiagnosis), "
                     f"never the raw prospective P&L series directly",
            what_population=f"trades matching {pattern.dimension} over a walk-forward research/validation split and an untouched OOS period -- never the same "
                            f"locked prospective window the observed trades in this pattern came from (apex.research_lab.datasets.OOSLockRegistry enforces this "
                            f"at evaluation time)",
            what_outcome="pre-registered acceptance criteria (net Sharpe, trade count, drawdown) decided before any result is seen, per the existing experiment "
                        "governance chain",
            how_measured="the existing walk-forward + untouched-OOS + bootstrap/permutation methodology (apex.research_lab.runner / apex.research.backtest), "
                         "exactly as every other APEX experiment")

        classification = self.memory.find_similar(h, existing_experiments)
        if classification == "DUPLICATE":
            return HypothesisResult(pattern.pattern_id, h, "SUPPRESSED_DUPLICATE", classification)
        self.memory.record_hypothesis(h)
        self.cooldown.record_generation(pattern.pattern_id, pattern.n_observations, h.hypothesis_id)
        return HypothesisResult(pattern.pattern_id, h, "GENERATED", classification)

    def generate_batch(self, patterns: Sequence[TradePattern], existing_experiments: Sequence[Any] = ()) -> list[HypothesisResult]:
        """Ranks by evidence breadth, then drafts at most ONE hypothesis per explanatory-category family per call --
        every other pattern in an already-served family is reported `FAMILY_THROTTLED`, never silently skipped."""
        seen_families: set[str] = set()
        results: list[HypothesisResult] = []
        for p in rank_patterns_for_research(patterns):
            family = p.condition[0][1]
            if family in seen_families:
                results.append(HypothesisResult(p.pattern_id, None, "FAMILY_THROTTLED"))
                continue
            r = self.generate(p, existing_experiments)
            if r.outcome == "GENERATED":
                seen_families.add(family)
            results.append(r)
        return results
