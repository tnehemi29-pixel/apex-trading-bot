"""Phase 18 -- the trade-learning record (sections 3-7): built ENTIRELY from the two EXISTING, already-audited stores
that record a trade's own history -- `trade_ledger.csv` (the entry decision, written when the trade was opened) and
`closed_trades.csv` (the exit outcome, written when it closed). Nothing here re-tracks a trade a second time.

Sections 3-4's separation is enforced by construction, not just by naming convention: `EntryState` is built ONLY from
`trade_ledger.csv`'s own row (fields the system actually had at the moment it decided to trade); `OutcomeState` is
built ONLY from `closed_trades.csv`'s own row (what actually happened); `PostTradeAnalysis` is computed separately,
afterward, and is the ONLY place a benchmark comparison or a derived statistic may appear. A field that belongs in
one section physically cannot appear in another -- they are different dataclasses with disjoint field sets.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from apex.research_lab.common import JsonlStore, hash_of, to_plain

TRADE_OUTCOMES = ("WIN", "LOSS", "BREAKEVEN")
EXPLANATORY_CATEGORIES = ("SIGNAL_MISFIRE", "REGIME_MISMATCH", "TIMING_ERROR", "SIZING_ERROR", "EXECUTION_COST", "LIQUIDITY_ISSUE", "DATA_ISSUE", "MODEL_ERROR",
                         "RISK_BLOCK_SIDE_EFFECT", "UNEXPLAINED")
BREAKEVEN_TOL = 1e-6  # fraction of position notional within which a trade counts as BREAKEVEN, not WIN/LOSS


class TradeLearningError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------------------- ENTRY_STATE
@dataclass(frozen=True)
class EntryState:
    """Only what `trade_ledger.csv` itself recorded at entry -- nothing computed with hindsight belongs here."""
    entry_timestamp: str
    entry_price: float
    entry_signal: float
    signal_strength: float  # |signal|, the same value the frozen strategy itself acted on
    confidence: float
    forecast_vol: float
    entry_regime: str | None
    requested_size: float
    approved_size: float  # trade_ledger's own "position_size" -- what the risk engine actually approved
    risk_state_at_entry: str | None
    direction: str
    strategy_version: str
    model_version: str


# ---------------------------------------------------------------------------------------------------------- OUTCOME_STATE
@dataclass(frozen=True)
class OutcomeState:
    """Only what `closed_trades.csv` itself recorded at exit -- what actually happened, nothing more."""
    exit_timestamp: str
    exit_price: float
    exit_regime: str | None
    exit_reason: str | None
    quantity_exited: float
    gross_pnl: float
    net_pnl: float  # closed_trades' own "realized_pnl": net of fees/slippage
    return_pct: float
    holding_period_seconds: float
    fees: float
    slippage: float


# ---------------------------------------------------------------------------------------------------------- POST_TRADE_ANALYSIS
@dataclass(frozen=True)
class PostTradeAnalysis:
    """Computed AFTER the trade closed -- benchmark comparison (section 7), portfolio context (section 10), derived
    classification. Never merged into ENTRY_STATE or OUTCOME_STATE; this is the one place look-ahead is allowed."""
    trade_outcome: str
    asset_return_over_hold: float | None
    benchmark_return_over_hold: float | None
    excess_vs_benchmark: float | None
    gross_exposure_at_entry: float | None
    net_exposure_at_entry: float | None
    open_position_count_at_entry: int | None
    portfolio_drawdown_at_entry: float | None

    def __post_init__(self) -> None:
        if self.trade_outcome not in TRADE_OUTCOMES:
            raise TradeLearningError(f"trade_outcome must be one of {TRADE_OUTCOMES}, got {self.trade_outcome!r}")


@dataclass(frozen=True)
class TradeLearningRecord:
    learning_id: str
    trade_id: str  # closed_trades' own (position_id, candidate_id) key, joined
    session_id: str
    asset: str
    asset_class: str
    config_version: str | None
    entry: EntryState
    outcome: OutcomeState
    analysis: PostTradeAnalysis

    def as_dict(self) -> dict:
        return to_plain(self)


def classify_outcome(net_pnl: float, position_notional: float) -> str:
    if position_notional <= 0:
        return "BREAKEVEN" if abs(net_pnl) < BREAKEVEN_TOL else ("WIN" if net_pnl > 0 else "LOSS")
    frac = net_pnl / position_notional
    if abs(frac) < BREAKEVEN_TOL:
        return "BREAKEVEN"
    return "WIN" if frac > 0 else "LOSS"


def _row(stores: Path, name: str, **filt: Any) -> pd.Series | None:
    p = stores / name
    if not p.exists():
        return None
    df = pd.read_csv(p)
    for k, v in filt.items():
        df = df[df[k] == v] if k in df.columns else df.iloc[0:0]
    return df.iloc[-1] if len(df) else None


def build_trade_learning_record(ops: Any, session_id: str, position_id: str, benchmark_ticker: str = "SPY") -> TradeLearningRecord:
    """Reads exactly the two rows this trade already produced -- no re-derivation of what happened, no invention of
    what wasn't recorded. `closed_trades.csv` is looked up first, by `position_id` alone (its own `candidate_id` is
    the EXIT side's id, not the entry's); its own `entry_candidate_id` column is then used to find the matching
    `trade_ledger.csv` row -- the two stores are joined exactly the way they already link themselves, never by
    guessing at a shared id. Raises if either row is missing (a trade with no closed_trades row has not actually
    completed, and building a learning record for it would be exactly the look-ahead section 4 forbids)."""
    stores = ops.paper_dir / "stores"
    exit_row = _row(stores, "closed_trades.csv", prov_session_id=session_id, position_id=position_id)
    if exit_row is None:
        raise TradeLearningError(f"no closed_trades row for position {position_id!r} in session {session_id!r} -- the trade has not completed")
    entry_candidate_id = exit_row["entry_candidate_id"]
    # NOT scoped to `session_id`: a position can be entered in an EARLIER session and exited in a later one (held
    # overnight/multi-day), so the entry row may live under a different session's own provenance stamp entirely.
    # `candidate_id` is already a unique key across the whole ledger -- that alone is the correct, sufficient join.
    entry_row = _row(stores, "trade_ledger.csv", candidate_id=entry_candidate_id)
    if entry_row is None:
        raise TradeLearningError(f"no trade_ledger entry for candidate {entry_candidate_id!r} (position {position_id!r}, closed in session {session_id!r})")

    entry = EntryState(entry_timestamp=str(entry_row["market_timestamp"]), entry_price=float(entry_row["fill_price"]), entry_signal=float(entry_row["signal"]),
                       signal_strength=abs(float(entry_row["signal"])), confidence=float(entry_row["confidence"]), forecast_vol=float(entry_row["forecast_vol"]),
                       entry_regime=entry_row.get("regime"), requested_size=float(entry_row.get("requested_size", entry_row["position_size"])),
                       approved_size=float(entry_row["position_size"]), risk_state_at_entry=entry_row.get("risk_state"), direction=str(entry_row["direction"]),
                       strategy_version=str(entry_row["strategy_version"]), model_version=str(entry_row["model_version"]))
    outcome = OutcomeState(exit_timestamp=str(exit_row["market_timestamp"]), exit_price=float(exit_row["exit_price"]), exit_regime=exit_row.get("exit_regime"),
                           exit_reason=exit_row.get("exit_reason"), quantity_exited=float(exit_row["quantity_exited"]), gross_pnl=float(exit_row["gross_pnl"]),
                           net_pnl=float(exit_row["realized_pnl"]), return_pct=float(exit_row["return_pct"]), holding_period_seconds=float(exit_row["holding_period_seconds"]),
                           fees=float(exit_row["fees"]), slippage=float(exit_row["slippage"]))

    notional = entry.entry_price * outcome.quantity_exited
    trade_outcome = classify_outcome(outcome.net_pnl, notional)

    port = _row(stores, "portfolio_states.csv", prov_session_id=session_id)
    bench_return = _benchmark_return(ops, session_id, benchmark_ticker)
    asset_return = outcome.return_pct
    analysis = PostTradeAnalysis(trade_outcome=trade_outcome, asset_return_over_hold=asset_return, benchmark_return_over_hold=bench_return,
                                 excess_vs_benchmark=(asset_return - bench_return) if (asset_return is not None and bench_return is not None) else None,
                                 gross_exposure_at_entry=float(port["gross_exposure"]) if port is not None and "gross_exposure" in port else None,
                                 net_exposure_at_entry=float(port["net_exposure"]) if port is not None and "net_exposure" in port else None,
                                 open_position_count_at_entry=int(port["open_position_count"]) if port is not None and "open_position_count" in port else None,
                                 portfolio_drawdown_at_entry=float(port["drawdown"]) if port is not None and "drawdown" in port else None)
    trade_id = f"{position_id}:{entry_candidate_id}"
    learning_id = "LEARN-" + hash_of({"trade_id": trade_id, "session_id": session_id})[:20]
    return TradeLearningRecord(learning_id=learning_id, trade_id=trade_id, session_id=session_id, asset=str(entry_row["ticker"]), asset_class=str(entry_row["asset_class"]),
                               config_version=entry_row.get("prov_config_version"), entry=entry, outcome=outcome, analysis=analysis)


def _benchmark_return(ops: Any, session_id: str, ticker: str) -> float | None:
    ymd = session_id.replace("SES-", "")  # session ids are SES-YYYYMMDD
    if len(ymd) != 8 or not ymd.isdigit():
        return None
    iso = f"{ymd[0:4]}-{ymd[4:6]}-{ymd[6:8]}"
    row = next((r for r in JsonlStore(ops.root / "prospective" / "benchmarks.jsonl").read_all() if r["date"] == iso), None)
    if row is None:
        return None
    b = next((x for x in row.get("benchmarks", []) if x["ticker"] == ticker), None)
    return b.get("return") if b else None


class TradeLearningStore:
    def __init__(self, path: Path) -> None:
        self._store = JsonlStore(Path(path))

    def record(self, r: TradeLearningRecord) -> bool:
        if any(row.get("learning_id") == r.learning_id for row in self._store.read_all()):
            return False
        self._store.append(r.as_dict())
        return True

    def all(self) -> list[dict]:
        return self._store.read_all()

    def for_asset(self, asset: str) -> list[dict]:
        return [r for r in self.all() if r["asset"] == asset]
