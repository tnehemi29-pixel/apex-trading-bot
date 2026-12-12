"""OPTIONS_RESEARCH boundary (Phase 10, section 10).

Options research needs HISTORICAL option chains (as-of-dated quotes with bid/ask, open interest, volume, IV, Greeks, and expirations that existed then).
APEX has no such source: `apex.intraday.providers.yfinance_options` returns only the CURRENT chain (no as-of parameter), and the repository holds no
historical chain dataset. Manufacturing chains and calling them historical would be fabrication, so:

    OPTIONS_RESEARCH = UNAVAILABLE

`options_research_availability` says so, with reasons, and re-checks the repository / configuration every time; `UnavailableOptionsHandler` is the
registered handler, so an OPTIONS_RESEARCH experiment fails with the explicit code `UNAVAILABLE` instead of running the ETF walk-forward pipeline or
failing as a generic 'no handler'. The interface a real source would have to satisfy is `HistoricalOptionChainSource`; NO implementation of it exists.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Protocol

import pandas as pd

from apex.research_lab.common import ExperimentType
from apex.research_lab.runner import UnsupportedExperimentType

ROOT = Path(__file__).resolve().parents[2]
UNAVAILABLE = "UNAVAILABLE"
SOURCE_ENV = "APEX_HISTORICAL_OPTIONS_DIR"
CANDIDATE_DIRS = ("data/options_history", "data/option_chains", "data/historical_options")
REQUIRED_FIELDS = ("as_of", "underlying", "expiration", "strike", "option_type", "bid", "ask", "volume", "open_interest", "implied_volatility")


class HistoricalOptionChainSource(Protocol):
    """What a historical chain source must provide. (Documentation of the boundary; nothing in the repository implements it.)"""

    def chain_as_of(self, underlying: str, as_of: pd.Timestamp) -> pd.DataFrame:
        """Columns REQUIRED_FIELDS (+ greeks where available) for every contract listed at `as_of`, with no information from after `as_of`."""


@dataclass(frozen=True)
class OptionsResearchAvailability:
    status: str
    reasons: tuple[str, ...] = field(default_factory=tuple)
    capabilities_required: tuple[str, ...] = ("historical option chain ingestion", "liquidity filtering", "contract selection", "cost modeling", "expiration handling",
                                             "Greeks", "implied volatility", "bid/ask spread", "open interest", "volume")


def options_research_availability(root: Path = ROOT, env: Mapping[str, str] | None = None) -> OptionsResearchAvailability:
    env = os.environ if env is None else env
    reasons = ["the only options data provider (apex.intraday.providers.yfinance_options) returns the CURRENT chain and has no as-of / historical parameter"]
    found: list[str] = []
    configured = env.get(SOURCE_ENV)
    for d in ([Path(configured)] if configured else []) + [root / c for c in CANDIDATE_DIRS]:
        if d.exists() and any(d.iterdir()):
            found.append(str(d))
    if not found:
        reasons.append("no historical option-chain dataset exists in the repository or in configuration " f"({SOURCE_ENV} unset; {', '.join(CANDIDATE_DIRS)} absent or empty)")
        return OptionsResearchAvailability(UNAVAILABLE, tuple(reasons))
    # Data is present, but nothing verifies it as a point-in-time historical chain source and no ingestion code exists: still refuse.
    reasons.append(f"a directory was found ({', '.join(found)}) but no ingestion / point-in-time verification code exists for it; it is not used")
    return OptionsResearchAvailability(UNAVAILABLE, tuple(reasons))


class ResearchUnavailable(UnsupportedExperimentType):
    failure_code = "UNAVAILABLE"


class UnavailableOptionsHandler:
    """Registered for OPTIONS_RESEARCH. Always refuses, with the reasons."""

    def __call__(self, exp, store, budget, mutate=True):
        a = options_research_availability()
        raise ResearchUnavailable("OPTIONS_RESEARCH is UNAVAILABLE: " + "; ".join(a.reasons))


def install(runner) -> None:
    """Register the explicit-unavailable handler on a ResearchRunner (idempotent)."""
    runner.handlers[ExperimentType.OPTIONS_RESEARCH] = UnavailableOptionsHandler()
