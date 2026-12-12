"""Phase 6: formal portfolio-level risk engine (spec sections 4-6, 11).

A dedicated, configuration-driven engine rather than the scattered
infra-only safety caps `apex.intraday.entry_engine`/`exit_engine` already
apply per-ticker (those remain -- this engine adds the PORTFOLIO-wide
view neither of them has: total exposure, position count, concentration,
drawdown, daily loss, and a real halt/circuit-breaker). As with every
other `*Config` class in this package, `RiskLimits` bounds HOW MUCH of an
already-eligible trade the portfolio is willing to hold, never WHETHER the
underlying strategy considers it eligible (`apex.intraday.strategy_gate`,
untouched, unconsulted here).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import pandas as pd

from apex.intraday.portfolio_state import PortfolioState
from apex.intraday.position_risk import PositionRisk


class ReasonCode(str, Enum):
    # Hard blocks (spec section 5)
    INSUFFICIENT_CASH = "INSUFFICIENT_CASH"
    POSITION_LIMIT_REACHED = "POSITION_LIMIT_REACHED"
    EXPOSURE_LIMIT_REACHED = "EXPOSURE_LIMIT_REACHED"
    POSITION_SIZE_LIMIT = "POSITION_SIZE_LIMIT"
    OPTIONS_EXPOSURE_LIMIT = "OPTIONS_EXPOSURE_LIMIT"
    DATA_STALE = "DATA_STALE"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    RISK_HALT_ACTIVE = "RISK_HALT_ACTIVE"
    INVALID_PRICING = "INVALID_PRICING"
    INVALID_CONTRACT = "INVALID_CONTRACT"
    LIQUIDITY_FAILURE = "LIQUIDITY_FAILURE"
    DUPLICATE_ORDER = "DUPLICATE_ORDER"
    PORTFOLIO_STATE_INVALID = "PORTFOLIO_STATE_INVALID"
    SECTOR_EXPOSURE_LIMIT = "SECTOR_EXPOSURE_LIMIT"

    # Warnings (spec section 5)
    HIGH_CONCENTRATION = "HIGH_CONCENTRATION"
    ELEVATED_VOLATILITY = "ELEVATED_VOLATILITY"
    LARGE_SPREAD = "LARGE_SPREAD"
    LOW_OPTION_OI = "LOW_OPTION_OI"
    RECENT_SIGNAL_CHANGE = "RECENT_SIGNAL_CHANGE"
    PARTIAL_FILL_RISK = "PARTIAL_FILL_RISK"


_HARD_BLOCK_CODES = {
    ReasonCode.INSUFFICIENT_CASH, ReasonCode.POSITION_LIMIT_REACHED, ReasonCode.EXPOSURE_LIMIT_REACHED,
    ReasonCode.POSITION_SIZE_LIMIT, ReasonCode.OPTIONS_EXPOSURE_LIMIT, ReasonCode.DATA_STALE,
    ReasonCode.MODEL_UNAVAILABLE, ReasonCode.RISK_HALT_ACTIVE, ReasonCode.INVALID_PRICING,
    ReasonCode.INVALID_CONTRACT, ReasonCode.LIQUIDITY_FAILURE, ReasonCode.DUPLICATE_ORDER,
    ReasonCode.PORTFOLIO_STATE_INVALID, ReasonCode.SECTOR_EXPOSURE_LIMIT,
}


def is_hard_block(code: ReasonCode) -> bool:
    return code in _HARD_BLOCK_CODES


@dataclass(frozen=True)
class RiskLimits:
    """Portfolio RISK parameters (spec section 20/26) -- explicitly
    distinct from STRATEGY parameters. Deliberately conservative, un-tuned
    defaults; not validated against historical performance. Changing
    these never changes what apex.intraday.strategy_gate considers
    eligible.
    """
    max_positions: int = 8  # matches the frozen APEX-V1 8-ticker universe
    max_gross_exposure_pct: float = 1.0  # fraction of equity
    max_net_exposure_pct: float = 1.0
    max_position_weight_pct: float = 0.25
    max_single_position_value: float = 25_000.0
    max_options_exposure_pct: float = 0.25
    max_sector_exposure_pct: float | None = None  # unenforced unless a sector_map is supplied to RiskEngine -- never estimated (spec section 12)
    max_daily_loss_pct: float = 0.05
    max_portfolio_drawdown_pct: float = 0.15
    min_available_cash: float = 0.0
    max_concurrent_entries: int = 8
    max_concurrent_options: int = 8
    max_data_age_seconds: int = 900  # mirrors signal_state/entry_engine/exit_engine's own default
    max_spread_fraction: float = 0.02  # mirrors entry_engine/exit_engine's own default
    min_option_open_interest: int = 10
    risk_halt_enabled: bool = True


@dataclass(frozen=True)
class RiskDecision:
    approved: bool
    reason_codes: list[ReasonCode] = field(default_factory=list)
    warnings: list[ReasonCode] = field(default_factory=list)
    current_exposure: float = 0.0
    projected_exposure: float = 0.0
    requested_exposure: float = 0.0
    limits_triggered: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class HaltRecord:
    """Spec section 11: every halt must record its own audit trail."""
    halt_timestamp: pd.Timestamp
    halt_reason: str
    trigger_value: float | None
    threshold: float | None
    affected_positions: list[str]


class RiskEngine:
    def __init__(self, limits: RiskLimits | None = None, sector_map: dict[str, str] | None = None) -> None:
        self.limits = limits or RiskLimits()
        self.sector_map = sector_map  # ticker -> sector; None means sector exposure is never checked (not estimated)
        self._active_halt: HaltRecord | None = None
        self._halt_history: list[HaltRecord] = []

    @property
    def is_halted(self) -> bool:
        return self._active_halt is not None

    @property
    def active_halt(self) -> HaltRecord | None:
        return self._active_halt

    def halt(self, timestamp: pd.Timestamp, reason: str, trigger_value: float | None = None,
             threshold: float | None = None, affected_positions: list[str] | None = None) -> HaltRecord:
        record = HaltRecord(timestamp, reason, trigger_value, threshold, affected_positions or [])
        self._active_halt = record
        self._halt_history.append(record)
        return record

    def resume(self) -> None:
        """Explicit, auditable recovery (spec section 11) -- never
        automatic. The caller (apex.intraday.portfolio_engine, or a human
        reviewing the halt) decides when it is safe to call this; a
        serious accounting/integrity failure should not be resumed from
        without that explicit review.
        """
        self._active_halt = None

    def check_halt_conditions(self, portfolio_state: PortfolioState) -> tuple[str, float, float] | None:
        """Evaluates configured halt triggers against the current
        portfolio state. Returns (reason, trigger_value, threshold) if a
        trigger fired, else None -- this method only DETECTS; the caller
        decides whether/how to call halt() (keeping detection and action
        separate and auditable).
        """
        if not self.limits.risk_halt_enabled or not portfolio_state.equity:
            return None
        if portfolio_state.daily_pnl < 0:
            daily_loss_pct = -portfolio_state.daily_pnl / portfolio_state.equity
            if daily_loss_pct >= self.limits.max_daily_loss_pct:
                return ("MAX_DAILY_LOSS", daily_loss_pct, self.limits.max_daily_loss_pct)
        if portfolio_state.drawdown < 0:
            drawdown_pct = abs(portfolio_state.drawdown)
            if drawdown_pct >= self.limits.max_portfolio_drawdown_pct:
                return ("MAX_PORTFOLIO_DRAWDOWN", drawdown_pct, self.limits.max_portfolio_drawdown_pct)
        return None

    def evaluate_entry(
        self,
        ticker: str,
        asset_class: str,
        direction: str,
        requested_notional: float,
        portfolio_state: PortfolioState,
        open_positions: list[PositionRisk],
        data_age_seconds: float | None,
        bar_valid: bool = True,
        quote_spread_fraction: float | None = None,
        option_open_interest: float | None = None,
        is_duplicate: bool = False,
        portfolio_state_valid: bool = True,
    ) -> RiskDecision:
        reason_codes: list[ReasonCode] = []
        warnings: list[ReasonCode] = []
        limits_triggered: list[str] = []

        current_exposure = portfolio_state.gross_exposure
        projected_exposure = current_exposure + requested_notional

        if not portfolio_state_valid:
            reason_codes.append(ReasonCode.PORTFOLIO_STATE_INVALID)
        if self.is_halted:
            reason_codes.append(ReasonCode.RISK_HALT_ACTIVE)
        if is_duplicate:
            reason_codes.append(ReasonCode.DUPLICATE_ORDER)
        if not bar_valid or requested_notional <= 0:
            reason_codes.append(ReasonCode.INVALID_PRICING)
        if data_age_seconds is not None and data_age_seconds > self.limits.max_data_age_seconds:
            reason_codes.append(ReasonCode.DATA_STALE)

        already_open = any(p.symbol == ticker for p in open_positions)
        if not already_open and len(open_positions) >= self.limits.max_positions:
            reason_codes.append(ReasonCode.POSITION_LIMIT_REACHED)
            limits_triggered.append("MAX_POSITIONS")

        if requested_notional > self.limits.max_single_position_value:
            reason_codes.append(ReasonCode.POSITION_SIZE_LIMIT)
            limits_triggered.append("MAX_SINGLE_POSITION_VALUE")

        if portfolio_state.equity > 0:
            if (requested_notional / portfolio_state.equity) > self.limits.max_position_weight_pct:
                reason_codes.append(ReasonCode.POSITION_SIZE_LIMIT)
                limits_triggered.append("MAX_POSITION_WEIGHT")
            elif (requested_notional / portfolio_state.equity) > self.limits.max_position_weight_pct * 0.8:
                warnings.append(ReasonCode.HIGH_CONCENTRATION)

            if (projected_exposure / portfolio_state.equity) > self.limits.max_gross_exposure_pct:
                reason_codes.append(ReasonCode.EXPOSURE_LIMIT_REACHED)
                limits_triggered.append("MAX_GROSS_EXPOSURE")

            signed_notional = requested_notional if direction == "long" else -requested_notional
            projected_net = portfolio_state.net_exposure + signed_notional
            if (abs(projected_net) / portfolio_state.equity) > self.limits.max_net_exposure_pct:
                reason_codes.append(ReasonCode.EXPOSURE_LIMIT_REACHED)
                limits_triggered.append("MAX_NET_EXPOSURE")

        if asset_class == "OPTION":
            option_count = sum(1 for p in open_positions if p.asset_class == "OPTION")
            if not already_open and option_count >= self.limits.max_concurrent_options:
                reason_codes.append(ReasonCode.OPTIONS_EXPOSURE_LIMIT)
                limits_triggered.append("MAX_CONCURRENT_OPTIONS")
            if portfolio_state.equity > 0:
                projected_options = portfolio_state.options_exposure + requested_notional
                if (projected_options / portfolio_state.equity) > self.limits.max_options_exposure_pct:
                    reason_codes.append(ReasonCode.OPTIONS_EXPOSURE_LIMIT)
                    limits_triggered.append("MAX_OPTIONS_EXPOSURE")
            if option_open_interest is not None and option_open_interest < self.limits.min_option_open_interest:
                warnings.append(ReasonCode.LOW_OPTION_OI)

        if self.sector_map is not None and self.limits.max_sector_exposure_pct is not None and portfolio_state.equity > 0:
            sector = self.sector_map.get(ticker)
            if sector is not None:
                sector_exposure = sum(
                    abs(p.market_value) for p in open_positions if self.sector_map.get(p.symbol) == sector
                ) + requested_notional
                if (sector_exposure / portfolio_state.equity) > self.limits.max_sector_exposure_pct:
                    reason_codes.append(ReasonCode.SECTOR_EXPOSURE_LIMIT)
                    limits_triggered.append("MAX_SECTOR_EXPOSURE")

        if requested_notional > portfolio_state.available_cash:
            reason_codes.append(ReasonCode.INSUFFICIENT_CASH)
            limits_triggered.append("AVAILABLE_CASH")
        elif (portfolio_state.available_cash - requested_notional) < self.limits.min_available_cash:
            reason_codes.append(ReasonCode.INSUFFICIENT_CASH)
            limits_triggered.append("MIN_AVAILABLE_CASH")

        if quote_spread_fraction is not None:
            if quote_spread_fraction > self.limits.max_spread_fraction:
                reason_codes.append(ReasonCode.LIQUIDITY_FAILURE)
                limits_triggered.append("MAX_SPREAD_FRACTION")
            elif quote_spread_fraction > self.limits.max_spread_fraction / 2:
                warnings.append(ReasonCode.LARGE_SPREAD)

        approved = not any(is_hard_block(c) for c in reason_codes)
        return RiskDecision(
            approved=approved, reason_codes=reason_codes, warnings=warnings, current_exposure=current_exposure,
            projected_exposure=projected_exposure, requested_exposure=requested_notional, limits_triggered=limits_triggered,
        )

    def evaluate_exit(
        self, data_age_seconds: float | None, bar_valid: bool = True, is_duplicate: bool = False,
        portfolio_state_valid: bool = True,
    ) -> RiskDecision:
        """Exits are evaluated far more permissively than entries (spec
        section 11: "existing exits must remain available when safe and
        valid" even while entries are halted) -- RISK_HALT_ACTIVE is
        deliberately never a block here. Only genuine safety/integrity
        problems (bad data, an already-duplicate order, corrupt portfolio
        state) block an exit.
        """
        reason_codes: list[ReasonCode] = []
        if not portfolio_state_valid:
            reason_codes.append(ReasonCode.PORTFOLIO_STATE_INVALID)
        if not bar_valid:
            reason_codes.append(ReasonCode.INVALID_PRICING)
        if data_age_seconds is not None and data_age_seconds > self.limits.max_data_age_seconds:
            reason_codes.append(ReasonCode.DATA_STALE)
        if is_duplicate:
            reason_codes.append(ReasonCode.DUPLICATE_ORDER)
        approved = not any(is_hard_block(c) for c in reason_codes)
        return RiskDecision(approved=approved, reason_codes=reason_codes)
