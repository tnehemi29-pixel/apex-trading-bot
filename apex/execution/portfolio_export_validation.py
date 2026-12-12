"""Validates a daily portfolio export payload before it is allowed to be
published to exports/daily_portfolio.json.

Fails closed: any error means the caller (scripts/prospective_daily_job.py)
must NOT write or overwrite the published export file for that day.
"""

from dataclasses import dataclass, field
from datetime import datetime

REQUIRED_TOP_LEVEL = [
    "timestamp", "strategy_version", "portfolio", "benchmark", "positions",
    "trades", "signals", "risk", "options", "research_notes", "system_status",
]

REQUIRED_PORTFOLIO_FIELDS = [
    "total_value", "cash", "invested_value", "daily_pnl", "total_pnl",
    "total_return", "drawdown",
]
NULLABLE_PORTFOLIO_FIELDS = {"total_pnl", "total_return"}  # null only on day 1, before an equity-curve baseline exists

REQUIRED_POSITION_FIELDS = [
    "ticker", "asset_class", "strategy_id", "quantity", "entry_price",
    "current_price", "market_value", "unrealized_pnl", "return_pct",
    "weight", "signal", "regime",
]
NULLABLE_POSITION_FIELDS = {"signal", "regime", "return_pct", "weight"}

REQUIRED_TRADE_FIELDS = [
    "trade_id", "timestamp", "ticker", "asset_class", "strategy_id", "action",
    "quantity", "price", "fees", "slippage", "realized_pnl", "signal", "regime",
]
NULLABLE_TRADE_FIELDS = {"fees", "slippage", "realized_pnl", "signal", "regime", "price"}

REQUIRED_OPTION_FIELDS = [
    "underlying", "option_symbol", "call_put", "strike", "expiration", "dte",
    "contracts", "entry_premium", "current_premium", "market_value",
    "unrealized_pnl", "iv", "delta", "gamma", "theta", "vega", "bid", "ask",
    "strategy_id",
]

SECRET_KEY_MARKERS = ("api_key", "apikey", "secret", "password", "token", "credential")


@dataclass
class ValidationResult:
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.errors


def _is_number(x) -> bool:
    if isinstance(x, bool):
        return False
    if not isinstance(x, (int, float)):
        return False
    return x == x and x not in (float("inf"), float("-inf"))  # excludes NaN and +/-inf


def _parse_timestamp(ts) -> bool:
    if not isinstance(ts, str):
        return False
    try:
        datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def _parse_date_only(s) -> bool:
    if not isinstance(s, str):
        return False
    try:
        datetime.strptime(s, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def validate_export(payload: dict) -> ValidationResult:
    result = ValidationResult()

    if not isinstance(payload, dict):
        result.errors.append("payload is not a JSON object")
        return result

    _check_no_secrets(payload, result)

    for f in REQUIRED_TOP_LEVEL:
        if f not in payload:
            result.errors.append(f"missing required top-level field: {f}")
    if result.errors:
        return result  # structural failure -- no point checking substructures

    if not _parse_timestamp(payload["timestamp"]):
        result.errors.append(f"top-level timestamp is not a valid ISO8601 timestamp: {payload['timestamp']!r}")

    if not isinstance(payload["strategy_version"], str) or not payload["strategy_version"]:
        result.errors.append("strategy_version must be a non-empty string")

    _validate_portfolio(payload["portfolio"], result)
    _validate_positions(payload["positions"], result)
    _validate_trades(payload["trades"], result)
    _validate_options(payload["options"], result)

    if not isinstance(payload["signals"], list):
        result.errors.append("signals must be a list")
    if not isinstance(payload["risk"], dict):
        result.errors.append("risk must be an object")
    if not isinstance(payload["system_status"], dict):
        result.errors.append("system_status must be an object")

    if isinstance(payload["positions"], list) and isinstance(payload["trades"], list):
        _check_missing_positions(payload["positions"], payload["trades"], result)

    return result


def _check_no_secrets(payload, result: ValidationResult, path: str = "") -> None:
    if isinstance(payload, dict):
        for k, v in payload.items():
            lower_k = str(k).lower()
            if any(marker in lower_k for marker in SECRET_KEY_MARKERS):
                result.errors.append(f"payload contains a field that looks like a secret: {path}{k}")
            _check_no_secrets(v, result, path=f"{path}{k}.")
    elif isinstance(payload, list):
        for i, v in enumerate(payload):
            _check_no_secrets(v, result, path=f"{path}[{i}].")


def _validate_portfolio(portfolio, result: ValidationResult) -> None:
    if not isinstance(portfolio, dict):
        result.errors.append("portfolio must be an object")
        return
    for f in REQUIRED_PORTFOLIO_FIELDS:
        if f not in portfolio:
            result.errors.append(f"portfolio missing required field: {f}")
    if any(f not in portfolio for f in REQUIRED_PORTFOLIO_FIELDS):
        return

    for f in REQUIRED_PORTFOLIO_FIELDS:
        val = portfolio[f]
        if val is None:
            if f not in NULLABLE_PORTFOLIO_FIELDS:
                result.errors.append(f"portfolio.{f} is null but not a nullable field")
            continue
        if not _is_number(val):
            result.errors.append(f"portfolio.{f} is not a valid number: {val!r}")

    tv, cash, inv = portfolio["total_value"], portfolio["cash"], portfolio["invested_value"]
    if _is_number(tv) and tv < 0:
        result.errors.append("impossible value: portfolio.total_value is negative")
    if _is_number(cash) and cash < 0:
        # Not an error: this is a Reg-T margin account (Alpaca paper default,
        # buying_power = 4x equity), so financing part of the book on margin
        # legitimately drives cash negative. Flagged for visibility only.
        result.warnings.append(f"portfolio.cash is negative (${cash:,.2f}) -- positions are financed on margin")
    if _is_number(inv) and inv < 0:
        result.errors.append("impossible value: portfolio.invested_value is negative (APEX is long-only, never shorts)")
    if _is_number(tv) and _is_number(cash) and _is_number(inv) and abs((cash + inv) - tv) > max(1.0, abs(tv) * 0.001):
        result.errors.append("impossible value: cash + invested_value does not reconcile with total_value")

    dd = portfolio["drawdown"]
    if _is_number(dd) and not (-1.0 <= dd <= 1e-6):
        result.errors.append(f"impossible value: portfolio.drawdown out of expected [-1, 0] range: {dd}")


def _validate_positions(positions, result: ValidationResult) -> None:
    if not isinstance(positions, list):
        result.errors.append("positions must be a list")
        return
    seen_tickers = set()
    for i, pos in enumerate(positions):
        if not isinstance(pos, dict):
            result.errors.append(f"positions[{i}] is not an object")
            continue
        for f in REQUIRED_POSITION_FIELDS:
            if f not in pos:
                result.errors.append(f"positions[{i}] missing required field: {f}")

        ticker = pos.get("ticker")
        if not ticker or not isinstance(ticker, str):
            result.errors.append(f"positions[{i}].ticker is missing or invalid")
        elif ticker in seen_tickers:
            result.errors.append(f"duplicate position for ticker: {ticker}")
        else:
            seen_tickers.add(ticker)

        for f in REQUIRED_POSITION_FIELDS:
            if f in ("ticker", "asset_class", "strategy_id", "regime"):
                continue
            val = pos.get(f)
            if val is None:
                if f not in NULLABLE_POSITION_FIELDS:
                    result.errors.append(f"positions[{i}].{f} is null but not a nullable field")
                continue
            if not _is_number(val):
                result.errors.append(f"positions[{i}].{f} is not a valid number: {val!r}")

        regime = pos.get("regime")
        if regime is not None and not isinstance(regime, str):
            result.errors.append(f"positions[{i}].regime must be a string or null, got {regime!r}")

        qty = pos.get("quantity")
        if _is_number(qty) and qty == 0:
            result.errors.append(f"positions[{i}] ({ticker}) has zero quantity -- should not be listed as an open position")


def _validate_trades(trades, result: ValidationResult) -> None:
    if not isinstance(trades, list):
        result.errors.append("trades must be a list")
        return
    seen_ids = set()
    for i, trade in enumerate(trades):
        if not isinstance(trade, dict):
            result.errors.append(f"trades[{i}] is not an object")
            continue
        for f in REQUIRED_TRADE_FIELDS:
            if f not in trade:
                result.errors.append(f"trades[{i}] missing required field: {f}")

        trade_id = trade.get("trade_id")
        if not trade_id:
            result.errors.append(f"trades[{i}] missing trade_id")
        elif trade_id in seen_ids:
            result.errors.append(f"duplicate trade_id: {trade_id}")
        else:
            seen_ids.add(trade_id)

        if "timestamp" in trade and not _parse_timestamp(trade["timestamp"]):
            result.errors.append(f"trades[{i}].timestamp is not a valid ISO8601 timestamp: {trade.get('timestamp')!r}")

        if trade.get("action") not in ("buy", "sell"):
            result.errors.append(f"trades[{i}].action must be 'buy' or 'sell', got {trade.get('action')!r}")

        qty = trade.get("quantity")
        if not _is_number(qty):
            result.errors.append(f"trades[{i}].quantity is not a valid number: {qty!r}")
        elif qty <= 0:
            result.errors.append(f"impossible value: trades[{i}].quantity must be positive, got {qty}")

        for f in REQUIRED_TRADE_FIELDS:
            if f in ("trade_id", "timestamp", "ticker", "asset_class", "strategy_id", "action", "quantity", "regime"):
                continue
            val = trade.get(f)
            if val is None:
                if f not in NULLABLE_TRADE_FIELDS:
                    result.errors.append(f"trades[{i}].{f} is null but not a nullable field")
                continue
            if not _is_number(val):
                result.errors.append(f"trades[{i}].{f} is not a valid number: {val!r}")

        regime = trade.get("regime")
        if regime is not None and not isinstance(regime, str):
            result.errors.append(f"trades[{i}].regime must be a string or null, got {regime!r}")

        price = trade.get("price")
        if _is_number(price) and price <= 0:
            result.errors.append(f"impossible value: trades[{i}].price must be positive, got {price}")


def _validate_options(options, result: ValidationResult) -> None:
    if not isinstance(options, list):
        result.errors.append("options must be a list")
        return
    for i, opt in enumerate(options):
        if not isinstance(opt, dict):
            result.errors.append(f"options[{i}] is not an object")
            continue
        for f in REQUIRED_OPTION_FIELDS:
            if f not in opt:
                result.errors.append(f"options[{i}] missing required field: {f}")

        if opt.get("call_put") not in ("call", "put"):
            result.errors.append(f"options[{i}].call_put must be 'call' or 'put', got {opt.get('call_put')!r}")

        expiration = opt.get("expiration")
        if not _parse_timestamp(expiration) and not _parse_date_only(expiration):
            result.errors.append(f"options[{i}].expiration is not a valid date/timestamp: {expiration!r}")

        dte = opt.get("dte")
        if _is_number(dte) and dte < 0:
            result.errors.append(f"impossible value: options[{i}].dte is negative: {dte}")

        strike = opt.get("strike")
        if _is_number(strike) and strike <= 0:
            result.errors.append(f"impossible value: options[{i}].strike must be positive: {strike}")

        contracts = opt.get("contracts")
        if _is_number(contracts) and contracts == 0:
            result.errors.append(f"options[{i}] has zero contracts -- should not be listed")


def _check_missing_positions(positions: list, trades: list, result: ValidationResult) -> None:
    position_tickers = {p.get("ticker") for p in positions if isinstance(p, dict)}
    for i, trade in enumerate(trades):
        if not isinstance(trade, dict):
            continue
        if trade.get("action") == "buy" and trade.get("ticker") not in position_tickers:
            result.errors.append(
                f"trades[{i}] is a BUY for {trade.get('ticker')!r} but no matching entry exists in positions"
            )
