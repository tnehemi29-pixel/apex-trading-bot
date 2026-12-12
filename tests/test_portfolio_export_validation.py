import copy

from apex.execution.portfolio_export_validation import validate_export

VALID_PAYLOAD = {
    "timestamp": "2026-08-10T14:00:00+00:00",
    "strategy_version": "APEX-V1",
    "portfolio": {
        "total_value": 101_000.0, "cash": 50_000.0, "invested_value": 51_000.0,
        "daily_pnl": 500.0, "total_pnl": 1_000.0, "total_return": 0.01, "drawdown": -0.02,
    },
    "benchmark": {"spy_value": 100_500.0, "spy_return": 0.005},
    "positions": [
        {
            "ticker": "SPY", "asset_class": "us_equity_etf", "strategy_id": "APEX-V1",
            "quantity": 60, "entry_price": 500.0, "current_price": 510.0,
            "market_value": 30_600.0, "unrealized_pnl": 600.0, "return_pct": 0.02,
            "weight": 0.3, "signal": 0.002, "regime": "Bull / Low Vol",
        }
    ],
    "trades": [
        {
            "trade_id": "t1", "timestamp": "2026-08-10T14:00:00+00:00", "ticker": "SPY",
            "asset_class": "us_equity_etf", "strategy_id": "APEX-V1", "action": "buy",
            "quantity": 60, "price": 500.0, "fees": 1.5, "slippage": None,
            "realized_pnl": None, "signal": 0.002, "regime": "Bull / Low Vol",
        }
    ],
    "signals": [
        {"ticker": "SPY", "regime": "Bull / Low Vol", "signal": 0.002, "confidence": 0.1, "action": "buy", "gated_flat": False, "error": None},
    ],
    "risk": {"gross_exposure": 0.3, "num_active_positions": 1, "max_position_weight": 0.3, "cash_pct": 0.495},
    "options": [],
    "research_notes": "APEX-V1 frozen strategy.",
    "system_status": {"run_at": "2026-08-10T14:00:00+00:00", "git_commit": "abc123", "n_errors": 0},
}


def test_valid_payload_passes():
    result = validate_export(copy.deepcopy(VALID_PAYLOAD))
    assert result.valid, result.errors


def test_missing_top_level_field_fails():
    payload = copy.deepcopy(VALID_PAYLOAD)
    del payload["risk"]
    result = validate_export(payload)
    assert not result.valid
    assert any("risk" in e for e in result.errors)


def test_non_numeric_portfolio_value_fails():
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["portfolio"]["total_value"] = "not a number"
    result = validate_export(payload)
    assert not result.valid


def test_bad_timestamp_fails():
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["timestamp"] = "not-a-timestamp"
    result = validate_export(payload)
    assert not result.valid


def test_duplicate_trade_ids_fail():
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["trades"].append(dict(payload["trades"][0]))
    result = validate_export(payload)
    assert not result.valid
    assert any("duplicate trade_id" in e for e in result.errors)


def test_missing_position_for_buy_trade_fails():
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["trades"].append({
        "trade_id": "t2", "timestamp": "2026-08-10T14:00:00+00:00", "ticker": "IWM",
        "asset_class": "us_equity_etf", "strategy_id": "APEX-V1", "action": "buy",
        "quantity": 10, "price": 200.0, "fees": 1.0, "slippage": None,
        "realized_pnl": None, "signal": 0.001, "regime": "Bull / Low Vol",
    })
    result = validate_export(payload)
    assert not result.valid
    assert any("IWM" in e for e in result.errors)


def test_zero_quantity_position_fails():
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["positions"][0]["quantity"] = 0
    result = validate_export(payload)
    assert not result.valid


def test_negative_total_value_fails():
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["portfolio"]["total_value"] = -100.0
    result = validate_export(payload)
    assert not result.valid


def test_cash_exceeding_total_value_fails():
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["portfolio"]["cash"] = 999_999.0
    result = validate_export(payload)
    assert not result.valid


def test_cash_plus_invested_not_reconciling_fails():
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["portfolio"]["invested_value"] = 10_000.0  # no longer matches total_value - cash
    result = validate_export(payload)
    assert not result.valid


def test_drawdown_out_of_range_fails():
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["portfolio"]["drawdown"] = 5.0  # impossible: drawdown must be <= 0
    result = validate_export(payload)
    assert not result.valid


def test_invalid_option_expiration_fails():
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["options"] = [{
        "underlying": "SPY", "option_symbol": "SPY260101C00500000", "call_put": "call",
        "strike": 500.0, "expiration": "not-a-date", "dte": 30, "contracts": 1,
        "entry_premium": 5.0, "current_premium": 6.0, "market_value": 600.0,
        "unrealized_pnl": 100.0, "iv": 0.2, "delta": 0.5, "gamma": 0.01, "theta": -0.05,
        "vega": 0.1, "bid": 5.9, "ask": 6.1, "strategy_id": "APEX-V1",
    }]
    result = validate_export(payload)
    assert not result.valid


def test_valid_option_passes():
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["options"] = [{
        "underlying": "SPY", "option_symbol": "SPY260101C00500000", "call_put": "call",
        "strike": 500.0, "expiration": "2026-09-18", "dte": 30, "contracts": 1,
        "entry_premium": 5.0, "current_premium": 6.0, "market_value": 600.0,
        "unrealized_pnl": 100.0, "iv": 0.2, "delta": 0.5, "gamma": 0.01, "theta": -0.05,
        "vega": 0.1, "bid": 5.9, "ask": 6.1, "strategy_id": "APEX-V1",
    }]
    result = validate_export(payload)
    assert result.valid, result.errors


def test_negative_dte_fails():
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["options"] = [{
        "underlying": "SPY", "option_symbol": "SPY260101C00500000", "call_put": "call",
        "strike": 500.0, "expiration": "2026-09-18", "dte": -5, "contracts": 1,
        "entry_premium": 5.0, "current_premium": 6.0, "market_value": 600.0,
        "unrealized_pnl": 100.0, "iv": 0.2, "delta": 0.5, "gamma": 0.01, "theta": -0.05,
        "vega": 0.1, "bid": 5.9, "ask": 6.1, "strategy_id": "APEX-V1",
    }]
    result = validate_export(payload)
    assert not result.valid


def test_secret_looking_field_fails():
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["system_status"]["alpaca_api_key"] = "AKFAKEVALUE123"
    result = validate_export(payload)
    assert not result.valid
    assert any("secret" in e for e in result.errors)


def test_nan_value_fails():
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["portfolio"]["total_value"] = float("nan")
    result = validate_export(payload)
    assert not result.valid


def test_null_on_nullable_field_is_allowed():
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["portfolio"]["total_pnl"] = None
    payload["portfolio"]["total_return"] = None
    result = validate_export(payload)
    assert result.valid, result.errors


def test_null_on_non_nullable_field_fails():
    payload = copy.deepcopy(VALID_PAYLOAD)
    payload["portfolio"]["total_value"] = None
    result = validate_export(payload)
    assert not result.valid
