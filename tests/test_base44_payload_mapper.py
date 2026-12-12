from apex.execution.base44_payload_mapper import map_export_to_base44


def _export_payload(**overrides):
    payload = {
        "timestamp": "2026-08-14T21:00:00+00:00",
        "strategy_version": "APEX-V1",
        "portfolio": {
            "total_value": 101_000.0, "cash": 50_000.0, "invested_value": 51_000.0,
            "daily_pnl": 500.0, "total_pnl": 1_000.0, "total_return": 0.0245, "drawdown": -0.031,
        },
        "benchmark": {"spy_value": 524.10, "spy_return": 0.0041},
        "positions": [
            {
                "ticker": "SPY", "asset_class": "us_equity_etf", "strategy_id": "APEX-V1",
                "quantity": 60, "entry_price": 500.0, "current_price": 510.0,
                "market_value": 30_600.0, "unrealized_pnl": 600.0, "return_pct": 0.02,
                "weight": 0.512, "signal": 0.002347, "regime": "Bull / Low Vol",
            }
        ],
        "trades": [
            {
                "trade_id": "t1", "timestamp": "2026-08-14T21:00:00+00:00", "ticker": "SPY",
                "asset_class": "us_equity_etf", "strategy_id": "APEX-V1", "action": "buy",
                "quantity": 60, "price": 500.0, "fees": 1.5, "slippage": None,
                "realized_pnl": None, "signal": 0.002347, "regime": "Bull / Low Vol",
            }
        ],
        "signals": [],
        "risk": {},
        "options": [],
        "research_notes": "APEX-V1 frozen strategy.",
        "system_status": {
            "run_at": "2026-08-14T21:00:00+00:00", "git_commit": "abc123", "strategy_version": "APEX-V1",
            "broker_verified_paper": True, "n_tickers": 1, "n_errors": 0, "errors": [], "data_provider": "yfinance",
        },
    }
    payload.update(overrides)
    return payload


def test_portfolio_percent_conversion():
    mapped = map_export_to_base44(_export_payload())
    assert mapped["portfolio"]["total_return"] == 2.45
    assert mapped["portfolio"]["drawdown"] == -3.1


def test_portfolio_dollar_fields_pass_through_unchanged():
    mapped = map_export_to_base44(_export_payload())
    assert mapped["portfolio"]["total_value"] == 101_000.0
    assert mapped["portfolio"]["cash"] == 50_000.0
    assert mapped["portfolio"]["invested_value"] == 51_000.0


def test_benchmark_alpha_matches_base44_worked_example():
    mapped = map_export_to_base44(_export_payload())
    # 2.45% total_return - 0.41% spy_return = 2.04, matching Base44's own example
    assert round(mapped["benchmark"]["alpha_vs_spy"], 2) == 2.04


def test_position_weight_sent_as_fraction_not_percent():
    mapped = map_export_to_base44(_export_payload())
    assert mapped["positions"][0]["portfolio_weight"] == 0.512


def test_position_signal_and_regime_are_not_fabricated_categories():
    mapped = map_export_to_base44(_export_payload())
    pos = mapped["positions"][0]
    assert pos["signal"] == "0.002347"  # real numeric signal stringified (Base44 requires str), not a made-up label like "TREND_UP"
    assert pos["regime"] == "Bull / Low Vol"  # real regime string, not collapsed to "BULL"


def test_trade_signal_is_stringified_not_recategorized():
    mapped = map_export_to_base44(_export_payload())
    assert mapped["trades"][0]["signal"] == "0.002347"


def test_null_signal_stays_null_not_string_none():
    payload = _export_payload()
    payload["positions"][0]["signal"] = None
    mapped = map_export_to_base44(payload)
    assert mapped["positions"][0]["signal"] is None


def test_asset_class_is_mapped_to_base44_enum_not_internal_classification():
    mapped = map_export_to_base44(_export_payload())
    # Base44 requires one of ETF/OPTION/CASH; APEX's internal "us_equity_etf"
    # classification must not leak through unchanged.
    assert mapped["positions"][0]["asset_class"] == "ETF"
    assert mapped["trades"][0]["asset_class"] == "ETF"


def test_trade_action_is_uppercased():
    mapped = map_export_to_base44(_export_payload())
    assert mapped["trades"][0]["action"] == "BUY"


def test_untracked_trade_fields_stay_null():
    mapped = map_export_to_base44(_export_payload())
    assert mapped["trades"][0]["slippage"] is None
    assert mapped["trades"][0]["realized_pnl"] is None


def test_options_always_empty():
    mapped = map_export_to_base44(_export_payload())
    assert mapped["options"] == []


def test_research_is_omitted_not_fabricated():
    mapped = map_export_to_base44(_export_payload())
    assert "research" not in mapped


def test_system_status_maps_real_error_list_to_string():
    payload = _export_payload()
    payload["system_status"]["errors"] = [{"ticker": "TLT", "error": "data fetch failed"}]
    payload["system_status"]["n_errors"] = 1
    mapped = map_export_to_base44(payload)
    assert mapped["system_status"]["errors"] == "TLT: data fetch failed"


def test_system_status_no_errors_is_empty_string():
    mapped = map_export_to_base44(_export_payload())
    assert mapped["system_status"]["errors"] == ""


def test_anomaly_warning_surfaces_in_system_status_errors():
    payload = _export_payload()
    payload["system_status"]["anomaly_warning"] = "ANOMALY: 45.2% single-day equity loss ($45,519.40) exceeds..."
    mapped = map_export_to_base44(payload)
    assert "ANOMALY" in mapped["system_status"]["errors"]


def test_anomaly_warning_combines_with_real_errors():
    payload = _export_payload()
    payload["system_status"]["errors"] = [{"ticker": "TLT", "error": "data fetch failed"}]
    payload["system_status"]["anomaly_warning"] = "ANOMALY: equity swing"
    mapped = map_export_to_base44(payload)
    assert "TLT: data fetch failed" in mapped["system_status"]["errors"]
    assert "ANOMALY: equity swing" in mapped["system_status"]["errors"]


def test_test_flag_only_present_when_requested():
    mapped = map_export_to_base44(_export_payload())
    assert "test" not in mapped
    mapped_test = map_export_to_base44(_export_payload(), test=True)
    assert mapped_test["test"] is True


def test_missing_spy_value_does_not_crash_and_omits_alpha():
    payload = _export_payload()
    payload["benchmark"] = {"spy_value": None, "spy_return": None}
    mapped = map_export_to_base44(payload)
    assert mapped["benchmark"]["spy_return"] is None
    assert "alpha_vs_spy" not in mapped["benchmark"]
