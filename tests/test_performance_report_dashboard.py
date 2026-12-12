"""Research report, daily-report integration and dashboard data
(spec sections 25, 26, 28, 30)."""

import json
import re

import pandas as pd
import pytest

from apex.intraday.daily_snapshot import DailySnapshot
from apex.performance.common import MetricConfig, PerformanceConfig
from apex.performance.daily import build_daily_performance, daily_performance_dict, render_daily_text
from apex.performance.dashboard import build_dashboard_data
from apex.performance.engine import result_to_dict
from apex.performance.provenance import ResearchLabel, ResearchPeriod
from apex.performance.report import SECTIONS, render_report
from tests.perf_frames import LOW_CFG, evaluate, golden_frames

PERIODS = (
    ResearchPeriod(ResearchLabel.OUT_OF_SAMPLE, pd.Timestamp("2024-06-01", tz="UTC"), pd.Timestamp("2024-06-12", tz="UTC"), "test"),
    ResearchPeriod(ResearchLabel.PROSPECTIVE_PAPER, pd.Timestamp("2024-06-12", tz="UTC"), None, "test"),
)


@pytest.fixture(scope="module")
def res():
    return evaluate(golden_frames(), PerformanceConfig(metrics=LOW_CFG.metrics, research_periods=PERIODS, bootstrap_resamples=100,
                                                     configuration_version="cfg-1", system_version="sys-1"))


@pytest.fixture(scope="module")
def strict():  # default sufficiency thresholds: most risk-adjusted metrics are unavailable on 6 days
    return evaluate(golden_frames(), PerformanceConfig(metrics=MetricConfig(), bootstrap_resamples=100))


# ------------------------------------------------------------ report
def test_report_has_all_fifteen_sections_in_order(res):
    text = render_report(res)
    headers = re.findall(r"^## (\d+)\. (.+)$", text, flags=re.M)
    assert [int(n) for n, _ in headers] == list(range(1, 16))
    assert [t for _, t in headers] == list(SECTIONS)


def test_report_labels_observed_paper_and_keeps_backtest_and_oos_separate(res):
    text = render_report(res)
    assert "OBSERVED PAPER PERFORMANCE" in text and "HISTORICAL BACKTEST RESULTS" in text and "OUT-OF-SAMPLE RESULTS" in text
    prov = text.split("## 14. Research Provenance")[1].split("## 15.")[0]
    assert "OUT_OF_SAMPLE" in prov and "PROSPECTIVE_PAPER" in prov  # each label has its own row; no combined row
    assert "not recomputed or merged" in prov and "research/2021_2024_oos_validation_report.md" in prov


def test_report_shows_unavailable_metrics_as_na_never_zero_or_nan(strict):
    text = render_report(strict)
    assert "n/a (INSUFFICIENT_DATA" in text
    assert not re.search(r"\bnan\b", text.lower()) and "inf%" not in text and "inf" not in re.findall(r"[-+]?\d[\d.,]*|\binf\b", text.lower())
    sharpe_row = [ln for ln in text.splitlines() if ln.startswith("| sharpe_ratio")][0]
    assert "n/a" in sharpe_row and "0.000" not in sharpe_row


def test_report_numbers_match_the_engine(res):
    text = render_report(res)
    assert "$100,985.65" in text and "+0.99%" in text and "$985.65" in text
    assert "reconciles to the portfolio ledger" in text and "Alpha is not computed" in text
    assert "statistical estimates, not proof of future profitability" in text.lower().replace("**", "")


def test_report_lists_limitations_and_integrity_issues():
    from tests.perf_frames import evaluate as ev
    f = golden_frames()
    f["closed_trades"] = f["closed_trades"].iloc[1:]
    text = render_report(ev(f))
    assert "Current Limitations" in text and "[ERROR] ORPHAN_ENTRY" in text and "ERRORS PRESENT" in text and "NOT reconciled" in text


def test_report_tables_escape_pipes(res):
    for line in render_report(res).splitlines():
        if line.startswith("| calmar_ratio"):
            assert "\\|" in line  # the methodology text contains "|max drawdown|"


# ------------------------------------------------------------ daily report
def test_daily_section_has_every_required_field_and_ties_to_the_ledger(res):
    dp = build_daily_performance(res, "2024-06-12", risk_events=["risk-evt-1"])
    assert dp.available and dp.portfolio_equity == pytest.approx(100_335.10) and dp.daily_pnl == pytest.approx(-25.50)
    assert dp.cumulative_pnl == pytest.approx(335.10) and dp.daily_return == pytest.approx(-25.5 / 100_360.6)
    assert dp.drawdown == pytest.approx(100_335.10 / 100_360.60 - 1) and dp.gross_exposure == pytest.approx(9_400.0) and dp.net_exposure == pytest.approx(-9_400.0)
    assert [(p["ticker"], p["direction"]) for p in dp.open_positions] == [("TLT", "short")]
    assert [(c["ticker"], c["realized_net"]) for c in dp.closed_trades] == [("SPY", pytest.approx(949.5))]
    assert dp.benchmark_return["SPY"] == pytest.approx(502 / 503 - 1)
    assert dp.risk_events[0] == "risk-evt-1" and any("NEW_MAX_DRAWDOWN" in e for e in dp.risk_events)
    # contribution: day's change in group P&L sums to the day's portfolio P&L
    assert sum(dp.strategy_contribution.values()) == pytest.approx(-25.5, abs=0.02) and sum(dp.asset_contribution.values()) == pytest.approx(-25.5, abs=0.02)
    assert sum(dp.asset_class_contribution.values()) == pytest.approx(-25.5, abs=0.02) and set(dp.asset_class_contribution) == {"ETF"}  # only classes that had positions
    assert dp.top_contributors[0] == {"asset": "SPY", "pnl": pytest.approx(949.5 - 475.0)}  # realized 949.50 vs. yesterday's open 475.00
    assert dp.largest_detractors[0]["asset"] == "TLT" and dp.largest_detractors[0]["pnl"] == pytest.approx(-500.0)


def test_daily_contributions_across_days_add_up_to_the_cumulative_pnl(res):
    total = sum(sum(build_daily_performance(res, d).strategy_contribution.values()) for d in res.equity.daily.index)
    assert total == pytest.approx(985.65, abs=0.05)


def test_daily_text_is_concise_and_labels_the_portfolio_as_simulated(res):
    text = render_daily_text(build_daily_performance(res, "2024-06-12"))
    assert "SIMULATED" in text and "$100,335.10" in text and "Top contributors" in text and "Largest detractors" in text
    assert len(text.splitlines()) <= 12 and len(text) < 1800  # short enough to email


def test_daily_section_for_a_date_without_snapshots_is_unavailable_not_zeros(res):
    dp = build_daily_performance(res, "2024-06-15")  # a Saturday
    assert not dp.available and dp.portfolio_equity is None and dp.daily_pnl is None
    assert "unavailable" in render_daily_text(dp)


def test_daily_snapshot_carries_the_performance_section_additively(res):
    dp = build_daily_performance(res, "2024-06-12")
    snap = DailySnapshot(
        date="2024-06-12", portfolio_equity=1.0, cash=1.0, gross_exposure=0.0, net_exposure=0.0, daily_pnl=0.0, total_pnl=0.0, drawdown=0.0, open_positions=[],
        closed_trades=[], etf_exposure=0.0, options_exposure=0.0, risk_events=[], blocked_entries=0, risk_halts=[], performance=daily_performance_dict(dp),
    )
    assert snap.performance["portfolio_equity"] == pytest.approx(100_335.10)
    assert DailySnapshot(
        date="d", portfolio_equity=1.0, cash=1.0, gross_exposure=0.0, net_exposure=0.0, daily_pnl=0.0, total_pnl=0.0, drawdown=0.0, open_positions=[],
        closed_trades=[], etf_exposure=0.0, options_exposure=0.0, risk_events=[], blocked_entries=0, risk_halts=[]).performance is None  # unchanged default


# ------------------------------------------------------------ dashboard
def test_dashboard_sections_and_json_safety(res):
    data = build_dashboard_data(res)
    assert set(data) == {"overview", "attribution", "risk", "execution", "research", "integrity"}
    json.dumps(data, allow_nan=False)
    ov = data["overview"]
    assert ov["portfolio_equity"] == pytest.approx(100_985.65) and ov["total_return"]["value"] == pytest.approx(0.0098565)
    assert ov["trade_count"]["value"] == 3 and len(ov["equity_curve"]) == 6 and len(ov["drawdown_curve"]) == 6
    assert set(data["attribution"]) == {"by_strategy", "by_asset", "by_asset_class", "by_regime"}
    assert data["execution"]["net_pnl"] == pytest.approx(985.65) and data["execution"]["fees"] == pytest.approx(74.35)
    assert data["research"]["labels_present"] == ["OUT_OF_SAMPLE", "PROSPECTIVE_PAPER"] and data["research"]["model_versions"] == ["m1", "m2"]
    assert data["research"]["research_periods"][0]["label"] == "OUT_OF_SAMPLE" and data["integrity"]["reconciled"] is True


def test_dashboard_never_invents_numbers_when_data_is_missing(strict):
    empty = evaluate({"portfolio_states": pd.DataFrame(), "position_snapshots": pd.DataFrame(), "trade_ledger": pd.DataFrame(), "closed_trades": pd.DataFrame()}, benchmark=False)
    data = build_dashboard_data(empty)
    json.dumps(data, allow_nan=False)
    assert data["overview"]["equity_curve"] == [] and data["overview"]["portfolio_equity"] is None and data["overview"]["daily_return"] is None
    assert data["overview"]["sharpe"]["value"] is None and data["overview"]["sharpe"]["status"] == "INSUFFICIENT_DATA"
    assert data["risk"]["gross_exposure"] is None and data["attribution"]["by_strategy"] == []
    s = build_dashboard_data(strict)
    assert s["overview"]["sharpe"]["value"] is None and s["overview"]["sharpe"]["status"] == "INSUFFICIENT_DATA"  # real data, but 6 < 30 days


def test_result_summary_is_json_safe_and_labels_statuses(res, strict):
    text = json.dumps(result_to_dict(strict), allow_nan=False)
    assert '"INSUFFICIENT_DATA"' in text
