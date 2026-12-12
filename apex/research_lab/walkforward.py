"""Walk-forward evaluation (spec sections 11, 13).

TRAIN -> (embargo) -> VALIDATE -> (embargo) -> TEST -> roll forward -> repeat.
Per fold and per asset: every listed model configuration is fit on the training
window and scored on the VALIDATION window only; the best (deterministic
tie-break: listed order) is refit on train+validation and evaluated on the TEST
window. Each fold's result is recorded BEFORE any aggregation. Accounting is the
existing `apex.research.backtest.net_strategy_returns` (position[t-1] earns
return[t], turnover cost charged when the position changes); a flat position is
assumed before each window, so entering costs are charged inside the window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from apex.models.linear_alpha import InsufficientTrainingDataError
from apex.portfolio.sizing import SizingContext, volatility_target_sizing
from apex.regime.labeling import threshold_regime
from apex.research import metrics as rm
from apex.research.backtest import net_strategy_returns
from apex.research_lab.common import SpecError
from apex.research_lab.features import build_feature_matrix
from apex.research_lab.models import ModelAdapter, create_adapter
from apex.research_lab.resources import Budget
from apex.research_lab.spec import ArmSpec, ModelSpec, WalkForwardSpec


@dataclass(frozen=True)
class Fold:
    index: int
    train_start: int
    train_end: int  # exclusive
    val_start: int
    val_end: int
    test_start: int
    test_end: int


def generate_folds(n: int, wf: WalkForwardSpec) -> list[Fold]:
    if wf.step < wf.test:
        raise SpecError("walk-forward step must be >= test length")
    folds: list[Fold] = []
    i = 0
    while True:
        train_end = wf.initial_train + i * wf.step
        val_start = train_end + wf.embargo
        val_end = val_start + wf.validation
        test_start = val_end + wf.embargo
        test_end = test_start + wf.test
        if test_end > n:
            break
        train_start = 0 if wf.scheme == "EXPANDING" else max(0, train_end - int(wf.rolling_train or wf.initial_train))
        folds.append(Fold(i, train_start, train_end, val_start, val_end, test_start, test_end))
        i += 1
    return folds


def _num(x: float | None) -> float | None:
    return None if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))) else float(x)


def window_returns(positions: pd.Series, asset_return: pd.Series, cost_bps: float) -> pd.DataFrame:
    """gross / turnover / cost / net returns over the window; flat before the first row."""
    idx = positions.index
    pos = pd.concat([pd.Series([0.0], index=[idx[0] - pd.Timedelta(days=1)]), positions])
    ret = pd.concat([pd.Series([0.0], index=[idx[0] - pd.Timedelta(days=1)]), asset_return.reindex(idx).fillna(0.0)])
    net = net_strategy_returns(pos, ret, cost_bps)
    turnover = pos.diff().abs()
    gross = pos.shift(1) * ret
    out = pd.DataFrame({"gross": gross, "turnover": turnover, "cost": turnover * (cost_bps / 10_000), "net": net}).iloc[1:]
    return out.fillna(0.0)


def count_trades(positions: pd.Series) -> int:
    """Entries: flat->position, or a sign flip (a flip counts as one new trade)."""
    pos = pd.concat([pd.Series([0.0]), positions.reset_index(drop=True)]).to_numpy()
    prev, cur = pos[:-1], pos[1:]
    entry = (prev == 0) & (cur != 0)
    flip = (prev != 0) & (cur != 0) & (np.sign(prev) != np.sign(cur))
    return int((entry | flip).sum())


def summarize_net(net: pd.Series, periods_per_year: int = 252) -> dict[str, Any]:
    if len(net) == 0:
        return {"n_obs": 0, "net_return": None, "sharpe": None, "sortino": None, "max_drawdown": None, "win_rate": None}
    return {
        "n_obs": int(len(net)), "net_return": _num(float((1 + net).prod() - 1)), "sharpe": _num(rm.sharpe_ratio(net, periods_per_year=periods_per_year)),
        "sortino": _num(rm.sortino_ratio(net, periods_per_year=periods_per_year)), "max_drawdown": _num(rm.max_drawdown(net)), "win_rate": _num(rm.win_rate(net)),
    }


def make_positions(out, regimes: pd.Series, arm: ArmSpec, window: pd.Index) -> pd.Series:
    """Target position for each row in `window` from an AlphaOutput, using the arm's frozen sizing + regime gate."""
    s = arm.sizing
    qualifying = set(arm.regime.qualifying_regimes)
    er, conf, vol = out.expected_return.reindex(window), out.confidence.reindex(window), out.expected_volatility.reindex(window)
    reg = regimes.reindex(window)
    vals = []
    for t in window:
        if qualifying and reg.get(t) not in qualifying:
            vals.append(0.0)
            continue
        p = volatility_target_sizing(SizingContext(er[t], conf[t], vol[t]), s.target_annual_vol, s.max_leverage, s.min_confidence)
        vals.append(0.0 if pd.isna(p) else p)
    return pd.Series(vals, index=window, dtype=float)


@dataclass
class FoldResult:
    fold_index: int
    ticker: str
    train_period: dict
    validation_period: dict
    test_period: dict
    selected_config_id: str | None
    validation_scores: list[dict]  # EVERY configuration evaluated on validation, in listed order
    trade_count: int
    net_return: float | None
    sharpe: float | None
    max_drawdown: float | None
    win_rate: float | None
    costs: float
    gross_return: float | None
    n_obs: int
    status: str = "OK"
    note: str = ""


@dataclass
class AssetWalkForward:
    ticker: str
    folds: list[FoldResult] = field(default_factory=list)
    test_frames: dict[int, pd.DataFrame] = field(default_factory=dict)  # fold -> window_returns frame (gross/turnover/cost/net)
    test_positions: dict[int, pd.Series] = field(default_factory=dict)
    selected_counts: dict[str, int] = field(default_factory=dict)


def _period_dict(idx: pd.Index, a: int, b: int) -> dict:
    return {"start": str(idx[a].date()), "end": str(idx[b - 1].date())}


def _fit(model_spec: ModelSpec, feats: pd.DataFrame, close: pd.Series, arm: ArmSpec, seed: int, code_version: str, period: dict) -> ModelAdapter:
    return create_adapter(model_spec.family, model_spec.hyperparameters, arm.feature_set.feature_set_version, seed, code_version).fit(feats, close, period)


def run_asset_walk_forward(
    ticker: str, ohlcv: pd.DataFrame, arm: ArmSpec, wf: WalkForwardSpec, seed: int, code_version: str, budget: Budget | None = None,
    domain_end_pos: int | None = None,
) -> AssetWalkForward:
    """`ohlcv` rows [0, domain_end_pos) form the walk-forward domain (research+validation
    periods). Nothing at or after `domain_end_pos` (e.g. the OOS window) is ever read."""
    domain = ohlcv if domain_end_pos is None else ohlcv.iloc[:domain_end_pos]
    close = domain["close"]
    feats = build_feature_matrix(arm.feature_set, domain)
    regimes = threshold_regime(close, arm.regime.return_window, arm.regime.vol_window)
    asset_return = close.pct_change()
    result = AssetWalkForward(ticker)
    for fold in generate_folds(len(domain), wf):
        if budget is not None:
            budget.check(f"{ticker} fold {fold.index}")
        idx = domain.index
        train_close, train_feats = close.iloc[fold.train_start:fold.train_end], feats.iloc[fold.train_start:fold.train_end]
        scores: list[dict] = []
        best: tuple[float, int] | None = None
        for k, ms in enumerate(arm.models):
            entry = {"config_id": ms.config_id(), "family": ms.family, "hyperparameters": dict(ms.hyperparameters), "validation_sharpe": None,
                     "validation_net_return": None, "status": "OK"}
            try:
                adapter = _fit(ms, train_feats, train_close, arm, seed, code_version, _period_dict(idx, fold.train_start, fold.train_end))
                vend = fold.val_end
                out = adapter.predict(feats.iloc[fold.train_start:vend], close.iloc[fold.train_start:vend])
                vwin = idx[fold.val_start:fold.val_end]
                vpos = make_positions(out, regimes, arm, vwin)
                vnet = window_returns(vpos, asset_return, arm.cost_bps)["net"]
                summary = summarize_net(vnet)
                entry["validation_sharpe"], entry["validation_net_return"] = summary["sharpe"], summary["net_return"]
                score = summary["sharpe"] if summary["sharpe"] is not None else -np.inf
                if best is None or score > best[0]:  # strict >: ties keep the earlier-listed configuration
                    best = (score, k)
            except InsufficientTrainingDataError as exc:
                entry["status"], entry["error"] = "INSUFFICIENT_TRAINING_DATA", str(exc)
            scores.append(entry)
        tperiod = _period_dict(idx, fold.test_start, fold.test_end)
        base: dict[str, Any] = dict(fold_index=fold.index, ticker=ticker, train_period=_period_dict(idx, fold.train_start, fold.train_end),
                    validation_period=_period_dict(idx, fold.val_start, fold.val_end), test_period=tperiod, validation_scores=scores)
        if best is None:
            result.folds.append(FoldResult(selected_config_id=None, trade_count=0, net_return=None, sharpe=None, max_drawdown=None, win_rate=None, costs=0.0,
                                           gross_return=None, n_obs=0, status="SKIPPED", note="no configuration could be fit", **base))
            continue
        chosen = arm.models[best[1]]
        refit_end = fold.val_end
        adapter = _fit(chosen, feats.iloc[fold.train_start:refit_end], close.iloc[fold.train_start:refit_end], arm, seed, code_version,
                       _period_dict(idx, fold.train_start, refit_end))
        out = adapter.predict(feats.iloc[fold.train_start:fold.test_end], close.iloc[fold.train_start:fold.test_end])
        twin = idx[fold.test_start:fold.test_end]
        tpos = make_positions(out, regimes, arm, twin)
        frame = window_returns(tpos, asset_return, arm.cost_bps)
        s = summarize_net(frame["net"])
        result.folds.append(FoldResult(
            selected_config_id=chosen.config_id(), trade_count=count_trades(tpos), net_return=s["net_return"], sharpe=s["sharpe"], max_drawdown=s["max_drawdown"],
            win_rate=s["win_rate"], costs=float(frame["cost"].sum()), gross_return=_num(float((1 + frame["gross"]).prod() - 1)), n_obs=s["n_obs"], **base,
        ))
        result.test_frames[fold.index], result.test_positions[fold.index] = frame, tpos
        result.selected_counts[chosen.config_id()] = result.selected_counts.get(chosen.config_id(), 0) + 1
    return result


def modal_config(counts: dict[str, int], arm: ArmSpec) -> ModelSpec:
    """Most frequently selected configuration across folds (ties -> earlier listed). Uses validation-based selections only."""
    order = {ms.config_id(): i for i, ms in enumerate(arm.models)}
    if not counts:
        return arm.models[0]
    best = sorted(counts, key=lambda c: (-counts[c], order.get(c, 10**6)))[0]
    return arm.models[order[best]]
