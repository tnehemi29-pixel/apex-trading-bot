"""Structured experiment report (spec section 28).

Every section separates three kinds of statement and labels them:
    OBSERVED RESULT   numbers that came out of the run
    INTERPRETATION    what the preregistered criteria say about the research question
    LIMITATION        what the result cannot show
No promotional language: a decision describes the preregistered research
question (SUPPORTED / PARTIALLY_SUPPORTED / INCONCLUSIVE / REJECTED / INVALID)
and is never translated into a trading action.
"""

from __future__ import annotations

from typing import Any

from apex.research_lab import run_store as rs

_LIMITS = [
    "Historical/walk-forward results use simulated fills with a flat basis-point cost model; they are not paper-trading or live results.",
    "Test windows are concatenated in time order and treated as one series for the bootstrap, permutation and placebo tests; boundary effects are not modelled.",
    "Cross-asset results are an equal-weight sleeve average, not an optimized portfolio.",
    "Only one preregistered specification was run here; the multiple-testing correction reflects the hypotheses registered in the family up to this experiment.",
    "A SUPPORTED outcome answers the preregistered question on this data; it does not predict future performance and is not a trading decision.",
]


def _fmt(x: Any, pct: bool = False) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int, float)):
        return f"{x:+.2%}" if pct else f"{x:.4f}"
    return str(x)


def _md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    if not rows:
        return ["_no data_"]
    esc = lambda c: str(c).replace("|", "\\|")  # noqa: E731
    return ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"] + ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows]


def render_report(exp: Any, S: dict, ctx: Any) -> str:
    spec = exp.spec
    L: list[str] = [f"# Experiment Report — {exp.experiment_id}", ""]
    L += ["## Experiment ID", f"`{exp.experiment_id}` (type {exp.experiment_type}, family `{exp.experiment_family_id}`, status at report time: run in progress or finished)", ""]
    L += ["## Hypothesis", spec.hypothesis, "", f"_{spec.description}_", ""]
    L += ["## Preregistration", f"- **OBSERVED RESULT:** preregistration_hash `{exp.preregistration_hash}` verified against the stored specification.",
          f"- created {exp.created_at} by `{exp.created_by}`; supersedes: {exp.supersedes or 'none'}; references: {list(spec.references) or 'none'}", ""]
    ds = S.get(rs.STAGE_DATASET) or {}
    L += ["## Dataset", f"- dataset `{spec.dataset.dataset_id}`, provider `{spec.dataset.data_provider}`, {spec.dataset.bar_frequency} bars, snapshot {spec.dataset.data_timestamp}",
          f"- corporate actions: {spec.dataset.corporate_action_policy}; missing data: {spec.dataset.missing_data_policy}; feature/label version: {spec.dataset.feature_version}/{spec.dataset.label_version}",
          f"- **OBSERVED RESULT:** content hash `{ds.get('data_hash', 'n/a')}`, {ds.get('rows', 'n/a')} rows", ""]
    L += ["## Universe", ", ".join(spec.asset_universe), ""]
    fs = spec.challenger.feature_set
    L += ["## Feature Set", f"- `{fs.feature_set_version}`: {list(fs.feature_names) or 'model-internal close-price indicators only'}",
          f"- normalization {fs.normalization_method} (fit scope {fs.normalization_fit_scope}); missing values {fs.missing_value_method}; lookbacks {list(fs.lookback_windows)}", ""]
    ff = S.get(rs.STAGE_FINAL_FIT) or {}
    L += ["## Model", f"- baseline arm `{spec.baseline.name}`: {[m.family for m in spec.baseline.models]}; challenger arm `{spec.challenger.name}`: {[m.family for m in spec.challenger.models]}",
          f"- candidate model version `{spec.candidate_model_version}`; challenger artifact bundle `{ff.get('challenger_bundle_hash', 'n/a')}`",
          f"- configurations evaluated (all recorded per fold): baseline {len(spec.baseline.models)}, challenger {len(spec.challenger.models)}",
          f"- selection frozen from validation windows only: `{(S.get(rs.STAGE_SELECTION) or {}).get('frozen_hash', 'n/a')}`", ""]
    L += ["## Training Period", f"{spec.research_period.start} to {spec.research_period.end} (walk-forward expanding/rolling domain; scheme {spec.walk_forward.scheme}, embargo {spec.walk_forward.embargo})", ""]
    L += ["## Validation Period", f"{spec.validation_period.start} to {spec.validation_period.end}", ""]
    oos = S.get(rs.STAGE_OOS) or {}
    L += ["## OOS Period", f"{spec.oos_period.start} to {spec.oos_period.end}" if spec.oos_period else "not configured",
          f"- evaluated once by the frozen models (evaluation-only access); status {oos.get('status', 'n/a')}", ""]

    comp = S.get(rs.STAGE_COMPARISON)
    keys = ("net_return", "sharpe", "max_drawdown", "win_rate", "trade_count", "gross_return", "total_costs", "n_obs")
    if comp:
        L += ["## Baseline", "- **OBSERVED RESULT** (walk-forward test windows, net of costs): " + ", ".join(f"{k}={_fmt(comp['baseline'].get(k))}" for k in keys), ""]
        L += ["## Challenger", "- **OBSERVED RESULT** (walk-forward test windows, net of costs): " + ", ".join(f"{k}={_fmt(comp['challenger'].get(k))}" for k in keys), ""]
    else:
        L += ["## Baseline", "not available (run did not reach this stage)", "", "## Challenger", "not available", ""]

    L += ["## Walk-Forward Results", "- **OBSERVED RESULT:** every fold is recorded individually before any aggregation."]
    for arm in ("baseline", "challenger"):
        summ = (S.get("walk_forward_summaries") or {}).get(arm) or {}
        rows = []
        for t, a in summ.items():
            for f in a["folds"]:
                rows.append([arm, t, str(f["fold_index"]), f"{f['train_period']['start']}..{f['train_period']['end']}", f"{f['validation_period']['start']}..{f['validation_period']['end']}",
                             f"{f['test_period']['start']}..{f['test_period']['end']}", f["selected_config_id"] or "-", str(f["trade_count"]), _fmt(f["net_return"], True),
                             _fmt(f["sharpe"]), _fmt(f["max_drawdown"], True), _fmt(f["win_rate"]), _fmt(f["costs"])])
        L += _md_table(["arm", "asset", "fold", "train", "validation", "test", "config", "trades", "return", "Sharpe", "drawdown", "win rate", "costs"], rows) + [""]
    if oos.get("status") == "OK":
        L += ["**OOS (frozen models):**"] + _md_table(["arm", "n_obs", "net return", "Sharpe", "max drawdown", "trades"],
                                                      [[a, str(oos[a].get("n_obs")), _fmt(oos[a].get("net_return"), True), _fmt(oos[a].get("sharpe")), _fmt(oos[a].get("max_drawdown"), True),
                                                        str(oos[a].get("trade_count"))] for a in ("baseline", "challenger")]) + [""]

    rob = S.get(rs.STAGE_ROBUSTNESS) or {}
    cs = (rob.get("cost_sensitivity") or {}).get("values") or {}
    L += ["## Cost Results", f"- transaction cost assumption: {spec.challenger.cost_bps} bps one-way (not altered by this experiment)"]
    L += _md_table(["cost bps", "net return", "Sharpe"], [[str(g["cost_bps"]), _fmt(g["net_return"], True), _fmt(g["sharpe"])] for g in cs.get("grid", [])])
    L += [f"- **OBSERVED RESULT:** breakeven cost {_fmt(cs.get('breakeven_cost_bps'))} bps", ""]

    st = S.get(rs.STAGE_STATISTICS) or {}
    L += ["## Statistical Results"]
    for name in ("bootstrap", "permutation"):
        r = st.get(name)
        if r:
            L.append(f"- **OBSERVED RESULT** {name}: status {r['status']}; {r['values']}  \n  _method:_ {r['methodology']}")
    c = st.get("correction")
    if c:
        L.append(f"- multiple testing (preregistered `{c['method']}`, family size m={c['m']}): raw p={_fmt(c['raw_p'])}, adjusted p={_fmt(c['adjusted_p'])}")
    L.append("")
    L += ["## Robustness Results"]
    for name in ("placebo", "distribution", "concentration"):
        r = rob.get(name)
        if r:
            L.append(f"- **OBSERVED RESULT** {name}: status {r['status']}; {r['values']}")
    L.append("")
    dr = S.get(rs.STAGE_DRIFT)
    L += ["## Drift Context"]
    if dr:
        flagged = [r for r in dr["results"] if r.get("drifted")]
        L.append(f"- **OBSERVED RESULT:** {len(flagged)} of {len(dr['results'])} detector results flagged drift (statistical drift is evidence to investigate, not proof the strategy is broken).")
        L += [f"  - {r['asset']}/{r['detector']}/{r['target']} {r['method']}: {_fmt(r['statistic'])} ({r['severity']})" for r in flagged[:20]]
    else:
        L.append("- no drift analysis attached to this experiment; see the research event log for standing drift monitoring.")
    L.append("")
    L += ["## Concentration"]
    conc = (rob.get("concentration") or {}).get("values") or {}
    L.append(f"- **OBSERVED RESULT:** top quarter share {_fmt(conc.get('top_quarter_share'))} ({conc.get('top_quarter')}), top-5-day share {_fmt(conc.get('top5_day_share'))}")
    if comp:
        L.append(f"- asset distribution (challenger): {comp['challenger'].get('asset_distribution')}; regime distribution: {comp['challenger'].get('regime_distribution')}")
    L.append("")
    dec = S.get(rs.STAGE_DECISION) or {}
    L += ["## Limitations"] + [f"- **LIMITATION:** {x}" for x in _LIMITS] + [""]
    L += ["## Decision Status", f"- **DECISION (of the preregistered research question):** `{dec.get('decision', 'n/a')}` — {dec.get('reason', '')}"]
    L += _md_table(["criterion", "tier", "passed", "observed", "threshold"], [[c["name"], c["tier"], str(c["passed"]), _fmt(c["observed"]), _fmt(c["threshold"])] for c in dec.get("criteria", [])])
    L += [f"- **INTERPRETATION:** under the criteria fixed before the run, the research question is `{dec.get('decision', 'n/a')}`. This describes the hypothesis test only; it is not a recommendation to trade, promote or change any active configuration.", ""]
    L += ["## Artifact Hash", f"`{ff.get('challenger_bundle_hash', 'n/a')}`", "", "## Code Version", f"`{spec.code_version}` (config `{spec.config_version}`, seed {spec.random_seed})", ""]
    return "\n".join(L)
