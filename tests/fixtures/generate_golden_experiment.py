"""Generates tests/fixtures/golden_experiment.json -- the regression fixture for the research engine.

Scenario (fully deterministic, no network):
  * data:      2 synthetic assets (seeds 10, 11), 1440 business days from 2018-01-01, AR(1)=0.35 daily returns (trending)
  * baseline:  MEAN_REVERSION(window=20, horizon=5)            -- the deliberately wrong tool for trending data
  * challenger: grid of MOMENTUM(lookback 5 | 10, horizon=5)   -- finite, explicitly listed search space
  * periods:   research 2018-01-01..2021-06-30, validation 2021-07-01..2022-06-30, OOS 2022-07-01..2023-06-30
  * costs:     5 bps one-way; sizing 10% target vol, leverage 1.0, no regime gate (both arms)
  * plan:      Bonferroni, alpha 0.05, permutation/bootstrap seeds from random_seed=7
Expected structure (fold counts, trade counts, decision, criteria flags, gate outcome) is exact;
expected numbers are stored to 1e-6. Numbers were produced by the engine at the commit that added
this fixture and cross-checked by tests/test_lab_models_walkforward.py::test_independent_recomputation_of_one_fold_matches
(an independent by-hand rebuild of a fold from the existing model/sizing/accounting code).
Regenerate ONLY when the research engine is deliberately changed:

    .venv-mac/bin/python tests/fixtures/generate_golden_experiment.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from apex.research_lab import run_store as rs
from tests.lab_fixtures import run_experiment, setup_lab, supported_spec, trending_source


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ctx = setup_lab(Path(tmp))
        exp, runner, out = run_experiment(ctx, supported_spec(), trending_source())
        st = rs.ExperimentRunStore(ctx.runs_dir, exp.experiment_id)
        comp, dec, stats, oos = (st.read_stage(s) for s in (rs.STAGE_COMPARISON, rs.STAGE_DECISION, rs.STAGE_STATISTICS, rs.STAGE_OOS))
        r6 = lambda x: None if x is None else round(float(x), 6)  # noqa: E731
        side = lambda s: {k: (r6(comp[s][k]) if isinstance(comp[s][k], float) else comp[s][k]) for k in ("net_return", "sharpe", "max_drawdown", "win_rate", "trade_count", "fold_count", "n_obs", "total_costs", "gross_return")}  # noqa: E731
        golden = {
            "experiment_id": exp.experiment_id, "preregistration_hash": exp.preregistration_hash, "decision": dec["decision"],
            "sufficiency_ok": dec["sufficiency"]["ok"], "criteria": {c["name"]: c["passed"] for c in dec["criteria"]},
            "baseline": side("baseline"), "challenger": side("challenger"),
            "oos": {a: {"n_obs": oos[a]["n_obs"], "net_return": r6(oos[a]["net_return"]), "trade_count": oos[a]["trade_count"]} for a in ("baseline", "challenger")},
            "statistics": {"permutation_p": r6(stats["permutation"]["values"]["p_value"]), "adjusted_p": r6(stats["correction"]["adjusted_p"]), "family_size": stats["family_size_at_preregistration"]},
            "promotion_outcome": {"decision_acceptable": True, "candidate_state_after_run": "VALIDATED"},
        }
    path = Path(__file__).with_name("golden_experiment.json")
    path.write_text(json.dumps(golden, indent=1, sort_keys=True))
    print("wrote", path)
    print(json.dumps(golden, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
