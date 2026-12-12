"""APEX-V1 as the explicit FROZEN_ACTIVE baseline (Phase 9, section 2).

The frozen V1 definition is read from what is ALREADY in the repository, not re-typed:
  * scripts/prospective_daily_job.py   -- STRATEGY_VERSION, UNIVERSE, QUALIFYING_REGIMES, SIZING_FN, COST_BPS,
                                          model_factory, the run_signal_to_order call (extracted with `ast`; the script
                                          is never imported, so no broker module is loaded)
  * apex/execution/signal_to_order.py  -- lookback_years default
  * apex/intraday/strategy_gate.py     -- Phase 3's copy of the same rule (cross-checked; a mismatch fails closed)
  * the source files that implement the model, sizing and regime rule (content-hashed = the "code fingerprint")
  * research/prospective_v1_spec.md, research/version_history.md, research/research_log.md (content-hashed provenance, recorded with
    the registration but NOT part of the artifact hash)

Nothing is trained or fabricated. The artifact is the content-addressed JSON of this frozen definition
(V1 refits daily, so no fitted parameters exist to store). Registering it changes NO behavior: it only records V1
in the Phase 8 governance system as the first FROZEN_ACTIVE version.
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from functools import partial
from typing import Any, Mapping, cast

import pandas as pd

from apex.intraday.execution_model import ExecutionConfig
from apex.intraday.entry_engine import EntryConfig
from apex.intraday.exit_engine import ExitConfig
from apex.intraday.risk_engine import RiskLimits
from apex.ops.config_registry import ConfigRegistry, ConfigVersion
from apex.ops.repo_state import RepoState
from apex.research_lab.common import GovernanceError, IntegrityError, hash_of, to_plain
from apex.research_lab.context import GovernanceContext
from apex.research_lab.features import V1_FEATURE_SET
from apex.research_lab.promotion import ApprovalEvent, bootstrap_baseline
from apex.research_lab.spec import DatasetDefinition

ROOT = Path(__file__).resolve().parents[2]
STRATEGY_ID = "APEX-V1"
SYSTEM_VERSION = "APEX-INTRADAY-V1-PHASE11"
V1_MODEL_VERSION = "apex-v1-ensemble"
V1_CONFIG_VERSION = "CFG-V1-BASELINE"
V1_DATASET_ID = "APEX-V1-YF-1D-ROLLING10Y"
CODE_FINGERPRINT_FILES = (
    "scripts/prospective_daily_job.py", "apex/models/base.py", "apex/models/linear_alpha.py", "apex/models/momentum.py", "apex/models/mean_reversion.py",
    "apex/ensemble/aggregation.py", "apex/portfolio/sizing.py", "apex/regime/labeling.py", "apex/execution/signal_to_order.py", "apex/intraday/strategy_gate.py",
)
PROVENANCE_FILES = ("research/prospective_v1_spec.md", "research/version_history.md", "research/research_log.md", "research/2021_2024_oos_validation_report.md")


class BaselineError(GovernanceError):
    pass


def _file_hash(root: Path, rel: str) -> str:
    p = root / rel
    if not p.is_file():
        raise BaselineError(f"required V1 source file is missing: {rel}")
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _literal(node: ast.AST) -> Any:
    return ast.literal_eval(node)


def _kw(call: ast.Call) -> dict[str, Any]:
    return {k.arg: _literal(k.value) for k in call.keywords if k.arg}


def extract_v1_from_daily_job(path: Path) -> dict[str, Any]:
    """AST-only extraction of the frozen V1 constants from the daily job. Fails closed if the script no longer has the expected shape."""
    tree = ast.parse(path.read_text())
    consts: dict[str, Any] = {}
    sizing: dict[str, Any] | None = None
    models: dict[str, dict[str, Any]] = {}
    call_kwargs: dict[str, Any] | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("STRATEGY_VERSION", "UNIVERSE", "QUALIFYING_REGIMES", "COST_BPS"):
                consts[name] = _literal(node.value)
            elif name == "SIZING_FN" and isinstance(node.value, ast.Call) and getattr(node.value.func, "id", "") == "partial":
                sizing = _kw(node.value)
        elif isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("MomentumModel", "MeanReversionModel"):
            models[cast(ast.Name, node.func).id] = _kw(node)
        elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "run_signal_to_order":
            call_kwargs = {k.arg: (_literal(k.value) if isinstance(k.value, ast.Constant) else f"<{ast.unparse(k.value)}>") for k in node.keywords if k.arg}
    need = {"STRATEGY_VERSION", "UNIVERSE", "QUALIFYING_REGIMES", "COST_BPS"}
    if not need <= set(consts) or sizing is None or set(models) != {"MomentumModel", "MeanReversionModel"} or call_kwargs is None:
        raise BaselineError("scripts/prospective_daily_job.py no longer has the expected frozen-V1 shape; refusing to guess the baseline")
    return {"strategy_version": consts["STRATEGY_VERSION"], "universe": list(consts["UNIVERSE"]), "qualifying_regimes": sorted(consts["QUALIFYING_REGIMES"]),
            "cost_bps": consts["COST_BPS"], "sizing": sizing, "momentum": models["MomentumModel"], "mean_reversion": models["MeanReversionModel"],
            "run_signal_to_order_kwargs": call_kwargs}


def _function_default(path: Path, func: str, arg: str) -> Any:
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.FunctionDef) and node.name == func:
            args = node.args.args + node.args.kwonlyargs
            defaults = [None] * (len(node.args.args) - len(node.args.defaults)) + list(node.args.defaults) + list(node.args.kw_defaults)
            for a, d in zip(args, defaults):
                if a.arg == arg and d is not None:
                    return _literal(d)
    raise BaselineError(f"cannot find default of {func}({arg}=...) in {path.name}")


def build_v1_frozen_definition(root: Path = ROOT) -> dict[str, Any]:
    """The content-addressed V1 definition: strategy + code fingerprint + feature set."""
    job = extract_v1_from_daily_job(root / "scripts" / "prospective_daily_job.py")
    lookback = _function_default(root / "apex" / "execution" / "signal_to_order.py", "run_signal_to_order", "lookback_years")
    # cross-check Phase 3's copy of the rule (apex/intraday/strategy_gate.py): the two must agree or the baseline is ambiguous
    from apex.intraday import strategy_gate as sg
    gate_sizing = dict(cast("partial[float]", sg.APEX_V1_SIZING_FN).keywords)
    if sorted(sg.APEX_V1_QUALIFYING_REGIMES) != job["qualifying_regimes"] or gate_sizing != job["sizing"]:
        raise BaselineError("apex/intraday/strategy_gate.py disagrees with scripts/prospective_daily_job.py about the frozen V1 rule "
                            f"(regimes {sorted(sg.APEX_V1_QUALIFYING_REGIMES)} vs {job['qualifying_regimes']}, sizing {gate_sizing} vs {job['sizing']})")
    strategy = {
        "strategy_id": STRATEGY_ID, "strategy_version": job["strategy_version"], "model_family": "APEX_ENSEMBLE",
        "model": {"momentum": job["momentum"], "mean_reversion": job["mean_reversion"], "combination": "precision-weighted EnsembleModel"},
        "universe": job["universe"], "qualifying_regimes": job["qualifying_regimes"], "regime_method": {"name": "threshold_regime", "return_window": 20, "vol_window": 20},
        "sizing": {"function": "volatility_target_sizing", **job["sizing"]}, "cost_bps": job["cost_bps"], "gate_by_regime": True,
        "cadence": "daily", "lookback_years": lookback, "run_signal_to_order_kwargs": job["run_signal_to_order_kwargs"],
    }
    return {"strategy": strategy, "code_fingerprint": {f: _file_hash(root, f) for f in CODE_FINGERPRINT_FILES}, "feature_set": to_plain(V1_FEATURE_SET)}


def build_v1_research_provenance(root: Path = ROOT) -> dict[str, Any]:
    """Where V1 came from. Recorded WITH the registration but deliberately not part of the artifact hash: the research log grows every
    phase, and appending to it does not change V1."""
    return {"files": {f: _file_hash(root, f) for f in PROVENANCE_FILES},
            "anchor_commit": (re.search(r"Anchor commit:\*\*\s*`([0-9a-f]{40})`", (root / "research/version_history.md").read_text()) or [None, None])[1],
            "spec": "research/prospective_v1_spec.md"}


def v1_config_sections(definition: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The seven configuration sections for the V1 baseline, from the frozen definition and the repository's real defaults."""
    return {
        "strategy": dict(definition["strategy"]),
        "portfolio_risk": {"risk_limits": to_plain(RiskLimits())},
        "execution_simulation": {"execution": to_plain(ExecutionConfig()), "entry": to_plain(EntryConfig()), "exit": to_plain(ExitConfig())},
        "data": {"provider": "yfinance", "bar_frequency": "1d", "lookback_years": definition["strategy"]["lookback_years"], "corporate_actions": "provider-adjusted"},
        "research": {"multiple_testing": "BONFERRONI", "oos_lock_required": True, "promotion": "explicit human approval"},
        "reporting": {"categories": ["ACTIVE_PAPER", "SHADOW", "HISTORICAL_RESEARCH", "RESEARCH_EXPERIMENT"], "daily_report": "apex.ops.daily_summary"},
        "system": {"system_version": SYSTEM_VERSION, "session_schema_version": 1},
    }


@dataclass(frozen=True)
class BaselineRegistration:
    event: ApprovalEvent
    config: ConfigVersion
    artifact_hash: str
    repo_state: RepoState
    already_registered: bool


def register_v1_baseline(ctx: GovernanceContext, configs: ConfigRegistry, approver: str, reason: str = "explicit registration of the frozen APEX-V1 baseline",
                         root: Path = ROOT) -> BaselineRegistration:
    """One-time, idempotent bootstrap. Requires a named human approver and (by default) a clean working tree; an already-registered
    identical baseline is returned unchanged, a DIFFERENT active baseline is refused."""
    definition = build_v1_frozen_definition(root)
    artifact_hash = ctx.artifacts.save_config(definition)  # content-addressed; verifiable; a rollback target
    st = ctx.repo_state_provider()
    active = ctx.versions.active_version(STRATEGY_ID)
    if active is not None:
        if active.artifact_hash != artifact_hash:
            raise BaselineError("APEX-V1 is already FROZEN_ACTIVE with a DIFFERENT frozen definition; the repository's V1 files have changed since registration. "
                                "A changed V1 is APEX-V2 and must go through research and promotion, not re-registration.")
        m = ctx.manifests.load_active(STRATEGY_ID)
        hist = ctx.manifests.history(STRATEGY_ID)
        ev = ApprovalEvent(**{k: v for k, v in hist[0].approval.items() if k in ApprovalEvent.__dataclass_fields__})
        return BaselineRegistration(ev, configs.get(m.configuration_version), artifact_hash, st, True)
    cfg = configs.register(V1_CONFIG_VERSION, v1_config_sections(definition), "APEX-V1 frozen baseline configuration (extracted from the repository)")
    ds = DatasetDefinition(
        dataset_id=V1_DATASET_ID, asset_universe=tuple(definition["strategy"]["universe"]), start_date=str((ctx.clock() - pd.DateOffset(years=definition["strategy"]["lookback_years"])).date()),
        end_date=str(ctx.clock().date()), bar_frequency="1d", corporate_action_policy="provider-adjusted (yfinance)", missing_data_policy="reject on integrity failure (apex.data.validation)",
        feature_version=V1_FEATURE_SET.feature_set_version, label_version="FWD_RETURN", data_provider="yfinance", data_timestamp=ctx.clock().isoformat(),
        universe_defined_at="2026-08-10", universe_point_in_time=False,
    )
    ctx.datasets.register(ds)
    ctx.features.register(V1_FEATURE_SET, active_baseline=True)
    provenance = {"code_version": st.git_commit, "working_tree_clean": st.working_tree_clean, "uncommitted_file_hash": st.uncommitted_file_hash,
                  "research_provenance": build_v1_research_provenance(root), "code_fingerprint_hash": hash_of(definition["code_fingerprint"]),
                  "config_hash": cfg.config_hash, "note": "V1 refits daily; the artifact is its content-addressed frozen definition, not fitted parameters"}
    event = bootstrap_baseline(ctx, STRATEGY_ID, definition["strategy"]["strategy_version"], V1_MODEL_VERSION, V1_FEATURE_SET.feature_set_version, V1_DATASET_ID,
                               cfg.config_version, definition, approver, reason, provenance=provenance)
    return BaselineRegistration(event, cfg, artifact_hash, st, False)


__all__ = ["register_v1_baseline", "build_v1_frozen_definition", "build_v1_research_provenance", "extract_v1_from_daily_job", "v1_config_sections", "BaselineError", "IntegrityError"]
