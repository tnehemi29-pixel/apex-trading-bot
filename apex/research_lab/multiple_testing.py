"""Multiple-testing control across an experiment family (spec section 15).

The correction method is read from the PREREGISTERED statistical plan
(`StatisticalPlan.multiple_testing_method`); it is never chosen after seeing
results. Bonferroni is the method APEX's earlier research used
(scripts/multi_ticker_bonferroni_retest.py: threshold = alpha / N tests).

Family size `m` = hypotheses preregistered in the family up to and including
this experiment, counting untested, failed and rejected ones -- it depends on
what was REGISTERED, never on what worked. Outstanding hypotheses without a
result count as p = 1.0 in Holm's procedure (the conservative choice).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Correction:
    method: str
    m: int
    alpha: float
    raw_p: float | None
    adjusted_p: float | None
    threshold: float | None  # per-test significance threshold under the method
    significant: bool | None
    note: str = ""


def bonferroni_threshold(alpha: float, m: int) -> float:
    return alpha / max(1, m)


def bonferroni(p: float, alpha: float, m: int) -> Correction:
    adj = min(1.0, p * max(1, m))
    return Correction("BONFERRONI", m, alpha, p, adj, bonferroni_threshold(alpha, m), adj <= alpha)


def holm_adjust(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values, in the input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: (pvals[i], i))
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def holm(own_p: float, other_family_p: list[float], alpha: float, m: int) -> Correction:
    """`other_family_p`: p-values of OTHER experiments in the family that have results.
    The family is padded with p = 1.0 up to size m."""
    pool = [own_p] + list(other_family_p)
    pool += [1.0] * max(0, m - len(pool))
    adj = holm_adjust(pool)[0]
    return Correction("HOLM", max(m, len(pool)), alpha, own_p, adj, None, adj <= alpha)


def correct(method: str, own_p: float | None, alpha: float, m: int, other_family_p: list[float] | None = None) -> Correction:
    if own_p is None:
        return Correction(method, m, alpha, None, None, None, None, "no p-value available")
    if method == "BONFERRONI":
        return bonferroni(own_p, alpha, m)
    if method == "HOLM":
        return holm(own_p, other_family_p or [], alpha, m)
    if method == "NONE":
        return Correction("NONE", m, alpha, own_p, own_p, alpha, own_p <= alpha, "no correction was preregistered")
    raise ValueError(f"unknown multiple-testing method {method!r}")
