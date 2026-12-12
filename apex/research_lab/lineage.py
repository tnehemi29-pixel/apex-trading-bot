"""Research lineage graph (spec sections 30, 31): Original strategy -> experiment
-> candidate -> validation -> shadow -> promotion / rejection, built from the
append-only registries. Nothing is stored twice: the graph is a VIEW, so it can
never disagree with the registries, and old results are referenced, never rewritten.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from apex.research_lab.context import GovernanceContext


@dataclass(frozen=True)
class LineageNode:
    node_id: str
    kind: str  # STRATEGY_VERSION | EXPERIMENT | MODEL_VERSION | RESEARCH_REFERENCE
    label: str
    attrs: dict = field(default_factory=dict)


@dataclass(frozen=True)
class LineageEdge:
    source: str
    target: str
    relation: str  # parent_version | experiment_id | derived_from | supersedes | references | amends | promoted_to


@dataclass
class LineageGraph:
    nodes: dict[str, LineageNode] = field(default_factory=dict)
    edges: list[LineageEdge] = field(default_factory=list)

    def add_node(self, n: LineageNode) -> None:
        self.nodes.setdefault(n.node_id, n)

    def add_edge(self, s: str, t: str, rel: str) -> None:
        e = LineageEdge(s, t, rel)
        if e not in self.edges:
            self.edges.append(e)

    def children(self, node_id: str, relation: str | None = None) -> list[str]:
        return [e.target for e in self.edges if e.source == node_id and (relation is None or e.relation == relation)]

    def parents(self, node_id: str, relation: str | None = None) -> list[str]:
        return [e.source for e in self.edges if e.target == node_id and (relation is None or e.relation == relation)]

    def ancestors(self, node_id: str) -> list[str]:
        seen: list[str] = []
        stack = self.parents(node_id)
        while stack:
            n = stack.pop()
            if n not in seen:
                seen.append(n)
                stack.extend(self.parents(n))
        return seen


def build_lineage(ctx: GovernanceContext) -> LineageGraph:
    g = LineageGraph()
    for e in ctx.experiments.all():
        eid = f"experiment:{e.experiment_id}"
        g.add_node(LineageNode(eid, "EXPERIMENT", e.hypothesis[:80], {"type": e.experiment_type, "status": e.status.value, "decision": e.decision.value if e.decision else None,
                                                                      "preregistration_hash": e.preregistration_hash}))
        if e.supersedes:
            g.add_edge(f"experiment:{e.supersedes}", eid, "amends")
        for ref in e.spec.references:
            g.add_node(LineageNode(f"research:{ref}", "RESEARCH_REFERENCE", ref))
            g.add_edge(f"research:{ref}", eid, "references")
    for v in ctx.versions.all():
        vid = f"model:{v.model_version}"
        g.add_node(LineageNode(vid, "MODEL_VERSION", v.model_version, {"state": v.state.value, "strategy_id": v.strategy_id, "artifact_hash": v.artifact_hash,
                                                                       "history": [(h["to"], h["at"]) for h in v.history]}))
        if v.parent_version:
            g.add_node(LineageNode(f"model:{v.parent_version}", "MODEL_VERSION", v.parent_version))
            g.add_edge(f"model:{v.parent_version}", vid, "parent_version")
        if v.experiment_id:
            g.add_edge(f"experiment:{v.experiment_id}", vid, "experiment_id")
        if v.derived_from:
            g.add_edge(f"model:{v.derived_from}", vid, "derived_from")
        if v.supersedes:
            g.add_edge(vid, f"model:{v.supersedes}", "supersedes")
    for rec in _all_activations(ctx):
        if rec.previous_model_version:
            g.add_edge(f"model:{rec.previous_model_version}", f"model:{rec.manifest.model_version}", "promoted_to" if rec.kind == "PROMOTION" else "rolled_back_to")
    return g


def _all_activations(ctx: GovernanceContext) -> list[Any]:
    ctx.manifests.verify_chain()
    return ctx.manifests._records()


def candidate_lineage(ctx: GovernanceContext, model_version: str) -> dict[str, Any]:
    """Everything needed to inspect one candidate's evolution."""
    v = ctx.versions.get(model_version)
    g = build_lineage(ctx)
    return {
        "model_version": model_version, "parent_version": v.parent_version, "experiment_id": v.experiment_id, "derived_from": v.derived_from, "supersedes": v.supersedes,
        "state": v.state.value, "state_history": v.history, "ancestors": g.ancestors(f"model:{model_version}"),
    }
