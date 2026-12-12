"""APEX Phase 12+: quant architecture unification (typed events, target weights, pipeline interfaces, event bus/replay).

Everything under `apex.quant` is ADDITIVE. It wraps the authoritative Phase 1-11 stores and objects (session journal, paper
orders/fills/positions/portfolio CSVs, research events, governance manifests) in a typed, versioned event vocabulary; it does
not replace them, and nothing here is on the ACTIVE_PAPER order-submission path. See `apex/quant/events.py` for the adapters
and `research/intraday_v1_spec.md` (Phase 12 section) for the design rationale.
"""
