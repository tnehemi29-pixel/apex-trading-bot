"""Documentation completeness (Phase 10 sections 36-37): the required topics, the paper-only statement, and a runbook procedure for every named situation."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATEMENT = "APEX is a research and paper-trading system. It does not execute live brokerage orders."


def test_the_paper_only_statement_is_in_every_operator_document():
    for rel in ("research/apex_operations.md", "README.md"):
        assert STATEMENT in (ROOT / rel).read_text(), rel


def test_the_operations_guide_covers_every_required_topic():
    doc = (ROOT / "research/apex_operations.md").read_text().lower()
    for topic in ("architecture", "startup safety gate", "session lifecycle", "risk controls", "model governance", "research workflow", "recovery", "daily close", "base44",
                  "troubleshooting", "limitations", "configuration", "official entry point", "evidence", "release", "security", "options_research = unavailable"):
        assert topic in doc, topic


def test_the_runbook_has_a_procedure_for_every_required_situation():
    rb = (ROOT / "research/apex_runbook.md").read_text()
    for h in ("## Normal startup", "## Normal shutdown", "## Data outage", "## Manifest failure", "## Accounting mismatch", "## Research failure"):
        assert h in rb, h
    assert rb.count("Check") + rb.count("Verify") >= 6  # each procedure names how to confirm it worked


def test_documented_commands_exist_in_the_cli():
    from apex.ops.cli import build_parser
    p = build_parser()
    for argv in (["paper", "run", "--simulated"], ["paper", "startup-check"], ["paper", "soak", "--sessions", "2"], ["paper", "evidence", "S"], ["research", "options-status"],
                 ["governance", "release-check"], ["governance", "release-verify", "v"], ["paper", "run", "--resume-halt", "a", "b"]):
        assert p.parse_args(argv)
    for script in ("apex_paper", "apex_research", "apex_governance", "apex_diagnose"):
        assert (ROOT / "scripts" / f"{script}.py").exists()
