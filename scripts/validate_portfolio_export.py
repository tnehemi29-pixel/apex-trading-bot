"""Standalone validator for exports/daily_portfolio.json (or any portfolio
export file passed as an argument). Run manually, in CI, or ad hoc before
trusting an export file. Exits non-zero on any validation error.

Usage:
    python scripts/validate_portfolio_export.py [path/to/export.json]
"""

import json
import sys
from pathlib import Path

APEX_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APEX_ROOT))

from apex.execution.portfolio_export_validation import validate_export

DEFAULT_EXPORT_PATH = APEX_ROOT / "exports" / "daily_portfolio.json"


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_EXPORT_PATH
    if not path.exists():
        print(f"FAIL: export file not found: {path}")
        sys.exit(1)

    payload = json.loads(path.read_text(encoding="utf-8"))
    result = validate_export(payload)

    for w in result.warnings:
        print(f"WARNING: {w}")
    for e in result.errors:
        print(f"ERROR: {e}")

    if result.valid:
        print(f"VALID: {path} passed all checks ({len(result.warnings)} warning(s))")
        sys.exit(0)
    else:
        print(f"INVALID: {path} failed validation ({len(result.errors)} error(s)) -- DO NOT PUBLISH")
        sys.exit(1)


if __name__ == "__main__":
    main()
