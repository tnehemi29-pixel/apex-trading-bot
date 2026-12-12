"""apex-diagnose: see apex/ops/cli.py. Usage: .venv-mac/bin/python scripts/apex_diagnose.py [--root DIR] [--json] """
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from apex.ops.cli import main_for_group

if __name__ == "__main__":
    sys.exit(main_for_group("diagnose", sys.argv[1:]))
