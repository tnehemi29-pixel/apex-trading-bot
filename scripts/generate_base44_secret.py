"""One-time (or --force) generator for the APEX -> Base44 webhook secret.

This credential authenticates outbound portfolio-data POSTs from APEX to the
user's own Base44 site. It is NOT a brokerage credential and grants no
trading permission -- it only lets Base44 verify that a webhook request
genuinely came from this APEX instance.

The generated value is written directly to .env and is never printed,
logged, or returned to the caller. Refuses to overwrite an existing key
unless --force is passed, since overwriting silently would break whatever
is already pasted into Base44's UI.
"""

import secrets
import sys
from pathlib import Path

APEX_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = APEX_ROOT / ".env"
KEY_NAME = "BASE44_WEBHOOK_API_KEY"


def _read_env_lines() -> list[str]:
    if not ENV_PATH.exists():
        return []
    return ENV_PATH.read_text(encoding="utf-8").splitlines()


def main():
    force = "--force" in sys.argv[1:]
    lines = _read_env_lines()

    already_set = any(line.strip().startswith(f"{KEY_NAME}=") and line.split("=", 1)[1].strip() for line in lines)
    if already_set and not force:
        print(f"{KEY_NAME} is already set in .env -- refusing to overwrite without --force.")
        print("(Overwriting would invalidate whatever secret is already pasted into Base44's UI.)")
        sys.exit(1)

    new_secret = secrets.token_urlsafe(36)  # 48 chars, ~288 bits of entropy -- meets Base44's 48+ char requirement

    new_lines = []
    replaced = False
    for line in lines:
        if line.strip().startswith(f"{KEY_NAME}="):
            new_lines.append(f"{KEY_NAME}={new_secret}")
            replaced = True
        else:
            new_lines.append(line)
    if not replaced:
        if new_lines and new_lines[-1].strip():
            new_lines.append("")
        new_lines.append(f"{KEY_NAME}={new_secret}")

    ENV_PATH.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    print(f"{KEY_NAME} generated and written to {ENV_PATH}")
    print("Value is NOT printed here. To copy it into Base44's UI, open .env yourself in a text editor:")
    print(f"  {ENV_PATH}")


if __name__ == "__main__":
    main()
