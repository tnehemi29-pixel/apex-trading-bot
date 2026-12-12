"""Repository-state metadata (Phase 9, section 6): git commit, whether the working tree is clean,
and a hash of the uncommitted content. A dirty tree is never silently treated as reproducible, and
activating an active paper version requires a clean tree by default. If git cannot be queried the
state is UNKNOWN and NOT clean (fail closed).
"""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

CLEAN_HASH = "0" * 64
UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class RepoState:
    git_commit: str
    working_tree_clean: bool
    uncommitted_file_hash: str  # CLEAN_HASH when clean; sha256 over (status lines + content of each changed/untracked file) when dirty
    dirty_file_count: int = 0
    note: str = ""


GitRunner = Callable[[list[str], Path], str]


def _run_git(args: list[str], cwd: Path) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True, stderr=subprocess.DEVNULL)


def get_repo_state(root: Path | None = None, runner: GitRunner = _run_git) -> RepoState:
    root = root or Path(__file__).resolve().parents[2]
    try:
        commit = runner(["rev-parse", "HEAD"], root).strip()
        porcelain = runner(["status", "--porcelain", "--untracked-files=all"], root)
    except Exception as exc:
        return RepoState(UNKNOWN, False, UNKNOWN, 0, f"git unavailable: {type(exc).__name__}")
    lines = sorted(l for l in porcelain.splitlines() if l.strip())
    if not lines:
        return RepoState(commit, True, CLEAN_HASH, 0)
    h = hashlib.sha256()
    for line in lines:
        h.update(line.encode())
        path = root / line[3:].split(" -> ")[-1].strip().strip('"')
        try:
            if path.is_file():
                h.update(hashlib.sha256(path.read_bytes()).digest())
        except OSError:
            h.update(b"<unreadable>")
    return RepoState(commit, False, h.hexdigest(), len(lines))


def clean_state(commit: str = "test-commit") -> RepoState:
    """A fixed clean state, for tests and offline harnesses."""
    return RepoState(commit, True, CLEAN_HASH, 0)
