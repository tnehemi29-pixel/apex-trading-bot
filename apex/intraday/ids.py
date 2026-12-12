"""Identifier generation for the paper engine (Phase 9).

Default behaviour is unchanged: random UUID4 strings. The paper runtime installs a DETERMINISTIC
generator for the duration of each cycle (`deterministic_ids`), so that re-executing an interrupted
cycle from the same snapshot with the same inputs yields byte-identical fills, reservations and
positions -- which makes crash recovery idempotent (no duplicate trades or fills, because the
replayed rows have the same keys as the ones a crashed attempt already wrote).
"""

from __future__ import annotations

import contextlib
import hashlib
import uuid
from typing import Callable, Iterator

_generator: Callable[[str], str] | None = None


def new_id(kind: str) -> str:
    """`kind` names what is being identified ('fill', 'reservation', 'position', ...)."""
    if _generator is not None:
        return _generator(kind)
    return str(uuid.uuid4())


@contextlib.contextmanager
def deterministic_ids(namespace: str) -> Iterator[None]:
    """Within the block, ids are sha256(namespace, kind, running counter). Not re-entrant on purpose."""
    global _generator
    if _generator is not None:
        raise RuntimeError("deterministic_ids cannot be nested")
    counter = {"n": 0}

    def gen(kind: str) -> str:
        counter["n"] += 1
        digest = hashlib.sha256(f"{namespace}|{kind}|{counter['n']}".encode()).hexdigest()
        return f"{digest[:8]}-{digest[8:12]}-{digest[12:16]}-{digest[16:20]}-{digest[20:32]}"

    _generator = gen
    try:
        yield
    finally:
        _generator = None
