"""Secret handling for diagnostics, status output and logs (Phase 9, sections 34-35).

Nothing in `apex.ops` may print or persist a secret VALUE. Secrets are reported only as
CONFIGURED / MISSING / INVALID. `redact()` scrubs (a) values under secret-looking keys,
(b) any string that contains the value of a secret-looking environment variable, and
(c) credentials / token query parameters embedded in URLs. It is applied to every audit and
health record before it is written.
"""

from __future__ import annotations

import os
import re
from typing import Any, Callable, Mapping

SECRET_KEY_PATTERN = re.compile(r"(api[_-]?key|secret|token|password|passwd|credential|webhook[_-]?url|authorization|bearer|private[_-]?key)", re.I)
_URL_CREDENTIALS = re.compile(r"(https?://)[^/\s:@]+:[^/\s@]+@")
_URL_TOKEN_PARAMS = re.compile(r"([?&](?:api[_-]?key|token|access[_-]?token|key|secret|sig|signature|auth)=)[^&\s]+", re.I)
_BEARER = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}")
REDACTED = "[REDACTED]"
CONFIGURED, MISSING, INVALID = "CONFIGURED", "MISSING", "INVALID"


def secret_env_values(env: Mapping[str, str] | None = None) -> set[str]:
    env = os.environ if env is None else env
    return {v for k, v in env.items() if v and len(v) >= 6 and SECRET_KEY_PATTERN.search(k)}


def secret_status(name: str, env: Mapping[str, str] | None = None, validator: Callable[[str], bool] | None = None) -> str:
    """CONFIGURED | MISSING | INVALID -- never the value."""
    env = os.environ if env is None else env
    value = env.get(name)
    if value is None or value.strip() == "":
        return MISSING
    if validator is not None and not validator(value):
        return INVALID
    return CONFIGURED


def scrub_string(text: str, secrets: set[str]) -> str:
    for s in sorted(secrets, key=len, reverse=True):
        text = text.replace(s, REDACTED)
    text = _URL_CREDENTIALS.sub(r"\1" + REDACTED + "@", text)
    text = _URL_TOKEN_PARAMS.sub(r"\1" + REDACTED, text)
    return _BEARER.sub(lambda m: f"{m.group(1)} {REDACTED}", text)


def redact(obj: Any, env: Mapping[str, str] | None = None, _secrets: set[str] | None = None) -> Any:
    secrets = secret_env_values(env) if _secrets is None else _secrets
    if isinstance(obj, str):
        return scrub_string(obj, secrets)
    if isinstance(obj, Mapping):
        return {str(k): (REDACTED if SECRET_KEY_PATTERN.search(str(k)) and isinstance(v, (str, bytes)) and str(v) not in (CONFIGURED, MISSING, INVALID)
                         else redact(v, env, secrets)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact(v, env, secrets) for v in obj]
    return obj
