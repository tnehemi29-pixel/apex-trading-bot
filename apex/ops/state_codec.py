"""Restricted object-graph codec for engine state snapshots (Phase 9).

Encodes the paper engine's in-memory state (ledger, position registry, signal state,
opportunity state, risk state, order history, duplicate guards ...) to plain JSON and back,
preserving shared references (the ledger is ONE object shared by several engines).

Safety: this is deliberately NOT pickle. Decoding can only instantiate classes whose module
starts with an allowed prefix (`ALLOWED_MODULE_PREFIXES`) and never calls `__init__`, `__reduce__`
or any code from the data; anything else raises `CodecError`. Callables cannot be encoded.
Snapshots are additionally wrapped in a content hash by `apex.ops.session` so corruption or
substitution is detected before decode.
"""

from __future__ import annotations

import dataclasses
import importlib
import math
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

ALLOWED_MODULE_PREFIXES = ("apex.intraday.", "apex.research_lab.manifest", "apex.ops.")


class CodecError(ValueError):
    pass


class _Encoder:
    def __init__(self) -> None:
        self._ids: dict[int, int] = {}
        self._keep: list[Any] = []  # keep encoded objects alive so id() values stay unique during the walk

    def enc(self, o: Any) -> Any:
        if isinstance(o, Enum):  # BEFORE the str check: most APEX enums are `(str, Enum)` and must not decay to plain strings
            return {"__enum__": self._cls_name(type(o)), "v": o.value}
        if o is None or isinstance(o, (bool, str)):
            return o
        if isinstance(o, int) and not isinstance(o, bool):
            return o
        if isinstance(o, float):
            if math.isnan(o):
                return {"__f__": "nan"}
            if math.isinf(o):
                return {"__f__": "inf" if o > 0 else "-inf"}
            return o
        if isinstance(o, np.generic):
            return self.enc(o.item())
        if o is pd.NaT:
            return {"__nat__": True}
        if isinstance(o, pd.Timestamp):
            return {"__ts__": o.isoformat()}
        if isinstance(o, pd.Timedelta):
            return {"__td__": o.value}
        if isinstance(o, Enum):
            return {"__enum__": self._cls_name(type(o)), "v": o.value}
        if isinstance(o, list):
            return [self.enc(x) for x in o]
        if isinstance(o, tuple):
            return {"__tuple__": [self.enc(x) for x in o]}
        if isinstance(o, (set, frozenset)):
            return {"__set__": [self.enc(x) for x in sorted(o, key=repr)], "frozen": isinstance(o, frozenset)}
        if isinstance(o, dict):
            # sorted traversal: object ids are assigned in traversal order, so it must not depend on insertion order (a restored engine
            # has the same state but may have built its dicts/attributes in a different order)
            if all(isinstance(k, str) for k in o):
                return {"__dict__": {k: self.enc(o[k]) for k in sorted(o)}}
            return {"__pairs__": [[self.enc(k), self.enc(v)] for k, v in sorted(o.items(), key=lambda kv: repr(kv[0]))]}
        if callable(o) and not hasattr(o, "__dict__"):
            raise CodecError(f"cannot encode callable {o!r}")
        cls = type(o)
        if not cls.__module__.startswith(ALLOWED_MODULE_PREFIXES):
            raise CodecError(f"class {cls.__module__}.{cls.__name__} is not allowed in a snapshot")
        oid = id(o)
        if oid in self._ids:
            return {"__ref__": self._ids[oid]}
        rid = len(self._ids)
        self._ids[oid] = rid
        self._keep.append(o)
        state = dict(vars(o)) if hasattr(o, "__dict__") else {}
        return {"__obj__": self._cls_name(cls), "id": rid, "state": {k: self.enc(state[k]) for k in sorted(state)}}

    @staticmethod
    def _cls_name(cls: type) -> str:
        return f"{cls.__module__}:{cls.__qualname__}"


class _Decoder:
    def __init__(self) -> None:
        self._objs: dict[int, Any] = {}
        self._restored: set[int] = set()

    def _predeclare(self, o: Any) -> None:
        """First pass: instantiate every encoded object (class whitelist enforced, `__init__` never called)."""
        if isinstance(o, list):
            for x in o:
                self._predeclare(x)
        elif isinstance(o, dict):
            if "__obj__" in o:
                cls = self._resolve(o["__obj__"])
                self._objs.setdefault(o["id"], cls.__new__(cls))  # type: ignore[call-overload]
            for v in o.values():
                self._predeclare(v)

    @staticmethod
    def _resolve(name: str) -> type:
        module, _, qual = name.partition(":")
        if not module.startswith(ALLOWED_MODULE_PREFIXES) and module not in {"builtins"}:
            raise CodecError(f"class {name} is not allowed in a snapshot")
        obj: Any = importlib.import_module(module)
        for part in qual.split("."):
            obj = getattr(obj, part)
        if not isinstance(obj, type):
            raise CodecError(f"{name} is not a class")
        return obj

    def dec(self, o: Any) -> Any:
        if not isinstance(o, (dict, list)):
            return o
        if isinstance(o, list):
            return [self.dec(x) for x in o]
        if "__f__" in o:
            return {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")}[o["__f__"]]
        if "__nat__" in o:
            return pd.NaT
        if "__ts__" in o:
            return pd.Timestamp(o["__ts__"])
        if "__td__" in o:
            return pd.Timedelta(o["__td__"], unit="ns")
        if "__enum__" in o:
            cls = self._resolve(o["__enum__"])
            if not issubclass(cls, Enum):
                raise CodecError("not an enum")
            return cls(o["v"])
        if "__tuple__" in o:
            return tuple(self.dec(x) for x in o["__tuple__"])
        if "__set__" in o:
            items = [self.dec(x) for x in o["__set__"]]
            return frozenset(items) if o.get("frozen") else set(items)
        if "__dict__" in o:
            return {k: self.dec(v) for k, v in o["__dict__"].items()}
        if "__pairs__" in o:
            return {self.dec(k): self.dec(v) for k, v in o["__pairs__"]}
        if "__ref__" in o:
            return self._objs[o["__ref__"]]
        if "__obj__" in o:
            inst = self._objs[o["id"]]  # pre-created by `_predeclare` (a reference may be met before its definition once keys are re-ordered)
            if o["id"] not in self._restored:
                self._restored.add(o["id"])
                inst.__dict__.update({k: self.dec(v) for k, v in o["state"].items()})
            return inst
        raise CodecError(f"unrecognized encoded node: {sorted(o)[:3]}")


def encode(obj: Any) -> Any:
    return _Encoder().enc(obj)


def decode(data: Any) -> Any:
    d = _Decoder()
    d._predeclare(data)
    return d.dec(data)


def roundtrip(obj: Any) -> Any:
    return decode(encode(obj))


def is_dataclass_instance(o: Any) -> bool:
    return dataclasses.is_dataclass(o) and not isinstance(o, type)
