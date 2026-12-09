"""Immutable JSON-compatible structured values.

A structured value is ``None``, ``bool``, ``int``, a finite ``float``, ``str``,
a ``tuple`` of structured values, or a :class:`FrozenMap` with ``str`` keys.
:func:`freeze_value` converts mutable JSON-like input (``list``, ``dict``) into
this representation with a defensive deep copy, and rejects everything else.

Missing information is never expressed through value truthiness: ``False``,
``0``, ``""``, ``()`` and an empty :class:`FrozenMap` are ordinary values. Use
``InformationStatus`` for missing information.

Stored types are preserved (``True`` stays a ``bool``, ``1`` stays an ``int``).
Equality between values follows Python semantics, so ``True == 1``; callers must
not read value equality as semantic agreement.
"""

import math
from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import Any, Union

StructuredValue = Union[None, bool, int, float, str, tuple["StructuredValue", ...], "FrozenMap"]


class FrozenMap(Mapping[str, StructuredValue]):
    """Immutable, hashable mapping with ``str`` keys and structured values."""

    __slots__ = ("_data", "_hash")

    def __init__(self, data: Mapping[str, Any] | None = None) -> None:
        source: Mapping[str, Any] = {} if data is None else data
        if not isinstance(source, Mapping):
            raise TypeError(f"FrozenMap requires a mapping, got {type(source).__name__}")
        frozen = freeze_value(source)
        assert isinstance(frozen, FrozenMap)
        object.__setattr__(self, "_data", frozen._data)
        object.__setattr__(self, "_hash", frozen._hash)

    @classmethod
    def _from_frozen(cls, data: Mapping[str, StructuredValue]) -> "FrozenMap":
        """Build from already-frozen values, copying ``data`` into private storage.

        The copy is owned by the instance and reachable only through a read-only
        proxy, so neither the caller's mapping nor ``_data`` can change it.
        """
        private = dict(data)
        instance = object.__new__(cls)
        object.__setattr__(instance, "_data", MappingProxyType(private))
        object.__setattr__(instance, "_hash", hash(frozenset(private.items())))
        return instance

    def __getitem__(self, key: str) -> StructuredValue:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __hash__(self) -> int:
        return self._hash

    def __repr__(self) -> str:
        return f"FrozenMap({dict(self._data)!r})"

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("FrozenMap is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("FrozenMap is immutable")

    def __copy__(self) -> "FrozenMap":
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> "FrozenMap":
        return self

    def __reduce__(self) -> tuple[Any, ...]:
        return (FrozenMap, (dict(self._data),))


def freeze_value(value: Any, name: str = "value") -> StructuredValue:
    """Return the immutable structured form of ``value``.

    Lists and tuples become tuples, mappings become :class:`FrozenMap`, and
    everything is copied, so later changes to the input cannot reach the result.

    Raises:
        TypeError: for unsupported types, including ``bytes``, ``set``, ``str``
            or ``int`` subclasses, and mappings with non-``str`` keys.
        ValueError: for non-finite floats and self-referencing containers.
    """
    try:
        return _freeze(value, name, set())
    except RecursionError:
        raise ValueError(f"{name} is nested too deeply") from None


def _freeze(value: Any, path: str, active: set[int]) -> StructuredValue:
    kind = type(value)
    if value is None or kind in (bool, int, str):
        return value
    if kind is float:
        if not math.isfinite(value):
            raise ValueError(f"{path} must be a finite number, got {value!r}")
        return value
    if isinstance(value, FrozenMap):
        return value
    if isinstance(value, (list, tuple, Mapping)):
        marker = id(value)
        if marker in active:
            raise ValueError(f"{path} contains a self-referencing container")
        active.add(marker)
        try:
            if isinstance(value, Mapping):
                items: dict[str, StructuredValue] = {}
                for key, item in value.items():
                    if type(key) is not str:
                        raise TypeError(
                            f"{path} keys must be str, got {type(key).__name__}"
                        )
                    items[key] = _freeze(item, f"{path}[{key!r}]", active)
                return FrozenMap._from_frozen(items)
            return tuple(
                _freeze(item, f"{path}[{index}]", active) for index, item in enumerate(value)
            )
        finally:
            active.discard(marker)
    raise TypeError(f"{path} has unsupported type {kind.__name__}")
