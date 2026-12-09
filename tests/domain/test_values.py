"""Contract tests for immutable structured values (synthetic data only)."""

import pytest

from src.domain import FrozenMap, freeze_value


def test_scalars_keep_their_exact_types():
    for value in (None, True, False, 0, 1, -3, 0.0, 2.5, "", "text"):
        frozen = freeze_value(value)
        assert frozen == value
        assert type(frozen) is type(value)


def test_false_zero_and_empty_collections_are_ordinary_values():
    frozen = freeze_value({"flag": False, "count": 0, "text": "", "items": [], "form": {}})
    assert frozen["flag"] is False
    assert frozen["count"] == 0 and type(frozen["count"]) is int
    assert frozen["text"] == ""
    assert frozen["items"] == ()
    assert frozen["form"] == FrozenMap()


def test_null_is_preserved_inside_structures():
    frozen = freeze_value({"middle_name": None, "aliases": [None]})
    assert frozen["middle_name"] is None
    assert frozen["aliases"] == (None,)


def test_booleans_and_numbers_stay_distinct_types():
    frozen = freeze_value([True, 1, 1.0, "1"])
    assert [type(item) for item in frozen] == [bool, int, float, str]


def test_lists_become_tuples_and_mappings_become_frozen_maps():
    frozen = freeze_value({"a": [1, [2, {"b": 3}]]})
    assert isinstance(frozen, FrozenMap)
    assert frozen["a"] == (1, (2, FrozenMap({"b": 3})))
    assert isinstance(frozen["a"], tuple)


def test_ordering_of_collections_is_preserved():
    assert freeze_value(["b", "a", "c"]) == ("b", "a", "c")
    assert list(freeze_value({"z": 1, "a": 2})) == ["z", "a"]


def test_later_changes_to_the_input_do_not_reach_the_frozen_value():
    source = {"names": ["Ana"], "nested": {"count": 1}}
    frozen = freeze_value(source)
    source["names"].append("Luis")
    source["nested"]["count"] = 99
    source["extra"] = True
    assert frozen == freeze_value({"names": ["Ana"], "nested": {"count": 1}})


def test_frozen_map_rejects_mutation():
    frozen = freeze_value({"a": 1})
    with pytest.raises(TypeError):
        frozen["a"] = 2  # type: ignore[index]
    with pytest.raises(TypeError):
        del frozen["a"]  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        frozen._data = {}  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        frozen.extra = 1  # type: ignore[attr-defined]


def test_frozen_values_are_hashable():
    first = freeze_value({"a": [1, {"b": "x"}]})
    second = freeze_value({"a": [1, {"b": "x"}]})
    assert hash(first) == hash(second)
    assert len({first, second}) == 1


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_are_rejected(bad):
    with pytest.raises(ValueError):
        freeze_value(bad)
    with pytest.raises(ValueError):
        freeze_value({"nested": [bad]})


@pytest.mark.parametrize(
    "bad", [b"bytes", {1, 2}, frozenset({1}), object(), 1 + 2j, lambda: None, range(3)]
)
def test_unsupported_types_are_rejected(bad):
    with pytest.raises(TypeError):
        freeze_value(bad)
    with pytest.raises(TypeError):
        freeze_value({"nested": [bad]})


def test_subclasses_of_supported_scalars_are_rejected():
    from src.domain import InformationStatus

    class Label(str):
        pass

    for bad in (Label("x"), InformationStatus.UNKNOWN):
        with pytest.raises(TypeError):
            freeze_value(bad)


def test_non_string_keys_are_rejected():
    with pytest.raises(TypeError):
        freeze_value({1: "a"})


def test_self_referencing_containers_are_rejected():
    loop: list = []
    loop.append(loop)
    with pytest.raises(ValueError):
        freeze_value(loop)
    mapping: dict = {}
    mapping["self"] = mapping
    with pytest.raises(ValueError):
        freeze_value(mapping)


def test_shared_but_acyclic_substructures_are_accepted():
    shared = [1, 2]
    assert freeze_value({"a": shared, "b": shared}) == freeze_value({"a": [1, 2], "b": [1, 2]})


def test_error_messages_name_the_offending_path():
    with pytest.raises(TypeError, match=r"form\['items'\]\[1\]"):
        freeze_value({"items": [1, object()]}, "form")
