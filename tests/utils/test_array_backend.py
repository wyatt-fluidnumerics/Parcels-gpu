"""Tests for the helpers that let Parcels run on arrays of libraries other than NumPy, and for the stand-in library
``DispatchingArray`` (tests/dispatching_array.py) that the tests of Parcels on such libraries use.
"""

import numpy as np
import pytest

from parcels._core.utils.array_backend import (
    ArrayCreationLike,
    ComputeArrays,
    array_namespace,
    to_numpy,
)
from tests.dispatching_array import DispatchingArray


# ------------------------------------------------------------------------------------------------
# The stand-in library
# ------------------------------------------------------------------------------------------------
def test_dispatching_array_refuses_implicit_conversion_to_numpy():
    with pytest.raises(TypeError, match="implicitly"):
        np.asarray(DispatchingArray(np.zeros(3)))


def test_dispatching_array_refuses_numpy_array_operands():
    with pytest.raises(TypeError, match="cannot be combined with a NumPy array"):
        np.searchsorted(np.arange(3.0), DispatchingArray(np.zeros(2)))
    with pytest.raises(TypeError, match="cannot be combined with a NumPy array"):
        DispatchingArray(np.zeros(3)) + np.ones(3)


def test_dispatching_array_computes_with_numpy_scalars_and_like():
    array = DispatchingArray(np.arange(3.0))
    np.testing.assert_array_equal(to_numpy(array * np.float32(2.0) + 1), [1.0, 3.0, 5.0])
    assert isinstance(np.asarray([1.0, 2.0], like=array), DispatchingArray)


# ------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------
def test_array_namespace_is_numpy_without_arrays_of_other_libraries():
    assert array_namespace(np.zeros(3), 1.0, np.float32(2.0), None) is np


def test_array_namespace_creates_arrays_in_the_library_of_the_array():
    xp = array_namespace(np.zeros(2), DispatchingArray(np.zeros(2)))
    assert isinstance(xp, ArrayCreationLike)
    created = {
        "asarray": xp.asarray(np.arange(3), dtype=np.float32),
        "zeros": xp.zeros((2, 3), dtype=bool),
        "empty": xp.empty(4, dtype=np.int32),
        "full": xp.full(3, -1, dtype=np.int32),
        "ones": xp.ones((1, 2)),
        "arange": xp.arange(5, dtype=np.int64),
        "stack": xp.stack([DispatchingArray(np.ones(2)), np.zeros(2)]),
    }
    for name, array in created.items():
        assert isinstance(array, DispatchingArray), name
    np.testing.assert_array_equal(to_numpy(created["full"]), [-1, -1, -1])
    assert created["full"].dtype == np.int32
    np.testing.assert_array_equal(to_numpy(created["stack"]), [[1.0, 1.0], [0.0, 0.0]])


def test_array_namespace_refuses_arrays_of_two_other_libraries():
    class OtherDispatchingArray(DispatchingArray):
        pass

    with pytest.raises(TypeError, match="different libraries"):
        array_namespace(DispatchingArray(np.zeros(2)), OtherDispatchingArray(np.zeros(2)))


def test_compute_arrays_are_read_once_and_held_in_the_library_set():
    names_read = []

    def read_numpy_values(name):
        names_read.append(name)
        return np.arange(3.0)

    compute_arrays = ComputeArrays(read_numpy_values)
    assert type(compute_arrays["lon"]) is np.ndarray
    compute_arrays.hold_in_library_of(DispatchingArray(np.zeros(1)))
    first = compute_arrays["lon"]
    second = compute_arrays["lon"]
    assert isinstance(first, DispatchingArray)
    assert first is second
    assert names_read == ["lon", "lon"]


def test_compute_arrays_keep_added_arrays_when_the_library_changes():
    def read_numpy_values(name):
        raise KeyError(name)

    compute_arrays = ComputeArrays(read_numpy_values)
    compute_arrays.add("spatial_hash_keys", np.arange(4))
    compute_arrays.hold_in_library_of(DispatchingArray(np.zeros(1)))
    keys = compute_arrays["spatial_hash_keys"]
    assert isinstance(keys, DispatchingArray)
    np.testing.assert_array_equal(to_numpy(keys), np.arange(4))


def test_to_numpy_copies_arrays_of_other_libraries():
    values = to_numpy(DispatchingArray(np.arange(4.0)))
    assert type(values) is np.ndarray
    np.testing.assert_array_equal(values, np.arange(4.0))
