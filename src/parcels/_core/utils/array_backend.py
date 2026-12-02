"""Helpers for code that runs on NumPy arrays and on the arrays of other libraries that implement NumPy's dispatch.

NumPy functions hand themselves over to the library of their array arguments (NEP 18), so most of Parcels runs on
such arrays as written. Array *creation* (``np.zeros``, ``np.full``, ``np.arange``, ``np.asarray``) has no array
argument to dispatch on, so code that creates arrays next to particle data asks ``array_namespace`` for the functions
to create them with. For arrays of another library those create arrays in that library through NumPy's ``like=``
argument (NEP 35).

Parcels never asks which library or device an array belongs to. Host-side values that meet particle arrays (grid
coordinates, mesh connectivity, lookup tables) are converted with ``asarray_like`` and kept with ``converted_like``,
so that each is converted once. The only conversion back to NumPy is ``to_numpy``, for writing output.

Dask arrays implement NumPy's dispatch as well, but Parcels uses dask only to load field data, so they are not
treated as an array library here.
"""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType
from typing import Any

import numpy as np
from dask import is_dask_collection


def is_numpy_array(value: Any) -> bool:
    return isinstance(value, np.ndarray)


def is_array(value: Any) -> bool:
    """Whether ``value`` is a NumPy array or an array of a library that implements NumPy's dispatch (NEP 18)."""
    if isinstance(value, np.ndarray):
        return True
    return hasattr(type(value), "__array_function__") and hasattr(value, "shape") and not is_dask_collection(value)


class ArrayCreationLike:
    """Array creation functions that create arrays in the library of the array ``like``, through ``like=`` (NEP 35).

    Has the signatures of the NumPy functions of the same name that Parcels uses.
    """

    def __init__(self, like: Any) -> None:
        self.like = like

    def asarray(self, values: Any, dtype: Any = None) -> Any:
        return np.asarray(values, dtype=dtype, like=self.like)

    def zeros(self, shape: Any, dtype: Any = float) -> Any:
        return np.zeros(shape, dtype=dtype, like=self.like)

    def empty(self, shape: Any, dtype: Any = float) -> Any:
        return np.empty(shape, dtype=dtype, like=self.like)

    def full(self, shape: Any, fill_value: Any, dtype: Any = None) -> Any:
        # NumPy >= 2 forwards a ``device`` argument from ``np.full(..., like=)`` and ``np.ones(..., like=)`` to the other
        # library, which not every library accepts, so these two are built from ``np.empty``.
        out = np.empty(shape, dtype=np.asarray(fill_value).dtype if dtype is None else dtype, like=self.like)
        out[...] = fill_value
        return out

    def ones(self, shape: Any, dtype: Any = float) -> Any:
        return self.full(shape, 1, dtype=dtype)

    def arange(self, *args: Any, dtype: Any = None) -> Any:
        return np.arange(*args, dtype=dtype, like=self.like)

    def stack(self, arrays: Any, axis: int = 0) -> Any:
        return np.stack([self.asarray(array) for array in arrays], axis=axis)


def array_namespace(*values: Any) -> ModuleType | ArrayCreationLike:
    """The functions to create arrays with next to ``values``.

    That is NumPy itself when none of ``values`` is an array of another library, and otherwise an
    ``ArrayCreationLike`` that creates arrays in that library. Values that are not arrays (Python and NumPy scalars,
    ``None``) are ignored. Arrays of two different libraries other than NumPy raise ``TypeError``.
    """
    other_arrays = [value for value in values if is_array(value) and not is_numpy_array(value)]
    if not other_arrays:
        return np
    like = other_arrays[0]
    for array in other_arrays[1:]:
        if type(array) is not type(like):
            raise TypeError(f"Arrays of different libraries cannot be combined: {type(like)} and {type(array)}.")
    return ArrayCreationLike(like)


def asarray_like(values: Any, like: Any) -> Any:
    """``values`` as an array of the library of the array ``like``; NumPy values stay as they are next to NumPy arrays."""
    return array_namespace(like).asarray(values)


def converted_like(copies: list[tuple[type, Any, Any]], like: Any, convert: Callable[[Any], Any]) -> Any:
    """The entry of ``copies`` for the array type and device of ``like``, made with ``convert(like)`` on first use.

    For host-side values that meet particle arrays, so that each is converted once per array library and device.
    ``copies`` is a list kept by the owner of the values. Entries are found by comparing devices, since the device
    objects of some libraries are not hashable.
    """
    array_type, device = type(like), getattr(like, "device", None)
    for copy_type, copy_device, values in copies:
        if copy_type is array_type and copy_device == device:
            return values
    values = convert(like)
    copies.append((array_type, device, values))
    return values


def to_numpy(array: Any) -> np.ndarray:
    """``array`` as a NumPy array, for writing output. Arrays of other libraries are copied to the host through DLPack."""
    if array_namespace(array) is np:
        return np.asarray(array)
    return np.from_dlpack(array, device="cpu")
