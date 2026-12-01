"""An array library other than NumPy, for testing that Parcels computes in the library of the field data.

``DispatchingArray`` wraps a NumPy array and implements NumPy's dispatch protocols (``__array_function__``,
``__array_ufunc__`` and ``like=``), computing with NumPy underneath. Like the arrays of a GPU library it refuses to be
converted to NumPy implicitly and refuses to be combined with NumPy arrays in a NumPy function, so Parcels fails on it
wherever it would convert particle or field data to NumPy, or mix in a NumPy array that it should have created in the
library of the particle data. Converting NumPy values into it with ``np.asarray(values, like=...)``, indexing it with
NumPy index arrays, and combining it with NumPy scalars and 0-d arrays are allowed, as CuPy allows them.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.lib.mixins import NDArrayOperatorsMixin

# NumPy functions that take ``like=`` and so create arrays of the library of ``like`` from NumPy or Python values
_CREATION_FUNCTIONS = {
    np.array,
    np.asarray,
    np.asanyarray,
    np.ascontiguousarray,
    np.zeros,
    np.ones,
    np.empty,
    np.full,
    np.arange,
    np.identity,
    np.eye,
}


def _unwrap(value: Any) -> Any:
    if isinstance(value, DispatchingArray):
        return value.array
    if isinstance(value, list):
        return [_unwrap(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_unwrap(item) for item in value)
    if isinstance(value, dict):
        return {key: _unwrap(item) for key, item in value.items()}
    return value


def _numpy_array_with_elements_in(value: Any) -> np.ndarray | None:
    if isinstance(value, np.ndarray) and value.ndim > 0:
        return value
    if isinstance(value, (list, tuple)):
        items = value
    elif isinstance(value, dict):
        items = list(value.values())
    else:
        return None
    for item in items:
        found = _numpy_array_with_elements_in(item)
        if found is not None:
            return found
    return None


def _refuse_numpy_operands(name: str, operands: Any) -> None:
    found = _numpy_array_with_elements_in(operands)
    if found is not None:
        raise TypeError(f"{name}: a DispatchingArray cannot be combined with a NumPy array (shape {found.shape}).")


def _wrap(value: Any, array_type: type) -> Any:
    if isinstance(value, np.ndarray):
        return array_type(value)
    if isinstance(value, tuple):
        return tuple(_wrap(item, array_type) for item in value)
    if isinstance(value, list):
        return [_wrap(item, array_type) for item in value]
    return value


class DispatchingArray(NDArrayOperatorsMixin):
    def __init__(self, array: Any) -> None:
        self.array = np.asarray(array)

    # --- dispatch ---

    def __array_function__(self, func, types, args, kwargs):
        # NumPy arrays are refused only as array operands (``types`` lists the types of those), not as other arguments
        # such as axes, and not where ``like=`` asks for values to be converted
        if func not in _CREATION_FUNCTIONS and np.ndarray in types:
            _refuse_numpy_operands(func.__name__, (args, kwargs))
        return _wrap(func(*_unwrap(args), **_unwrap(kwargs)), type(self))

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        _refuse_numpy_operands(ufunc.__name__, inputs)
        out = kwargs.get("out")
        result = getattr(ufunc, method)(*_unwrap(inputs), **_unwrap(kwargs))
        if out is not None:
            return out[0] if len(out) == 1 else out
        return _wrap(result, type(self))

    def __array__(self, dtype=None, copy=None):
        raise TypeError("A DispatchingArray cannot be converted to a NumPy array implicitly; use np.from_dlpack.")

    def __dlpack__(self, **kwargs):
        return self.array.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self.array.__dlpack_device__()

    # --- array attributes and methods ---

    @property
    def shape(self) -> tuple[int, ...]:
        return self.array.shape

    @property
    def dtype(self) -> np.dtype:
        return self.array.dtype

    @property
    def ndim(self) -> int:
        return self.array.ndim

    @property
    def size(self) -> int:
        return self.array.size

    # xarray recognises duck arrays through a runtime protocol, which looks attributes up statically, so these cannot
    # come from __getattr__
    @property
    def real(self) -> DispatchingArray:
        return type(self)(self.array.real)

    @property
    def imag(self) -> DispatchingArray:
        return type(self)(self.array.imag)

    def __getattr__(self, name: str) -> Any:
        # The protocols of the wrapped NumPy array (``__array_namespace__``, ...) are not this array's protocols
        if name.startswith("__"):
            raise AttributeError(name)
        attribute = getattr(self.array, name)
        if callable(attribute):
            return lambda *args, **kwargs: _wrap(attribute(*_unwrap(args), **_unwrap(kwargs)), type(self))
        return _wrap(attribute, type(self))

    def __getitem__(self, key):
        return _wrap(self.array[_unwrap(key)], type(self))

    def __setitem__(self, key, value) -> None:
        self.array[_unwrap(key)] = _unwrap(value)

    def __len__(self) -> int:
        return len(self.array)

    def __iter__(self):
        return (_wrap(item, type(self)) for item in self.array)

    def __bool__(self) -> bool:
        return bool(self.array)

    def __int__(self) -> int:
        return int(self.array)

    def __float__(self) -> float:
        return float(self.array)

    def __index__(self) -> int:
        return self.array.__index__()

    def __repr__(self) -> str:
        return f"DispatchingArray({self.array!r})"


def with_field_data_as_dispatching_arrays(ds, field_names):
    """``ds`` with the data of the variables ``field_names`` held in DispatchingArrays."""
    for name in field_names:
        ds[name] = ds[name].copy(data=DispatchingArray(ds[name].values))
    return ds
