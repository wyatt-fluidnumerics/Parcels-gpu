"""Parcels holds particle data, and its own arrays that meet particle data, in the array library of the field data.

These tests hold field data in arrays of a library other than NumPy, ``DispatchingArray`` (tests/dispatching_array.py),
which computes with NumPy underneath, so they run without a GPU.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest
import xarray as xr

import parcels
from parcels._core.mesh import FlatMesh
from parcels._datasets.structured.circulation_models import datasets as datasets_circulation_models
from parcels._datasets.structured.generated import simple_UV_dataset
from parcels._datasets.structured.generic import datasets as datasets_structured
from parcels._datasets.unstructured.generated import (
    solid_body_rotation_3d_node_centered,
    uniform_translation_node_centered,
)
from parcels._datasets.unstructured.generic import datasets as datasets_unstructured
from tests.dispatching_array import DispatchingArray, with_field_data_as_dispatching_arrays


# ------------------------------------------------------------------------------------------------
# Cases
# ------------------------------------------------------------------------------------------------
@dataclass
class Case:
    """A short simulation: its field data, how to make a FieldSet from it, where to seed particles, and how to run."""

    dataset: Callable[[], xr.Dataset]
    field_names: tuple[str, ...]
    fieldset: Callable[[xr.Dataset], parcels.FieldSet]
    seeds: Callable[[], dict[str, np.ndarray]]
    kernel: Callable
    runtime: np.timedelta64
    dt: np.timedelta64


def _rectilinear_flat_dataset():
    ds = simple_UV_dataset(mesh_str="flat")
    ds["U"].data[:] = 1.0
    ds["V"].data[:] = 0.5
    return ds


def _curvilinear_dataset(grid_type):
    ds = datasets_structured["2d_left_rotated"].copy()
    return ds[[f"U_{grid_type}_grid", f"V_{grid_type}_grid", "grid"]].rename(
        {f"U_{grid_type}_grid": "U", f"V_{grid_type}_grid": "V"}
    )


def _curvilinear_cell_centres():
    ds = datasets_structured["2d_left_rotated"]
    lon, lat = ds.lon.values, ds.lat.values
    centre_lon = 0.25 * (lon[:-1, :-1] + lon[1:, :-1] + lon[:-1, 1:] + lon[1:, 1:])
    centre_lat = 0.25 * (lat[:-1, :-1] + lat[1:, :-1] + lat[:-1, 1:] + lat[1:, 1:])
    return {"x": centre_lon[20:40:2, 8:22:2].ravel(), "y": centre_lat[20:40:2, 8:22:2].ravel()}


def _mom5_bgrid_dataset():
    ds_mom5 = datasets_circulation_models["ds_MOM5"]
    return parcels.convert.mom5_to_sgrid(fields={"U": ds_mom5["u"], "V": ds_mom5["v"], "W": ds_mom5["wt"]})


def _two_time_levels_node_centered_dataset():
    """Uniform translation on a triangular mesh, twice as fast at the second of two time levels one hour apart."""
    ds = uniform_translation_node_centered()
    ds = ds.isel(time=[0, 0]).assign_coords(time=ds.time.values[0] + np.array([0, 3600], dtype="timedelta64[s]"))
    speed_up = xr.DataArray([1.0, 2.0], dims="time")
    for name in ("U", "V"):
        ds[name] = ds[name] * speed_up
    return ds


CASES = {
    "rectilinear": Case(
        _rectilinear_flat_dataset,
        ("U", "V"),
        lambda ds: parcels.FieldSet.from_sgrid_conventions(ds, mesh=FlatMesh()),
        lambda: {"x": np.linspace(0.5, 2.0, 20), "y": np.linspace(0.5, 9.0, 20), "z": np.zeros(20)},
        parcels.kernels.AdvectionRK2,
        np.timedelta64(600, "s"),
        np.timedelta64(60, "s"),
    ),
    "curvilinear_A_grid": Case(
        lambda: _curvilinear_dataset("A"),
        ("U", "V"),
        parcels.FieldSet.from_sgrid_conventions,
        _curvilinear_cell_centres,
        parcels.kernels.AdvectionRK2,
        np.timedelta64(5, "s"),
        np.timedelta64(1, "s"),
    ),
    "curvilinear_C_grid": Case(
        lambda: _curvilinear_dataset("C"),
        ("U", "V"),
        parcels.FieldSet.from_sgrid_conventions,
        _curvilinear_cell_centres,
        parcels.kernels.AdvectionRK2,
        np.timedelta64(5, "s"),
        np.timedelta64(1, "s"),
    ),
    "bgrid_MOM5": Case(
        _mom5_bgrid_dataset,
        ("U", "V", "W"),
        parcels.FieldSet.from_sgrid_conventions,
        lambda: {"x": np.array([-98.0, -97.0]), "y": np.array([-62.0, -61.0]), "z": np.array([15.0, 40.0])},
        parcels.kernels.AdvectionRK2_3D,
        np.timedelta64(12, "h"),
        np.timedelta64(1, "h"),
    ),
    "unstructured_node_two_time_levels": Case(
        _two_time_levels_node_centered_dataset,
        ("U", "V", "W"),
        parcels.FieldSet.from_ugrid_conventions,
        lambda: {"x": np.full(10, 3.0), "y": np.linspace(2.0, 6.0, 10)},
        parcels.kernels.AdvectionRK2,
        np.timedelta64(3600, "s"),
        np.timedelta64(300, "s"),
    ),
    "unstructured_node_3D": Case(
        solid_body_rotation_3d_node_centered,
        ("U", "V", "W"),
        parcels.FieldSet.from_ugrid_conventions,
        lambda: {"x": np.linspace(-2.0, 2.0, 10), "y": np.linspace(-2.0, 2.0, 10), "z": np.full(10, 20.0)},
        parcels.kernels.AdvectionRK2_3D,
        np.timedelta64(600, "s"),
        np.timedelta64(60, "s"),
    ),
    "unstructured_face": Case(
        lambda: datasets_unstructured["stommel_gyre_delaunay"].copy(),
        ("U", "V", "W"),
        parcels.FieldSet.from_ugrid_conventions,
        lambda: {"x": np.linspace(10.0, 50.0, 10), "y": np.linspace(10.0, 50.0, 10), "z": np.full(10, 50.0)},
        parcels.kernels.AdvectionRK2,
        np.timedelta64(3600, "s"),
        np.timedelta64(600, "s"),
    ),
}


# ------------------------------------------------------------------------------------------------
# Particle data and Parcels' own arrays follow the field data
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("case_name", CASES)
def test_particle_data_follows_field_data(case_name):
    case = CASES[case_name]
    ds = with_field_data_as_dispatching_arrays(case.dataset(), case.field_names)
    pset = parcels.ParticleSet(case.fieldset(ds), **case.seeds())
    for name, values in pset._data.items():
        assert isinstance(values, DispatchingArray), name


GRID_ARRAY_NAMES = {
    "rectilinear": ("lon", "lat"),
    "curvilinear_A_grid": ("lon", "lat", "bilinear_inverse_matrix"),
    "curvilinear_C_grid": ("lon", "lat", "bilinear_inverse_matrix"),
    "bgrid_MOM5": ("lon", "lat", "depth"),
    "unstructured_node_two_time_levels": ("z", "face_node_connectivity", "node_lon", "node_lat"),
    "unstructured_node_3D": ("z", "face_node_connectivity", "node_lon", "node_lat"),
    "unstructured_face": ("z", "face_node_connectivity", "node_lon", "node_lat"),
}


@pytest.mark.parametrize("case_name", CASES)
def test_grid_and_time_arrays_follow_field_data(case_name):
    case = CASES[case_name]
    ds = with_field_data_as_dispatching_arrays(case.dataset(), case.field_names)
    field = case.fieldset(ds).U
    for name in GRID_ARRAY_NAMES[case_name]:
        assert isinstance(field.grid._compute_arrays[name], DispatchingArray), name
    if field.time_interval is not None:
        assert isinstance(field.model._compute_arrays["time_since_start_s"], DispatchingArray)


def test_variables_added_to_a_particle_set_follow_the_particle_data():
    case = CASES["rectilinear"]
    ds = with_field_data_as_dispatching_arrays(case.dataset(), case.field_names)
    pset = parcels.ParticleSet(case.fieldset(ds), **case.seeds())
    pset.add_variable(parcels.Variable("age_s", dtype=np.float32, initial=0.0, to_write=False))
    assert isinstance(pset._data["age_s"], DispatchingArray)


def test_field_data_in_two_other_libraries_raises():
    class OtherDispatchingArray(DispatchingArray):
        pass

    case = CASES["rectilinear"]
    ds = case.dataset()
    ds["U"] = ds["U"].copy(data=DispatchingArray(ds["U"].values))
    ds["V"] = ds["V"].copy(data=OtherDispatchingArray(ds["V"].values))
    with pytest.raises(TypeError, match="different libraries"):
        case.fieldset(ds)
