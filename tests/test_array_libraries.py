"""Parcels computes in the array library of the field data.

These tests run Parcels on field data held in arrays of a library other than NumPy, and check that the particle data
follows the field data into that library and that the results are those of the same run on NumPy.
``DispatchingArray`` (tests/dispatching_array.py) is such a library that computes with NumPy underneath, so its
results must equal NumPy's exactly and these tests run without a GPU. The same runs are repeated on CuPy when CuPy and
a GPU are available.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import parcels
from parcels._core.mesh import FlatMesh
from parcels._core.utils.array_backend import to_numpy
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


# ------------------------------------------------------------------------------------------------
# Simulations
# ------------------------------------------------------------------------------------------------
def _run(case: Case, field_data_library: Callable | None) -> parcels.ParticleSet:
    ds = case.dataset()
    if field_data_library is not None:
        ds = field_data_library(ds, case.field_names)
    pset = parcels.ParticleSet(case.fieldset(ds), **case.seeds())
    pset.execute(case.kernel, runtime=case.runtime, dt=case.dt, verbose_progress=False)
    return pset


def _final_positions(pset: parcels.ParticleSet) -> dict[str, np.ndarray]:
    return {name: to_numpy(pset._data[name]) for name in ("particle_id", "x", "y", "z")}


@pytest.mark.parametrize("case_name", CASES)
def test_results_in_another_library_equal_numpy(case_name):
    on_numpy = _final_positions(_run(CASES[case_name], None))
    on_dispatching_arrays = _final_positions(_run(CASES[case_name], with_field_data_as_dispatching_arrays))
    for name, values in on_numpy.items():
        np.testing.assert_array_equal(on_dispatching_arrays[name], values, err_msg=name)


def test_adaptive_time_stepping_in_another_library_equals_numpy():
    """AdvectionRK45 adds the particle variable ``next_dt`` from inside the kernel."""
    rk45_tolerance_m, rk45_min_dt_s, rk45_max_dt_s = 10.0, 1.0, 86400.0

    def fieldset_with_rk45_settings(ds):
        fieldset = CASES["rectilinear"].fieldset(ds)
        fieldset.add_context("RK45_tol", rk45_tolerance_m)
        fieldset.add_context("RK45_min_dt", rk45_min_dt_s)
        fieldset.add_context("RK45_max_dt", rk45_max_dt_s)
        return fieldset

    case = replace(CASES["rectilinear"], fieldset=fieldset_with_rk45_settings, kernel=parcels.kernels.AdvectionRK45)
    on_numpy = _final_positions(_run(case, None))
    on_dispatching_arrays = _final_positions(_run(case, with_field_data_as_dispatching_arrays))
    for name, values in on_numpy.items():
        np.testing.assert_array_equal(on_dispatching_arrays[name], values, err_msg=name)


def test_particle_file_output_from_another_library(tmp_path):
    case = CASES["rectilinear"]
    tables = {}
    for name, library in (("numpy", None), ("dispatching", with_field_data_as_dispatching_arrays)):
        ds = case.dataset() if library is None else library(case.dataset(), case.field_names)
        pset = parcels.ParticleSet(case.fieldset(ds), **case.seeds())
        output_file = parcels.ParticleFile(path=tmp_path / f"{name}.parquet", outputdt=np.timedelta64(120, "s"))
        pset.execute(case.kernel, runtime=case.runtime, dt=case.dt, output_file=output_file, verbose_progress=False)
        tables[name] = pd.read_parquet(tmp_path / f"{name}.parquet")
    pd.testing.assert_frame_equal(tables["dispatching"], tables["numpy"])


# ------------------------------------------------------------------------------------------------
# CuPy
# ------------------------------------------------------------------------------------------------
@pytest.fixture
def cupy_with_a_gpu():
    cupy = pytest.importorskip("cupy")
    try:
        if cupy.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("CuPy is installed but there is no GPU.")
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip("CuPy is installed but there is no GPU.")
    return cupy


@pytest.mark.parametrize("case_name", CASES)
def test_results_on_cupy_match_numpy(case_name, cupy_with_a_gpu):
    cupy = cupy_with_a_gpu

    def with_field_data_on_cupy(ds, field_names):
        for name in field_names:
            ds[name] = ds[name].copy(data=cupy.asarray(ds[name].values))
        return ds

    pset = _run(CASES[case_name], with_field_data_on_cupy)
    for name, values in pset._data.items():
        assert isinstance(values, cupy.ndarray), name
    on_cupy = _final_positions(pset)
    on_numpy = _final_positions(_run(CASES[case_name], None))
    np.testing.assert_array_equal(on_cupy["particle_id"], on_numpy["particle_id"])
    for name in ("x", "y", "z"):
        # GPU libraries round differently from NumPy (fused multiply-add, the order of reductions)
        np.testing.assert_allclose(on_cupy[name], on_numpy[name], rtol=0, atol=1e-5, err_msg=name)
