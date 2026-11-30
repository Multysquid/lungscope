"""Trees and lobe masks for the tests: a branching airway tree of any depth, two ellipsoids as lobe
masks, and NIfTI files written by hand after the NIfTI-1 standard; volumes and a random elasticity
field for a study dataset."""

import gzip
import struct
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv
import xarray as xr


def with_volumes(study: xr.Dataset) -> xr.Dataset:
    """A study dataset with the volumes 4C writes: ``volume`` and ``v_0`` on the terminal units (the
    entities with v0 > 0), NaN on the airways. Run r's units are at 1 + 0.01 (t + 1) + 0.02 r times
    their reference volume at time step t."""
    dims = ("realization", "time", "entity")
    runs, steps, entities = (study.sizes[dim] for dim in dims)
    v0 = np.asarray(study["v0"].values, dtype=float)
    v_0 = np.broadcast_to(np.where(v0 > 0, v0, np.nan), (runs, steps, entities))
    growth = 1.0 + 0.01 * (np.arange(steps)[None, :, None] + 1) + 0.02 * np.arange(runs)[:, None, None]
    return study.assign(volume=(dims, v_0 * growth), v_0=(dims, v_0.copy()))


FIELD_PRIOR = {  # the prior that random_field/run_uq.py records in study.json, as load_study keeps it
    "prior_family": "lognormal",
    "prior_kernel": "squared_exponential",
    "prior_log_standard_deviation": 0.25,
    "prior_correlation_length_mm": 18.0,
}
KLE_PRIOR = {  # what random_field_large/run_uq.py adds to it
    "prior_representation": "truncated_kle_nystroem",
    "prior_kle_modes_file": "kle_modes.npz",
    "prior_kle_captured_variance_fraction": 0.99,
}


def with_random_field(study: xr.Dataset, xi, modes=None) -> xr.Dataset:
    """A study dataset with the random elasticity field of the supplied run_uq.py scripts.

    The samples' coefficients ``xi`` (realization, coefficient) and the prior, and elasticity_e as
    the scripts write it into each sample's mesh: 6000 Pa exp(F ξ) on the terminal units (block_id
    2), 0 on the airways. F is the Cholesky factor of the prior's covariance between the units'
    centres, as random_field/run_uq.py computes it, or ``modes`` (unit, coefficient), which then
    come as load_study gives a KLE's modes file (``random_field_modes``, NaN off the units).
    """
    xi = np.asarray(xi, dtype=float)
    units = np.asarray(study["block_id"].values) == 2
    attrs = dict(FIELD_PRIOR)
    if modes is None:
        centres = np.asarray(study["endpoints"].values, dtype=float)[units].mean(axis=1)
        squared_distances = np.sum((centres[:, None, :] - centres[None, :, :]) ** 2, axis=-1)
        factor = np.linalg.cholesky(0.25**2 * np.exp(-0.5 * squared_distances / 18.0**2))
    else:
        factor = np.asarray(modes, dtype=float)
        attrs |= KLE_PRIOR
    elasticity = np.tile(np.where(units, 6000.0, 0.0), (len(xi), 1))
    elasticity[:, units] *= np.exp(xi @ factor.T)
    study = study.assign_coords(coefficient=[f"xi_{i:03d}" for i in range(xi.shape[1])])
    study = study.assign(xi=(("realization", "coefficient"), xi), elasticity_e=(("realization", "entity"), elasticity))
    study["elasticity_e"].attrs["units"] = "Pa"
    if modes is not None:
        field = np.full((study.sizes["entity"], xi.shape[1]), np.nan)
        field[units] = factor
        study["random_field_modes"] = (("entity", "coefficient"), field)
    study.attrs.update(attrs)
    return study


def binary_tree(depth: int, units: int = 1) -> pv.UnstructuredGrid:
    """An airway tree of ``depth`` generations that branch in two, with terminal units after the last ones.

    Depth d gives 2**d - 1 airways (generation 0, the trachea, to d - 1) and ``units`` terminal
    units on each of the 2**(d - 1) last airways: depth 11 gives 2,047 airways and 1,024 units,
    depth 10 with 3 units 1,023 airways and 1,536 units. The trachea runs down from the inlet at
    the origin. Each airway is 0.8 times as long as its parent; the first child turns by 35
    degrees and is 0.8 times as thick, the second by 45 degrees and 0.7 times as thick, and each
    bifurcation's plane is turned by 90 degrees from its parent's, as in a lung. Several terminal
    units on one airway fan out by 30 degrees in its bifurcation plane. The elements are in
    generation order, the terminal units last; cells carry ``radius`` (zero on the units, as in
    4C's input), ``v0`` (on the units only) and ``generation`` (-1 on the units).
    """
    points, cells, radius, generation = [np.zeros(3)], [], [], []

    def add(start: int, stop: np.ndarray, thickness: float, level: int) -> int:
        points.append(stop)
        cells.append((start, len(points) - 1))
        radius.append(thickness)
        generation.append(level)
        return len(points) - 1

    # airways still to branch: end node, direction, normal of the bifurcation plane, length, radius
    down = np.array([0.0, 0.0, -1.0])
    tips = [(add(0, 10.0 * down, 1.0, 0), down, np.array([0.0, 1.0, 0.0]), 10.0, 1.0)]
    for level in range(1, depth):
        children = []
        for node, direction, normal, length, thickness in tips:
            side = np.cross(normal, direction)
            for degrees, scale in ((35.0, 0.8), (-45.0, 0.7)):
                turn = np.radians(degrees)
                child = np.cos(turn) * direction + np.sin(turn) * side
                end = add(node, points[node] + 0.8 * length * child, scale * thickness, level)
                children.append((end, child, side, 0.8 * length, scale * thickness))
        tips = children
    airways = len(cells)
    for node, direction, normal, length, _ in tips:
        side = np.cross(normal, direction)
        for k in range(units):
            turn = np.radians(30.0 * (k - (units - 1) / 2))
            add(node, points[node] + 0.3 * length * (np.cos(turn) * direction + np.sin(turn) * side), 0.0, -1)
    count = len(cells)
    connectivity = np.column_stack([np.full(count, 2), cells]).ravel()
    mesh = pv.UnstructuredGrid(connectivity, np.full(count, pv.CellType.LINE, dtype=np.uint8), np.array(points))
    mesh.cell_data["radius"] = radius
    mesh.cell_data["v0"] = np.where(np.arange(count) < airways, 0.0, 1.0)
    mesh.cell_data["generation"] = generation
    return mesh


SHAPE = (48, 40, 36)
# image coordinates (mm) of voxel (i, j, k): x and y run backwards, as a CT scanner writes them
WORLD_FROM_INDEX = np.array(
    [[-1.5, 0.0, 0.0, 120.0], [0.0, -1.5, 0.0, 90.0], [0.0, 0.0, 2.0, 500.0], [0.0, 0.0, 0.0, 1.0]]
)


def ellipsoid(centre, radii, shape=SHAPE) -> np.ndarray:
    index = np.indices(shape).reshape(3, -1).T
    return (np.sum(((index - np.asarray(centre)) / np.asarray(radii)) ** 2, axis=1) <= 1).reshape(shape)


def lobe_masks() -> list[np.ndarray]:
    """A big and a small lobe that touch; together they have no symmetry."""
    big = ellipsoid((16, 20, 18), (12, 14, 15))
    small = ellipsoid((36, 14, 22), (8, 7, 10)) & ~big
    return [big, small]


def write_nifti(path: Path, mask: np.ndarray, world_from_index: np.ndarray) -> None:
    """A gzipped NIfTI-1 file of a uint8 mask whose sform (srow) is world_from_index."""
    header = bytearray(348)
    struct.pack_into("<i", header, 0, 348)  # sizeof_hdr
    struct.pack_into("<8h", header, 40, 3, *mask.shape, 1, 1, 1, 1)  # dim
    struct.pack_into("<hh", header, 70, 2, 8)  # datatype uint8, bitpix
    spacing = np.linalg.norm(world_from_index[:3, :3], axis=0)
    struct.pack_into("<8f", header, 76, 1.0, *spacing, 1.0, 1.0, 1.0, 1.0)  # pixdim (qfac first)
    struct.pack_into("<f", header, 108, 352.0)  # vox_offset: header and an empty extension flag
    struct.pack_into("<ff", header, 112, 1.0, 0.0)  # scl_slope, scl_inter
    header[123] = 2  # xyzt_units: mm
    struct.pack_into("<hh", header, 252, 0, 1)  # qform_code 0, sform_code 1
    struct.pack_into("<12f", header, 280, *np.asarray(world_from_index[:3], dtype=float).ravel())  # srow_x/y/z
    header[344:348] = b"n+1\0"
    voxels = np.asarray(mask, dtype=np.uint8).ravel(order="F").tobytes()  # i runs fastest
    path.write_bytes(gzip.compress(bytes(header) + bytes(4) + voxels))


@pytest.fixture
def lobe_folder(tmp_path) -> Path:
    """A folder with lobe_0.nii.gz and lobe_1.nii.gz (see lobe_masks), without lobes.json."""
    folder = tmp_path / "lobes"
    folder.mkdir()
    for k, mask in enumerate(lobe_masks()):
        write_nifti(folder / f"lobe_{k}.nii.gz", mask, WORLD_FROM_INDEX)
    return folder
