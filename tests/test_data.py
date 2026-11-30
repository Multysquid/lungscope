"""Result cells are matched to input cells by both endpoints, and a study is loaded from its files."""

import json
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

from lungscope.data import load_study
from lungscope.data.study import match_cells

# three line cells: a trachea and two branches
ENDS = np.array(
    [[[0, 0, 0], [0, 0, 1]], [[0, 0, 1], [1, 0, 2]], [[0, 0, 1], [-1, 0, 2]]],
    dtype=float,
)


def line_cells(arrays: dict[str, np.ndarray]) -> pv.UnstructuredGrid:
    """The three cells of ENDS with two points each, as 4C writes them, and the given cell arrays."""
    cells = np.array([[2, 2 * i, 2 * i + 1] for i in range(len(ENDS))]).ravel()
    grid = pv.UnstructuredGrid(cells, np.full(len(ENDS), pv.CellType.LINE, dtype=np.uint8), ENDS.reshape(-1, 3))
    for name, values in arrays.items():
        grid.cell_data[name] = values
    return grid


def write_study(folder: Path, inputs: dict[str, np.ndarray], steps: list[dict[str, np.ndarray]]) -> Path:
    """A one-sample study as run_uq.py writes it: study.json, the input mesh and a 4C result series."""
    return write_samples(folder, [(inputs, steps)])


def write_samples(folder: Path, samples: list[tuple[dict[str, np.ndarray], list[dict[str, np.ndarray]]]]) -> Path:
    """A study as run_uq.py writes it: study.json, and for each sample (its input arrays, its result
    steps) the input mesh and a 4C result series in the folder named by its sample id."""
    records = []
    for sample_id, (inputs, steps) in enumerate(samples):
        sample = folder / str(sample_id)
        (sample / "result-vtk-files").mkdir(parents=True)
        line_cells(inputs).save(sample / "lung.vtu")
        entries = []
        for k, arrays in enumerate(steps):
            file = f"result-vtk-files/reduced_lung-{k:05d}.vtu"
            line_cells(arrays).save(sample / file)
            entries.append(f'<DataSet timestep="{0.1 * (k + 1)}" group="" part="0" file="{file}"/>')
        (sample / "result-reduced_lung.pvd").write_text(
            '<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n<Collection>\n'
            + "\n".join(entries)
            + "\n</Collection>\n</VTKFile>\n"
        )
        record = {"sample_id": sample_id, "status": "complete", "parameters": {"xi_000": 0.5 + sample_id}}
        record |= {"input_vtu": f"{sample_id}/lung.vtu", "result_pvd": f"{sample_id}/result-reduced_lung.pvd"}
        records.append(record)
    (folder / "study.json").write_text(json.dumps({"samples": records}))
    return folder / "study.json"


def test_the_sample_files_decide_which_inputs_differ_between_samples(tmp_path):
    radius = np.array([1.0, 0.0, 0.0])  # the trachea; placeholder 0 on the two terminal units
    nudged = radius.copy()
    nudged[0] = np.nextafter(1.0, 2.0)  # one ulp apart: the files differ
    v0 = np.array([0.0, 1.0, 2.0])
    opening = np.array([np.nan, 5.0, 6.0])  # NaN on the same element in every sample
    closing = [np.array([np.nan, 1.0, 2.0]), np.array([0.5, 1.0, 2.0])]  # NaN in one sample only
    steps = [{"p_1": np.array([3.0, 2.0, 2.0]) + k} for k in range(2)]
    samples = [
        ({"block_id": np.array([1, 2, 2]), "radius": r, "v0": v0, "p_opening_min": opening, "p_closing_min": c}, steps)
        for r, c in zip([radius, nudged], closing, strict=True)
    ]
    study = load_study(write_samples(tmp_path, samples))
    assert study.sizes["realization"] == 2
    assert study["radius"].dims == ("realization", "entity")  # changing between samples
    np.testing.assert_array_equal(study["radius"].values[:, 0], [1.0, np.nextafter(1.0, 2.0)])
    assert study["v0"].dims == ("entity",)  # the same in every sample: constant
    assert study["block_id"].dims == ("entity",)
    assert study["p_opening_min"].dims == ("entity",)  # NaN where every sample has NaN is the same
    assert study["p_closing_min"].dims == ("realization", "entity")


def test_an_input_array_that_4c_writes_as_well_is_taken_from_the_results(tmp_path):
    v_0 = np.array([np.nan, 1.0, 2.0])  # PneumoGen meshes carry v_0, and 4C writes it too
    inputs = {"block_id": np.array([1, 2, 2]), "radius": np.array([1.0, 0.0, 0.0]), "v_0": v_0}
    steps = [{"p_1": np.array([3.0, 2.0, 2.0]) + k, "v_0": v_0} for k in range(2)]
    study = load_study(write_study(tmp_path, inputs, steps))
    assert study["v_0"].dims == ("realization", "time", "entity")
    np.testing.assert_array_equal(study["v_0"].values[0, 1], v_0)
    assert study["v_0"].attrs["units"] == "mm^3"
    assert study["radius"].dims == ("entity",)  # the other input arrays stay per element
    np.testing.assert_array_equal(study["p_1"].values[0, :, 0], [3.0, 4.0])


def kle_study(folder: Path, cells=(1, 2), centres=None) -> Path:
    """A two-sample study whose prior names a modes file, as the large-lung run_uq.py writes them:
    one mode on the cells ``cells``, whose midpoints are ``centres`` (by default those of ENDS)."""
    inputs = {"block_id": np.array([1, 2, 2]), "v0": np.array([0.0, 1.0, 2.0])}
    steps = [{"p_1": np.array([3.0, 2.0, 2.0])}]
    path = write_samples(folder, [(inputs, steps), (inputs, steps)])
    index = json.loads(path.read_text())
    index["prior"] = {
        "kernel": "squared_exponential",
        "representation": "truncated_kle_nystroem",
        "kle": {"num_modes": 1, "captured_variance_fraction": 0.9},
        "kle_eigenvalues": [0.04],
        "kle_modes_file": "kle_modes.npz",
        "coefficient_names": ["xi_000"],
    }
    path.write_text(json.dumps(index))
    cells = np.asarray(cells)
    centres = ENDS[cells].mean(axis=1) if centres is None else centres
    np.savez_compressed(folder / "kle_modes.npz", modes=np.array([[0.2], [0.3]]), centers=centres, terminal_cell_ids=cells)
    return path


def test_a_prior_that_names_a_modes_file_gives_the_modes_per_element(tmp_path):
    study = load_study(kle_study(tmp_path))
    modes = study["random_field_modes"]
    assert modes.dims == ("entity", "coefficient")
    np.testing.assert_array_equal(modes.values, [[np.nan], [0.2], [0.3]])  # NaN off the modes' cells
    np.testing.assert_array_equal(study["xi"].values, [[0.5], [1.5]])
    assert study.attrs["prior_kle_modes_file"] == "kle_modes.npz"
    assert (study.attrs["prior_kle_num_modes"], study.attrs["prior_kle_captured_variance_fraction"]) == (1, 0.9)


def test_modes_that_do_not_fit_the_mesh_are_refused(tmp_path):
    with pytest.raises(ValueError, match="midpoints"):
        load_study(kle_study(tmp_path / "moved", centres=ENDS[[1, 2]].mean(axis=1) + 0.5))
    with pytest.raises(ValueError, match="cell ids"):
        load_study(kle_study(tmp_path / "beyond", cells=(1, 3), centres=np.zeros((2, 3))))


def test_same_order():
    assert match_cells(ENDS, ENDS.copy(), scale=2.0).tolist() == [0, 1, 2]


def test_reordered_cells():
    result = ENDS[[2, 0, 1]]  # 4C may write the cells in another order
    assert match_cells(ENDS, result, scale=2.0).tolist() == [1, 2, 0]


def test_swapped_ends_are_refused():
    result = ENDS.copy()
    result[1] = result[1][::-1]
    with pytest.raises(ValueError, match="swapped"):
        match_cells(ENDS, result, scale=2.0)


def test_missing_and_unknown_cells_are_refused():
    with pytest.raises(ValueError):
        match_cells(ENDS, ENDS[:2], scale=2.0)
    moved = ENDS.copy()
    moved[0, 1, 2] = 5.0
    with pytest.raises(ValueError, match="no result cell"):
        match_cells(ENDS, moved, scale=2.0)
