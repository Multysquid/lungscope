"""The analysis runs on a small synthetic dataset, without any files."""

import warnings

import numpy as np
import xarray as xr
from conftest import with_volumes

from lungscope import analysis


def synthetic_study() -> xr.Dataset:
    """3 realizations x 4 times x 3 entities: two airways, then one terminal unit."""
    shape = (3, 4, 3)
    p_1 = np.arange(np.prod(shape), dtype=float).reshape(shape)
    p_2 = p_1 - np.array([0.5, 0.25, 600.0])  # the unit's p_1 - p_2 is its whole driving pressure
    dims = ("realization", "time", "entity")
    study = xr.Dataset(
        {"p_1": (dims, p_1), "p_2": (dims, p_2)},
        coords={
            "realization": [0, 1, 2],
            "time": [0.25, 0.5, 0.75, 1.0],
            "entity": [0, 1, 2],
            "v0": ("entity", [0.0, 0.0, 1000.0]),
        },
    )
    study["p_1"].attrs["units"] = study["p_2"].attrs["units"] = "Pa"
    return study


def test_ensemble_mean_keeps_nan():
    values = xr.DataArray([[1.0, np.nan], [3.0, np.nan]], dims=("realization", "entity"))
    mean = analysis.ensemble_mean(values)
    assert mean.dims == ("entity",)
    assert mean.values[0] == 2.0
    assert np.isnan(mean.values[1])


def test_ranges():
    values = np.array([[-0.2, 0.1], [np.nan, 0.05]])
    assert analysis.value_range(values) == (-0.2, 0.1)
    assert analysis.symmetric_range(values) == (-0.2, 0.2)
    assert analysis.value_range(np.full(3, np.nan)) == (0.0, 0.0)


def test_quantile_ranges():
    values = np.array([[0.0, 1.0, 2.0, 3.0, np.inf], [np.nan, np.nan, np.nan, np.nan, np.nan]])
    assert analysis.quantile_range(values, 0.0, 1.0) == (0.0, 3.0)  # only the finite values count
    assert analysis.quantile_range(values, 0.25, 0.75) == (0.75, 2.25)
    lo, hi = analysis.quantile_range(values, 0.0, 0.5, axis=1)  # per row, e.g. per time step
    np.testing.assert_array_equal(lo, [0.0, np.nan])  # NaN: a row without values
    np.testing.assert_array_equal(hi, [1.5, np.nan])


def test_terminal_units():
    assert analysis.terminal_units(synthetic_study()).tolist() == [False, False, True]


def test_mean_pressure():
    study = synthetic_study()
    quantity = analysis.mean_pressure(study)
    assert quantity.start.shape == (4, 3)
    assert not quantity.signed
    assert not quantity.uncertain
    np.testing.assert_allclose(quantity.start, study["p_1"].mean("realization"))
    np.testing.assert_allclose(quantity.end, study["p_2"].mean("realization"))
    assert "[Pa]" in quantity.label
    assert "3 samples" in quantity.label


def test_mean_pressure_differential():
    quantity = analysis.mean_pressure_differential(synthetic_study())
    assert quantity.signed
    np.testing.assert_allclose(quantity.start[:, :2], np.tile([0.5, 0.25], (4, 1)))
    assert np.isnan(quantity.start[:, 2]).all()  # not defined for the terminal unit
    assert quantity.members.shape == (3, 4, 3)
    np.testing.assert_allclose(quantity.members[..., :2], np.tile([0.5, 0.25], (3, 4, 1)))
    assert np.isnan(quantity.members[..., 2]).all()


def test_element_values():
    study = synthetic_study()
    values = analysis.element_values(study, "p_1", "p_2")
    p_1 = study["p_1"].values
    np.testing.assert_allclose(values[..., :2], p_1[..., :2] - [0.25, 0.125])  # airways: the middle
    np.testing.assert_allclose(values[..., 2], p_1[..., 2])  # terminal unit: the entrance


def test_pressure_std():
    study = synthetic_study()
    quantity = analysis.pressure_std(study)
    assert quantity.uncertain
    assert not quantity.signed
    # the realizations' pressures are 12 apart: sample standard deviation 12 (ddof = 1)
    np.testing.assert_allclose(quantity.start, 12.0)
    np.testing.assert_allclose(quantity.end, 12.0)
    assert "standard deviation [Pa]" in quantity.label
    np.testing.assert_allclose(quantity.members, analysis.element_values(study, "p_1", "p_2"))
    assert quantity.member_label == "pressure"
    assert quantity.unit == "Pa"


def test_run_spread():
    runs = np.array([[1.0, 5.0, np.nan], [3.0, np.nan, np.nan], [2.0, 4.0, np.nan]])
    spread = analysis.run_spread(runs)
    np.testing.assert_allclose(spread.mean[:2], [2.0, 4.5])
    np.testing.assert_allclose(spread.std[:2], [1.0, np.sqrt(0.5)])
    np.testing.assert_allclose(spread.lo[:2], [1.0, 4.0])
    np.testing.assert_allclose(spread.hi[:2], [3.0, 5.0])
    assert spread.lowest.tolist() == [0, 2, -1]  # -1: no run has a value
    assert spread.highest.tolist() == [1, 0, -1]
    assert np.isnan([spread.mean[2], spread.std[2], spread.lo[2], spread.hi[2]]).all()


def test_expansion_is_volume_over_reference_volume_on_the_terminal_units():
    study = with_volumes(synthetic_study())
    ratio = analysis.expansion(study)
    assert ratio.dims == ("realization", "time", "entity")
    expected = 1.0 + 0.01 * (np.arange(4)[None, :] + 1) + 0.02 * np.arange(3)[:, None]  # (run, step)
    np.testing.assert_allclose(ratio.values[..., 2], expected)
    assert np.isnan(ratio.values[..., :2]).all()  # the airways have no volume
    # without 4C's v_0, the input's v0, whose placeholder zeros on the airways are no volume
    np.testing.assert_allclose(analysis.expansion(study.drop_vars("v_0")).values, ratio.values)
    assert analysis.expansion(synthetic_study()) is None


def test_expansion_takes_each_runs_reference_volume():
    study = with_volumes(synthetic_study())
    volume, v_0 = study["volume"].values.copy(), study["v_0"].values.copy()
    volume[1] *= 2.0  # run 1's unit is twice as large, and so is its reference volume
    v_0[1] *= 2.0
    dims = ("realization", "time", "entity")
    doubled = study.assign(volume=(dims, volume), v_0=(dims, v_0))
    np.testing.assert_allclose(analysis.expansion(doubled).values, analysis.expansion(study).values)


def test_expansion_quantities():
    study = with_volumes(synthetic_study())
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no warning for the airways, where no run has a value
        mean, std = analysis.expansion_quantities(study)
    assert (mean.name, std.name) == ("expansion (mean)", "expansion (std)")
    assert not mean.uncertain and std.uncertain and not mean.signed
    np.testing.assert_allclose(mean.start[:, 2], 1.0 + 0.01 * (np.arange(4) + 1) + 0.02)  # mean of 3 runs
    np.testing.assert_array_equal(mean.end, mean.start)  # a quantity of the whole terminal unit
    np.testing.assert_allclose(std.start[:, 2], 0.02)  # the runs are 0.02 apart: ddof = 1
    np.testing.assert_array_equal(std.end, std.start)
    assert np.isnan(mean.start[:, :2]).all() and np.isnan(std.start[:, :2]).all()
    np.testing.assert_allclose(mean.members, analysis.expansion(study).values)
    assert std.members is mean.members  # one array for both
    assert mean.label == "expansion V/V₀, mean of 3 samples"
    assert std.label == "expansion V/V₀ standard deviation, 3 samples"
    assert mean.member_label == "expansion V/V₀" and mean.unit == ""
    assert analysis.expansion_quantities(synthetic_study()) == []


def test_time_quantities():
    quantities = analysis.time_quantities(synthetic_study())
    names = [quantity.name for quantity in quantities]
    assert names == ["pressure (mean)", "pressure differential (mean)", "pressure (std)"]
    assert [quantity.uncertain for quantity in quantities] == [False, False, True]
    assert all(quantity.members.shape == (3, 4, 3) for quantity in quantities)
    assert analysis.time_quantities(synthetic_study().drop_vars("p_2")) == []
    # with the volumes 4C writes, the expansion follows the pressures
    study = with_volumes(synthetic_study())
    names = [quantity.name for quantity in analysis.time_quantities(study)]
    assert names == [
        "pressure (mean)",
        "pressure differential (mean)",
        "pressure (std)",
        "expansion (mean)",
        "expansion (std)",
    ]
    names = [quantity.name for quantity in analysis.time_quantities(study.drop_vars(["p_1", "p_2"]))]
    assert names == ["expansion (mean)", "expansion (std)"]
