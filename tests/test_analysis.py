"""The analysis runs on a small synthetic dataset, without any files."""

import warnings

import numpy as np
import pytest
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


def sampled_study() -> xr.Dataset:
    """synthetic_study with inputs that differ between the samples, as data.load_study gives them:
    radius (a placeholder 0 on the terminal unit) and elasticity_e (placeholder 0 on the airways)."""
    study = synthetic_study().assign_coords(block_id=("entity", [1, 1, 2]))
    dims = ("realization", "entity")
    study["radius"] = (dims, [[2.0, 1.0, 0.0], [2.5, 1.0, 0.0], [1.5, 1.6, 0.0]])
    study["elasticity_e"] = (dims, [[0.0, 0.0, 5000.0], [0.0, 0.0, 6000.0], [0.0, 0.0, 7000.0]])
    study["tu_label"] = (dims, [[0, 0, 1], [0, 0, 2], [0, 0, 3]])  # an integer label
    study["radius"].attrs["units"] = "mm"
    study["elasticity_e"].attrs["units"] = "Pa"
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


def test_terminal_units_where_v0_differs_between_samples():
    study = synthetic_study().drop_vars("v0")
    study["v0"] = (("realization", "entity"), [[0.0, 0.0, 900.0], [0.0, 0.0, 1100.0], [0.0, 0.0, 1000.0]])
    assert "v_0" not in study.variables  # decided by the mean v0, not by 4C's v_0
    assert analysis.terminal_units(study).tolist() == [False, False, True]


def test_placeholders():
    blocks = np.array([1, 1, 2, 2])
    # zero on the terminal units in every sample, and NaN in one sample on the second airway
    values = np.array([[2.0, 1.0, 0.0, 0.0], [2.1, np.nan, 0.0, 0.0]])
    assert analysis.placeholders(values, blocks).tolist() == [False, True, True, True]
    # defined on both element types and differing on one of them only: nothing is a placeholder
    both = np.array([[1.0, 1.0, 5.0, 5.0], [1.0, 1.0, 6.0, 6.0]])
    assert not analysis.placeholders(both, blocks).any()
    # a zero on some elements of a type only is a value
    assert not analysis.placeholders([0.0, 1.0, 3.0, 4.0], blocks).any()
    # one value per element, as in a single mesh; without element types only NaN counts
    assert analysis.placeholders([1.0, 2.0, 0.0, 0.0], blocks).tolist() == [False, False, True, True]
    assert analysis.placeholders([1.0, np.nan, 0.0, 0.0]).tolist() == [False, True, False, False]


def test_input_quantities_of_the_inputs_that_differ_between_samples():
    quantities = analysis.input_quantities(sampled_study())
    names = [quantity.name for quantity in quantities]
    assert names == ["radius (mean)", "radius (std)", "elasticity_e (mean)", "elasticity_e (std)"]
    assert [quantity.uncertain for quantity in quantities] == [False, True, False, True]
    mean, std, elasticity = quantities[0], quantities[1], quantities[2]
    np.testing.assert_allclose(mean.values[:2], [2.0, 1.2])
    np.testing.assert_allclose(std.values[:2], [0.5, np.sqrt(0.12)])  # sample std, ddof = 1
    assert np.isnan(mean.values[2]) and np.isnan(std.values[2])  # radius is a placeholder on the unit
    assert mean.members.shape == (3, 3)
    np.testing.assert_allclose(mean.members[:, :2], [[2.0, 1.0], [2.5, 1.0], [1.5, 1.6]])
    assert np.isnan(mean.members[:, 2]).all()
    assert mean.realizations.tolist() == [0, 1, 2]
    assert (mean.input, mean.unit) == ("radius", "mm")
    assert mean.label == "radius [mm], mean of 3 samples"
    assert std.label == "radius standard deviation [mm], 3 samples"
    assert np.isnan(elasticity.values[:2]).all()  # placeholder zeros on the airways
    assert elasticity.values[2] == 6000.0


def test_no_input_quantities_when_every_input_is_the_same_in_every_sample():
    assert analysis.input_quantities(synthetic_study()) == []  # v0 is a coord: the same everywhere
    assert analysis.sampled_inputs(synthetic_study()) == []


def test_sampled_inputs_pair_each_input_with_its_mean_and_std():
    inputs = analysis.sampled_inputs(sampled_study())
    assert [sampled.name for sampled in inputs] == ["radius", "elasticity_e"]  # integer labels are left out
    radius = inputs[0]
    assert (radius.unit, radius.mean.name, radius.std.name) == ("mm", "radius (mean)", "radius (std)")
    assert radius.members is radius.mean.members is radius.std.members
    assert radius.realizations.tolist() == [0, 1, 2]
    assert np.isnan(radius.members[:, 2]).all()  # a placeholder on the terminal unit


def test_field_summary_over_the_elements_of_each_field():
    fields = np.array([[1.0, 3.0, np.nan], [2.0, 2.0, 2.0], [np.nan, np.nan, np.nan]])
    summary = analysis.field_summary(fields)
    np.testing.assert_array_equal(summary.lo, [1.0, 2.0, np.nan])  # NaN: an element or a field without values
    np.testing.assert_array_equal(summary.hi, [3.0, 2.0, np.nan])
    np.testing.assert_array_equal(summary.mean, [2.0, 2.0, np.nan])
    np.testing.assert_array_equal(summary.std, [1.0, 0.0, np.nan])  # of the field's own values: ddof = 0
    single = analysis.field_summary([4.0, 6.0, np.inf])
    assert (single.lo.tolist(), single.mean.tolist()) == ([4.0], [5.0])  # infinite values count as missing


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


def test_one_runs_values_at_both_ends():
    study = synthetic_study()
    pressure = analysis.mean_pressure(study)
    start, end = pressure.run(1)  # the pressure: each run's p_1 and p_2
    np.testing.assert_array_equal(start, study["p_1"].values[1])
    np.testing.assert_array_equal(end, study["p_2"].values[1])
    differential = analysis.mean_pressure_differential(study)
    start, end = differential.run(2)  # a value of the whole element: its members, at both ends
    assert start is end
    np.testing.assert_array_equal(start, differential.members[2])
    spreadless = analysis.TimeQuantity("x", "x", pressure.start, pressure.end)
    with pytest.raises(ValueError, match="no values per run"):
        spreadless.run(0)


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


def test_the_minmax_band_is_the_mean_and_the_range_of_the_runs():
    runs = np.array([[1.0, 5.0, np.nan], [3.0, np.nan, np.nan], [2.0, 4.0, np.nan]])
    band, spread = analysis.minmax_band(runs), analysis.run_spread(runs)
    assert band.line == "mean"
    np.testing.assert_array_equal(band.center, spread.mean)
    (whole,) = band.ranges
    assert (whole.label, whole.edges) == ("min–max", ("lowest", "highest"))
    np.testing.assert_array_equal(whole.lo, spread.lo)
    np.testing.assert_array_equal(whole.hi, spread.hi)
    assert [run.tolist() for run in whole.runs] == [[0, 2, -1], [1, 0, -1]]  # which run each edge is
    assert [label for label, _ in band.spreads] == ["std"]
    np.testing.assert_array_equal(band.spreads[0][1], spread.std)


def test_the_quantile_band_is_the_median_and_nested_quantile_ranges():
    runs = np.random.default_rng(3).lognormal(0.0, 0.3, (12, 5))  # 12 runs, as in the studies; skewed
    runs[4, 1] = np.nan  # a run without a value at one time step
    band = analysis.quantile_band(runs)
    assert band.line == "median" and band.spreads == ()
    assert [(part.label, part.edges, part.runs) for part in band.ranges] == [
        ("5–95 %", ("5 %", "95 %"), None),  # an edge lies between two runs
        ("25–75 %", ("25 %", "75 %"), None),
    ]
    outer, inner = band.ranges
    np.testing.assert_allclose(band.center, np.nanmedian(runs, axis=0))
    np.testing.assert_allclose(outer.lo, np.nanquantile(runs, 0.05, axis=0))
    np.testing.assert_allclose(inner.hi, np.nanquantile(runs, 0.75, axis=0))
    ordered = np.sort(runs[:, 0])  # of 12 runs, the 5 % quantile lies between the lowest two
    assert ordered[0] < outer.lo[0] < ordered[1] and ordered[10] < outer.hi[0] < ordered[11]
    assert (outer.lo <= inner.lo).all() and (inner.hi <= outer.hi).all()  # the middle half within 90 %
    assert (inner.lo <= band.center).all() and (band.center <= inner.hi).all()

    assert [part.label for part in analysis.quantile_band(runs, levels=((0.025, 0.975),)).ranges] == ["2.5–97.5 %"]
    empty = analysis.quantile_band(np.full((3, 2), np.nan))  # no run has a value
    assert np.isnan(empty.center).all() and np.isnan(empty.ranges[0].lo).all()


def test_the_bands_a_run_chart_offers():
    assert list(analysis.BANDS) == ["min–max", "quantiles"]  # the first is the default
    runs = np.arange(24.0).reshape(12, 2) ** 1.5
    for make in analysis.BANDS.values():
        band = make(runs)
        assert isinstance(band, analysis.Band) and band.center.shape == (2,)
        outer = band.ranges[0]
        assert ((outer.lo <= band.center) & (band.center <= outer.hi)).all()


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
