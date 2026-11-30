"""The random field rebuilt from the samples' coefficients, as the supplied run_uq.py scripts make it."""

import numpy as np
from conftest import with_random_field
from test_app import tiny_study

from lungscope import analysis
from lungscope.analysis.quantities import LOG_FIELD

XI = [[0.8, -1.1], [-0.4, 1.3]]  # two samples' coefficients: one per terminal unit of tiny_study
MODES = [[0.2, 0.05], [0.15, -0.1]]  # or two modes on its two terminal units
UNITS = np.array([False, False, False, True, True])  # block_id 2


def test_the_cholesky_factor_of_the_prior_rebuilds_the_sample_files():
    study = with_random_field(tiny_study(), XI)
    factor, method = analysis.field_factor(study)
    assert method == "the Cholesky factor of the prior's covariance (σ_log 0.25, ℓ 18 mm)"
    # the units' centres (6, 0, -16) and (-6, 0, -17) are √145 mm apart
    off = 0.25**2 * np.exp(-0.5 * 145.0 / 18.0**2)
    np.testing.assert_allclose(factor @ factor.T, [[0.0625, off], [off, 0.0625]])
    np.testing.assert_array_equal(np.triu(factor, 1), 0.0)  # lower triangular, as in run_uq.py
    rebuilt = analysis.reconstruct_field(study)
    np.testing.assert_allclose(rebuilt.log_field[:, UNITS], np.asarray(XI) @ factor.T)
    assert np.isnan(rebuilt.log_field[:, ~UNITS]).all()  # the field leaves the airways alone
    np.testing.assert_allclose(rebuilt.elasticity, study["elasticity_e"].values, rtol=1e-14)
    np.testing.assert_allclose(rebuilt.nominal, [0.0, 0.0, 0.0, 6000.0, 6000.0])
    assert rebuilt.mismatch < 1e-14


def test_the_kle_modes_of_the_study_rebuild_the_sample_files():
    study = with_random_field(tiny_study(), XI, modes=MODES)
    factor, method = analysis.field_factor(study)
    np.testing.assert_array_equal(factor, MODES)
    assert method == "the 2 KLE modes of kle_modes.npz (99.0 % of the variance)"
    rebuilt = analysis.reconstruct_field(study)
    np.testing.assert_allclose(rebuilt.log_field[:, UNITS], np.asarray(XI) @ np.asarray(MODES).T)
    np.testing.assert_allclose(rebuilt.elasticity, study["elasticity_e"].values, rtol=1e-14)
    assert rebuilt.mismatch < 1e-14


def test_coefficients_that_do_not_fit_the_files_show_as_a_mismatch():
    study = with_random_field(tiny_study(), XI)
    swapped = study.assign(xi=(("realization", "coefficient"), np.asarray(XI)[::-1]))  # the samples mixed up
    assert analysis.reconstruct_field(swapped).mismatch > 0.01
    elasticity, field = analysis.sampled_inputs(swapped)
    np.testing.assert_array_equal(elasticity.members[:, UNITS], study["elasticity_e"].values[:, UNITS])
    assert elasticity.note.startswith("From the sample files: rebuilt from ξ, it differs from them by up to ")
    assert field.name == LOG_FIELD and "differs from the sample files' by up to" in field.note


def test_no_field_without_coefficients_a_known_prior_or_the_elasticity():
    study = with_random_field(tiny_study(), XI)
    assert analysis.reconstruct_field(study.drop_vars(["xi", "coefficient"])) is None
    assert analysis.field_factor(study.assign_attrs(prior_kernel="matern")) is None
    assert analysis.field_factor(study.isel(coefficient=[0])) is None  # run_uq.py's factor has one per unit
    assert analysis.reconstruct_field(study.drop_vars("elasticity_e")) is None
    kle = with_random_field(tiny_study(), XI, modes=MODES)
    assert analysis.field_factor(kle.drop_vars("random_field_modes")) is None  # no modes file was read


def test_the_input_mode_gets_the_elasticity_rebuilt_from_xi_and_the_field_itself():
    study = with_random_field(tiny_study(), XI)
    factor, _ = analysis.field_factor(study)
    elasticity, field = analysis.sampled_inputs(study)
    assert (elasticity.name, elasticity.unit, field.name, field.unit) == ("elasticity_e", "Pa", LOG_FIELD, "")
    files = study["elasticity_e"].values
    np.testing.assert_allclose(elasticity.members[:, UNITS], files[:, UNITS], rtol=1e-14)
    assert np.isnan(elasticity.members[:, ~UNITS]).all()  # the airways' placeholder zeros, as from the files
    assert elasticity.note.startswith(
        "Rebuilt from ξ: E₀ · exp(F·ξ) on the terminal units, with E₀ = 6000 Pa from the sample files and F as"
        " for the random field log(E/E₀). The sample files agree "
    )
    log_field = np.asarray(XI) @ factor.T
    np.testing.assert_allclose(field.members[:, UNITS], log_field)
    assert np.isnan(field.members[:, ~UNITS]).all()
    np.testing.assert_allclose(field.mean.values[UNITS], log_field.mean(axis=0))
    np.testing.assert_allclose(field.std.values[UNITS], log_field.std(axis=0, ddof=1))
    assert field.mean.label == "random field log(E/E₀), mean of 2 samples"
    assert field.std.label == "random field log(E/E₀) standard deviation, 2 samples" and field.std.uncertain
    assert field.note.startswith(
        "F·ξ on the terminal units, with F the Cholesky factor of the prior's covariance (σ_log 0.25, ℓ 18 mm)."
        " It gives the sample files' elasticity_e "
    )
    # without the coefficients: the elasticity as the files hold it, and no field
    (alone,) = analysis.sampled_inputs(study.drop_vars(["xi", "coefficient"]))
    assert alone.name == "elasticity_e" and alone.note == ""
    np.testing.assert_array_equal(alone.members[:, UNITS], files[:, UNITS])
