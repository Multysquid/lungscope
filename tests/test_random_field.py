"""The random field rebuilt from the samples' coefficients, as the supplied run_uq.py scripts make it."""

import numpy as np
from conftest import with_random_field
from test_app import tiny_study

from lungscope import analysis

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


def test_no_field_without_coefficients_a_known_prior_or_the_elasticity():
    study = with_random_field(tiny_study(), XI)
    assert analysis.reconstruct_field(study.drop_vars(["xi", "coefficient"])) is None
    assert analysis.field_factor(study.assign_attrs(prior_kernel="matern")) is None
    assert analysis.field_factor(study.isel(coefficient=[0])) is None  # run_uq.py's factor has one per unit
    assert analysis.reconstruct_field(study.drop_vars("elasticity_e")) is None
    kle = with_random_field(tiny_study(), XI, modes=MODES)
    assert analysis.field_factor(kle.drop_vars("random_field_modes")) is None  # no modes file was read
