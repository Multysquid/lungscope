"""The real 12-sample study, skipped when its output is not there.

The study is looked for at ``output/random_field/study.json`` in the repository (where the
supplied run_uq.py writes it), or wherever the environment variable LUNGSCOPE_STUDY points.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from lungscope import analysis, data

ROOT = Path(__file__).resolve().parents[1]
STUDY = Path(os.environ.get("LUNGSCOPE_STUDY", ROOT / "output" / "random_field" / "study.json")).expanduser()
LARGE = ROOT / "output" / "random_field_large" / "study.json"  # the gen-16 lung, where it is there too
LARGE = Path(os.environ.get("LUNGSCOPE_LARGE_STUDY", LARGE)).expanduser()
pytestmark = pytest.mark.skipif(not STUDY.is_file(), reason="study output not available (see LUNGSCOPE_STUDY)")


@pytest.fixture(scope="module")
def study():
    return data.load_study(STUDY)


def test_dimensions(study):
    assert (study.sizes["realization"], study.sizes["time"], study.sizes["entity"]) == (12, 50, 23)


def test_reproduces_the_queens_response(study):
    volume = study["volume"].sel(time=0.5, method="nearest").sum("entity")
    reference = study["v0"].where(analysis.terminal_units(study)).sum()
    np.testing.assert_allclose(volume / reference, study["total_volume_ratio_at_0_5_s"], rtol=1e-12)


def test_quantities_for_the_viewer(study):
    quantities = {quantity.name: quantity for quantity in analysis.time_quantities(study)}
    assert list(quantities) == [
        "pressure (mean)",
        "pressure differential (mean)",
        "pressure (std)",
        "expansion (mean)",
        "expansion (std)",
    ]
    pressure, differential, spread = (
        quantities[name] for name in ("pressure (mean)", "pressure differential (mean)", "pressure (std)")
    )
    units = analysis.terminal_units(study)
    assert pressure.start.shape == (50, 23)
    assert pressure.members.shape == (12, 50, 23)
    assert np.isnan(differential.start[:, units]).all()
    assert np.isfinite(differential.start[:, ~units]).all()
    assert spread.uncertain
    assert np.isfinite(spread.start).all() and (spread.start >= 0).all()
    # the inlet pressure is prescribed, the same in every run: no spread at the trachea's inlet
    np.testing.assert_allclose(spread.start[:, 0], 0.0, atol=1e-9)
    assert spread.end[:, ~units].max() > 0


def test_expansion_of_the_terminal_units(study):
    mean, spread = analysis.expansion_quantities(study)
    units = analysis.terminal_units(study)
    assert np.isfinite(mean.members[..., units]).all() and np.isnan(mean.members[..., ~units]).all()
    assert np.isfinite(mean.start[:, units]).all() and np.isnan(mean.start[:, ~units]).all()
    # weighted by their reference volumes, the units' expansions give the QUEENS response
    peak = int(np.abs(study["time"].values - 0.5).argmin())
    v0 = study["v0"].values[units]
    total = (mean.members[:, peak][:, units] * v0).sum(axis=1) / v0.sum()
    np.testing.assert_allclose(total, study["total_volume_ratio_at_0_5_s"], rtol=1e-12)
    assert (mean.start[:, units] > 1).all()  # the inlet pressure inflates every unit
    assert (spread.start[:, units] > 0).all()  # their stiffness differs between the runs


def check_rebuilt_field(study, method):
    """Each sample's elasticity_e, as its mesh file holds it, is what run_uq.py made of its xi."""
    rebuilt = analysis.reconstruct_field(study)
    assert rebuilt.method == method
    assert rebuilt.mismatch < 1e-14
    units = study["block_id"].values == 2
    np.testing.assert_allclose(rebuilt.nominal[units], 6000.0, rtol=1e-14)  # the example's lung.vtu
    np.testing.assert_array_equal(rebuilt.nominal[~units], 0.0)  # the airways' placeholder
    assert np.isfinite(rebuilt.log_field[:, units]).all() and np.isnan(rebuilt.log_field[:, ~units]).all()
    names = [sampled.name for sampled in analysis.sampled_inputs(study)]
    assert names == ["elasticity_e", "random field log(E/E₀)"]


def test_the_cholesky_factor_rebuilds_every_samples_elasticity(study):
    check_rebuilt_field(study, "the Cholesky factor of the prior's covariance (σ_log 0.25, ℓ 18 mm)")


@pytest.mark.skipif(not LARGE.is_file(), reason="gen-16 study output not available (see LUNGSCOPE_LARGE_STUDY)")
def test_the_kle_modes_rebuild_every_samples_elasticity_on_the_gen_16_lung():
    check_rebuilt_field(data.load_study(LARGE), "the 40 KLE modes of kle_modes.npz (99.0 % of the variance)")
