"""Each sample's random field, rebuilt from its coefficients with the supplied procedure.

The supplied run_uq.py scripts make the terminal units' elasticity a log-normal random field. On
the terminal units (``block_id`` 2), in the input mesh's order,

    log(E / E₀) = F ξ,

with ξ the sample's standard-normal coefficients (``xi``) and E₀ the nominal elasticity; the
airways keep their E. As the study's prior says, F is

- the Cholesky factor of the squared-exponential covariance σ² exp(-d² / (2 ℓ²)) between the
  terminal units' centres, the midpoints of their two ends (random_field/run_uq.py; σ is the
  prior's ``log_standard_deviation``, ℓ its ``correlation_length_mm``; one coefficient per unit);
- or the modes of a truncated Karhunen-Loève expansion, read from the file the prior names
  (random_field_large/run_uq.py, ``kle_modes.npz``; ``random_field_modes`` in the dataset).

study.json does not record E₀. It is taken from the sample files' elasticity: E exp(-F ξ), which is
the same in every sample when the files, the coefficients and the procedure agree. How far they
agree is part of the result (with one sample they cannot disagree).
"""

from dataclasses import dataclass

import numpy as np
import xarray as xr

FIELD_INPUT = "elasticity_e"  # the input cell array the procedure makes random
FIELD_BLOCK = 2  # the block_id of the cells it makes random: the terminal units
KLE = "truncated_kle_nystroem"  # the prior's representation for a field of KLE modes
MAX_DENSE_UNITS = 5000  # a dense covariance of more units is not factored here (the KLE is for those)


@dataclass(frozen=True)
class FieldReconstruction:
    """Each sample's random field, rebuilt from its coefficients."""

    log_field: np.ndarray  # (realization, entity): log(E / E₀) = F ξ on the terminal units, NaN elsewhere
    elasticity: np.ndarray  # (realization, entity): E₀ exp(F ξ) there, E₀ on the other elements
    nominal: np.ndarray  # (entity,): E₀, from the sample files
    mismatch: float  # the largest relative difference between ``elasticity`` and the files' values
    method: str  # what F is, e.g. "the Cholesky factor of the prior's covariance (σ_log 0.25, ℓ 18 mm)"


def field_factor(study: xr.Dataset) -> tuple[np.ndarray, str] | None:
    """The factor F of the study's random field, (unit, coefficient), and what it is.

    The rows are the terminal units (``block_id`` 2) in entity order, the columns the coefficients
    of ``xi``. None if the study has no coefficients, or a prior that is not one of the supplied
    procedures.
    """
    if "xi" not in study.data_vars or "block_id" not in study.variables:
        return None
    units = np.asarray(study["block_id"].values) == FIELD_BLOCK
    count = study.sizes["coefficient"]
    if study.attrs.get("prior_representation") == KLE:
        if "random_field_modes" not in study.data_vars:
            return None
        modes = np.asarray(study["random_field_modes"].values, dtype=float)[units]
        if modes.shape != (units.sum(), count) or not np.isfinite(modes).all():
            return None
        source = study.attrs.get("prior_kle_modes_file", "the study's modes file")
        share = study.attrs.get("prior_kle_captured_variance_fraction")
        variance = f" ({100 * share:.1f} % of the variance)" if isinstance(share, int | float) else ""
        return modes, f"the {count} KLE modes of {source}{variance}"
    sigma = study.attrs.get("prior_log_standard_deviation")
    length = study.attrs.get("prior_correlation_length_mm")
    dense = study.attrs.get("prior_kernel") == "squared_exponential" and "prior_representation" not in study.attrs
    if not dense or sigma is None or length is None or units.sum() != count or count > MAX_DENSE_UNITS:
        return None
    centres = np.asarray(study["endpoints"].values, dtype=float)[units].mean(axis=1)
    differences = centres[:, None, :] - centres[None, :, :]
    covariance = sigma**2 * np.exp(-0.5 * np.sum(differences**2, axis=-1) / length**2)
    try:
        factor = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:  # not positive definite, e.g. two units in one place
        return None
    return factor, f"the Cholesky factor of the prior's covariance (σ_log {sigma:g}, ℓ {length:g} mm)"


def reconstruct_field(study: xr.Dataset) -> FieldReconstruction | None:
    """Each sample's random field from its coefficients ``xi``, with the factor of ``field_factor``.

    E₀ comes from the sample files' elasticity_e (realization, entity): E exp(-F ξ), averaged over
    the samples. None without a factor or without that input.
    """
    made = field_factor(study)
    if made is None or FIELD_INPUT not in study.data_vars:
        return None
    if study[FIELD_INPUT].dims != ("realization", "entity"):
        return None
    factor, method = made
    units = np.asarray(study["block_id"].values) == FIELD_BLOCK
    xi = np.asarray(study["xi"].transpose("realization", "coefficient").values, dtype=float)
    files = np.asarray(study[FIELD_INPUT].values, dtype=float)
    log_field = np.full(files.shape, np.nan)
    log_field[:, units] = xi @ factor.T
    growth = np.exp(np.nan_to_num(log_field))  # 1 on the elements the field leaves alone
    nominal = (files / growth).mean(axis=0)  # each sample's E exp(-F ξ): the same in every sample
    elasticity = nominal * growth
    defined = np.isfinite(files) & (files != 0)  # the airways' placeholder zeros hold no value
    mismatch = float(np.max(np.abs(elasticity - files)[defined] / np.abs(files[defined]), initial=0.0))
    return FieldReconstruction(log_field, elasticity, nominal, mismatch, method)
