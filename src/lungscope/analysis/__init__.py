"""Statistical analyses that operate independently of the application UI.

Pure functions on the study dataset from ``data.load_study``. Inputs and outputs are xarray
objects, numpy arrays or plain numbers. Nothing here opens files or draws, and nothing imports
``data`` or ``views``.

Public interface
- ``ensemble_mean(values)``: mean over the realizations; NaN ("not defined") stays NaN.
- ``run_spread(runs)``: ``Spread`` over the runs (first axis): mean, standard deviation, lowest
  and highest value, and which run has them.
- ``value_range(*arrays)``: smallest and largest finite value.
- ``symmetric_range(*arrays)``: a range centered on zero that covers every finite value.
- ``quantile_range(values, low, high, axis=None)``: the values at two quantiles of the finite
  values, over all of them or along an axis (e.g. per time step).
- ``Band``: an uncertainty band of runs over time, per time step: a line (``line`` names it,
  ``center`` holds it) and ``ranges`` around it, outermost first, each a ``BandRange`` (``label``,
  ``lo``, ``hi``, its ``edges`` in words, and which run each edge is, if any), plus ``spreads`` to
  read out beside them.
- ``minmax_band(runs)``: the mean and the range from the lowest to the highest run, read out with
  the standard deviation (ddof = 1).
- ``quantile_band(runs, levels=QUANTILES)``: the median and the ranges between pairs of quantiles,
  by default 5–95 % and 25–75 %.
- ``BANDS``: the bands the run chart offers, by name ("min–max", the default, and "quantiles"),
  each a function of the runs (realization, time) that returns a ``Band``. A new band is one more
  entry; the app offers every entry in the popup.
- ``field_summary(fields)``: ``FieldSummary`` of each field (row) over its elements: lowest,
  highest and mean value and the standard deviation of its values (ddof = 0), NaN left out.
- ``terminal_units(study)``: which entities are terminal units (positive reference volume; where
  v0 differs between the samples, a positive mean).
- ``element_values(study, start_name, end_name)``: each run's value per element (realization,
  time, entity): the middle of an airway, the entrance of a terminal unit.
- ``TimeQuantity``: a quantity per element and output time, known at both element ends.
  ``start`` and ``end`` are arrays of shape (time, entity), NaN where the quantity is not
  defined; ``signed`` says it takes both signs, ``uncertain`` that it is a spread, not a mean.
  ``members`` holds every run's value per element (realization, time, entity), described by
  ``member_label``, ``member_note`` (e.g. where on the element) and ``unit``. ``run(position)``
  gives one run's values at both ends, (time, entity) each: from ``member_ends`` (each run's
  values at both ends, for the pressure) where the quantity has them, else from ``members``.
- ``mean_pressure(study)``, ``mean_pressure_differential(study)``: means over the realizations.
- ``pressure_std(study)``: standard deviation of the pressure over the realizations (ddof = 1).
- ``expansion(study)``: each run's expansion V/V₀ of every element (realization, time, entity):
  a terminal unit's volume over its reference volume; NaN on the airways; None without volumes.
- ``expansion_quantities(study)``: "expansion (mean)" and "expansion (std)" (ddof = 1) over the
  realizations, with every run's expansion as members; an empty list without volumes.
- ``time_quantities(study)``: all quantities that can be shown over time, in display order: the
  pressures, then the expansion.
- ``placeholders(values, blocks)``: the elements for which an input array has no meaning: NaN in
  any sample, and placeholder zeros (an element type of ``blocks`` that is zero everywhere while
  another type is not, e.g. ``radius`` on terminal units).
- ``InputQuantity``: a statistic per element of an input that differs between the samples, which
  does not change over time. ``values`` (entity,) is the mean or, with ``uncertain``, the sample
  standard deviation; ``members`` holds each sample's value (realization, entity) and
  ``realizations`` their sample ids; NaN where the input is not defined.
- ``input_quantities(study)``: "<input> (mean)" and "<input> (std)" for every float input that the
  sample files show to differ between the samples, in dataset order.
- ``SampledInput``: such an input with each sample's value per element (``members``, realization x
  entity, NaN where it is not defined), the sample ids (``realizations``), its ``unit``, its
  ``mean`` and ``std`` (the two ``InputQuantity``) and a ``note`` on where its values come from.
- ``sampled_inputs(study)``: every input that differs between the samples, as ``SampledInput``.
  Where the random field can be rebuilt (``reconstruct_field``), elasticity_e is rebuilt from ξ
  if it agrees with the files, and "random field log(E/E₀)" follows it.
- ``field_factor(study)``: the factor F of the study's random field, log(E/E₀) = F ξ on the
  terminal units (unit x coefficient), and what it is: the Cholesky factor of the prior's
  squared-exponential covariance, or the KLE modes the study's modes file holds. None for another
  prior.
- ``reconstruct_field(study)``: each sample's field from its coefficients, as a
  ``FieldReconstruction``: ``log_field`` and ``elasticity`` (realization x entity), ``nominal``
  E₀ (from the sample files: E exp(-F ξ)), ``mismatch`` (the largest relative difference from the
  files' elasticity_e) and ``method`` (what F is).
- ``terminal_unit_centres(endpoints, reference_volume)``: midpoints of the elements with a
  positive reference volume, e.g. of an input mesh from ``data.read_input``.
- ``fit_lobes(units, masks, world_from_index)``: the affine transform from the lobe masks' image
  coordinates to mesh coordinates that puts the terminal units into the lobes, for masks that
  come without one. Returns a ``LobeFit``: ``mesh_from_world`` (4 x 4), ``inside`` (fraction of
  the units inside a lobe), ``similarity_inside`` (the same without stretching) and ``per_lobe``
  (units in each lobe).
"""

from lungscope.analysis.lobe_fit import LobeFit, fit_lobes, terminal_unit_centres
from lungscope.analysis.quantities import (
    InputQuantity,
    SampledInput,
    TimeQuantity,
    element_values,
    expansion,
    expansion_quantities,
    input_quantities,
    mean_pressure,
    mean_pressure_differential,
    placeholders,
    pressure_std,
    sampled_inputs,
    terminal_units,
    time_quantities,
)
from lungscope.analysis.random_field import (
    FieldReconstruction,
    field_factor,
    reconstruct_field,
)
from lungscope.analysis.statistics import (
    BANDS,
    QUANTILES,
    Band,
    BandRange,
    FieldSummary,
    Spread,
    ensemble_mean,
    field_summary,
    minmax_band,
    quantile_band,
    quantile_range,
    run_spread,
    symmetric_range,
    value_range,
)

__all__ = [
    "BANDS",
    "QUANTILES",
    "Band",
    "BandRange",
    "FieldReconstruction",
    "FieldSummary",
    "InputQuantity",
    "LobeFit",
    "SampledInput",
    "Spread",
    "TimeQuantity",
    "element_values",
    "ensemble_mean",
    "expansion",
    "expansion_quantities",
    "field_factor",
    "field_summary",
    "fit_lobes",
    "input_quantities",
    "mean_pressure",
    "mean_pressure_differential",
    "minmax_band",
    "placeholders",
    "pressure_std",
    "quantile_band",
    "quantile_range",
    "reconstruct_field",
    "run_spread",
    "sampled_inputs",
    "symmetric_range",
    "terminal_unit_centres",
    "terminal_units",
    "time_quantities",
    "value_range",
]
