"""Quantities the viewer can show, computed from the study dataset.

A ``TimeQuantity`` is a value per element and output time, known at both ends of the element; for
a quantity of the whole element both ends hold the same value. An ``InputQuantity`` is a value per
element that does not change over time: the mean or the spread of an input that differs between
the samples. NaN marks elements for which a quantity is not defined. Each quantity also carries
every run's value per element (``members``) for per-element plots, and a ``TimeQuantity`` gives
one run's values at both element ends (``run``), to be drawn like its mean. There are no colors
here: the views decide how to draw them.

The pressures are known at both ends of every element. The expansion V/V₀ of a terminal unit,
its volume over its reference volume, is a quantity of the whole unit; airways have none.

A random elasticity field is rebuilt from the coefficients for the input mode (``random_field``):
elasticity_e from ξ, and the field log(E/E₀) itself as an input of its own.
"""

import warnings
from dataclasses import dataclass, replace

import numpy as np
import xarray as xr

from lungscope.analysis.random_field import (
    FIELD_BLOCK,
    FIELD_INPUT,
    FieldReconstruction,
    reconstruct_field,
)
from lungscope.analysis.statistics import ensemble_mean, run_spread


@dataclass(frozen=True)
class TimeQuantity:
    """A quantity per element and output time, ready to be shown."""

    name: str  # its entry in "Color by"
    label: str  # legend title: the quantity, its unit and what was averaged
    start: np.ndarray  # (time, entity): value at each element's first end, toward the inlet
    end: np.ndarray  # (time, entity): value at its last end
    signed: bool = False  # takes both signs, e.g. a pressure drop that reverses with the flow
    uncertain: bool = False  # describes the spread between the realizations, not a mean
    members: np.ndarray | None = None  # (realization, time, entity): each run's value per element
    member_label: str = ""  # what ``members`` holds, e.g. "pressure"
    member_note: str = ""  # a note under their plot: where on an element they are taken, or what they are
    unit: str = ""
    # each run's values at both element ends, two arrays (realization, time, entity), where ``members``
    # hold one value per element instead (the pressure: the middle of an airway)
    member_ends: tuple[np.ndarray, np.ndarray] | None = None

    def run(self, position: int) -> tuple[np.ndarray, np.ndarray]:
        """One run's values at both element ends, (time, entity) each, the run by its position in
        ``members``: from ``member_ends`` where the quantity has them, else its members, which are
        then a value of the whole element (the pressure differential, the expansion)."""
        if self.member_ends is not None:
            return self.member_ends[0][position], self.member_ends[1][position]
        if self.members is None:
            raise ValueError(f"{self.name} has no values per run")
        values = self.members[position]
        return values, values


@dataclass(frozen=True)
class InputQuantity:
    """A statistic per element of an input that differs between the samples, ready to be shown.

    It does not change over time: the input is read once per run, from that sample's mesh.
    """

    name: str  # its entry in "Color by", e.g. "radius (mean)"
    label: str  # legend title: the input, its unit and what was computed
    input: str  # the input cell array it describes, e.g. "radius"
    values: np.ndarray  # (entity,): the mean or the standard deviation over the samples
    members: np.ndarray  # (realization, entity): each sample's value
    realizations: np.ndarray  # the sample ids of the rows of ``members``
    uncertain: bool = False  # the spread between the samples, not their mean
    unit: str = ""


ELEMENT_VALUE_NOTE = "Airways: value at the middle (mean of both ends). Terminal units: at the entrance."
EXPANSION = "expansion V/V₀"  # its name in legends and plots
EXPANSION_NOTE = "V/V₀: the terminal unit's volume over its reference volume."


def placeholders(values, blocks=None) -> np.ndarray:
    """Elements for which an input array has no meaning, (entity,).

    ``values`` holds one value per element, (entity,), or one row per sample, (realization,
    entity). An element is not defined where a sample holds NaN, and where its element type holds
    placeholder zeros: an element type (``blocks``, e.g. ``block_id``) whose values are zero on all
    its elements in every sample while another element type has non-zero values, e.g. ``radius``
    on terminal units or ``elasticity_e`` on airways in 4C's lung input.
    """
    samples = np.asarray(values, dtype=float)
    samples = samples.reshape(-1, samples.shape[-1])
    undefined = ~np.isfinite(samples).all(axis=0)
    if blocks is not None:
        blocks = np.asarray(blocks)
        for block in np.unique(blocks):
            inside = blocks == block
            if np.all(samples[:, inside] == 0) and np.any(samples[:, ~inside] != 0):
                undefined |= inside
    return undefined


def input_quantities(study: xr.Dataset) -> list[InputQuantity]:
    """Mean and standard deviation over the samples of every input that differs between them.

    The simulation files decide which inputs these are: ``data.load_study`` keeps an input cell
    array that is the same in every sample as a coord per entity, and gives one that differs the
    dims (realization, entity). Each such float array gives "<input> (mean)" and "<input> (std)",
    the sample standard deviation (ddof = 1) as for "pressure (std)". Integer arrays are labels,
    such as ``generation`` or ``tu_label``, whose mean means nothing, and are left out. Values and
    members are NaN where the input is not defined (``placeholders``, by ``block_id``).
    """
    blocks = study["block_id"].values if "block_id" in study.coords else None
    count = study.sizes.get("realization", 0)
    realizations = np.asarray(study["realization"].values) if "realization" in study.coords else np.arange(count)
    quantities = []
    for name, variable in study.data_vars.items():
        if variable.dims != ("realization", "entity") or variable.dtype.kind != "f":
            continue
        members = np.array(variable.values, dtype=float)
        members[:, placeholders(members, blocks)] = np.nan
        quantities += _input_pair(name, members, realizations, variable.attrs.get("units", ""))
    return quantities


def _input_pair(name: str, members: np.ndarray, realizations: np.ndarray, unit: str) -> list[InputQuantity]:
    """"<name> (mean)" and "<name> (std)" of one input's values per sample (members)."""
    count = len(realizations)
    spread = run_spread(members)
    in_unit = f" [{unit}]" if unit else ""
    common = {"input": name, "members": members, "realizations": realizations, "unit": unit}
    return [
        InputQuantity(f"{name} (mean)", f"{name}{in_unit}, mean of {count} samples", values=spread.mean, **common),
        InputQuantity(
            f"{name} (std)",
            f"{name} standard deviation{in_unit}, {count} samples",
            values=spread.std,
            uncertain=True,
            **common,
        ),
    ]


@dataclass(frozen=True)
class SampledInput:
    """An input that differs between the samples: each sample's value per element, and their statistics.

    What the viewer's input mode shows: one sample's input at a time, or its mean or standard
    deviation over the samples per element.
    """

    name: str  # the input cell array, e.g. "elasticity_e", or the random field rebuilt from xi
    unit: str
    members: np.ndarray  # (realization, entity): each sample's value, NaN where the input is not defined
    realizations: np.ndarray  # the sample ids of the rows of ``members``
    mean: InputQuantity  # "<name> (mean)": the mean over the samples, per element
    std: InputQuantity  # "<name> (std)": their sample standard deviation (ddof = 1), per element
    note: str = ""  # where the values come from, when not from the sample files alone


LOG_FIELD = "random field log(E/E₀)"  # the rebuilt random field, as an input of its own
RECONSTRUCTION_TOLERANCE = 1e-9  # rebuilt values that differ more from the files' are not shown as the input


def sampled_inputs(study: xr.Dataset) -> list[SampledInput]:
    """Every input that differs between the samples, with its mean and standard deviation over them.

    The inputs and their statistics are those of ``input_quantities``, in dataset order. Where the
    study's random field can be rebuilt from its coefficients (``reconstruct_field``), the input it
    makes random (elasticity_e) takes the rebuilt values, if they agree with the files' to
    RECONSTRUCTION_TOLERANCE (relative), and "random field log(E/E₀)" follows it: F ξ on the
    terminal units. Their ``note`` says how they were made and how well they agree.
    """
    pairs: dict[str, dict[str, InputQuantity]] = {}
    for quantity in input_quantities(study):
        pairs.setdefault(quantity.input, {})["std" if quantity.uncertain else "mean"] = quantity
    inputs = []
    for name, pair in pairs.items():
        mean = pair["mean"]
        inputs.append(SampledInput(name, mean.unit, mean.members, mean.realizations, mean, pair["std"]))
    rebuilt = reconstruct_field(study)
    if rebuilt is None or FIELD_INPUT not in [sampled.name for sampled in inputs]:
        return inputs
    return [field for sampled in inputs for field in _with_field(sampled, rebuilt, study)]


def _with_field(sampled: SampledInput, rebuilt: FieldReconstruction, study: xr.Dataset) -> list[SampledInput]:
    """The input as it is, or for the random field's input: it rebuilt from xi, and the field itself."""
    if sampled.name != FIELD_INPUT:
        return [sampled]
    realizations, unit = sampled.realizations, sampled.unit
    method, mismatch = rebuilt.method, rebuilt.mismatch
    if mismatch <= RECONSTRUCTION_TOLERANCE:
        agreement = "exactly" if mismatch == 0 else f"to {mismatch:.0e}"
        members = np.where(np.isnan(sampled.members), np.nan, rebuilt.elasticity)  # the files' placeholders
        nominal = _nominal(rebuilt.nominal[np.asarray(study["block_id"].values) == FIELD_BLOCK], unit)
        note = (
            f"Rebuilt from ξ: E₀ · exp(F·ξ) on the terminal units, with E₀ = {nominal} from the sample "
            f"files and F as for the {LOG_FIELD}. The sample files agree {agreement}."
        )
        pair = _input_pair(FIELD_INPUT, members, realizations, unit)
        sampled = SampledInput(FIELD_INPUT, unit, members, realizations, *pair, note)
        field_note = f"F·ξ on the terminal units, with F {method}. It gives the sample files' {FIELD_INPUT} {agreement}."
    else:
        difference = f"by up to {mismatch:.1e} (relative)"
        sampled = replace(sampled, note=f"From the sample files: rebuilt from ξ, it differs from them {difference}.")
        field_note = (
            f"F·ξ on the terminal units, with F {method}. The {FIELD_INPUT} it gives differs from the "
            f"sample files' {difference}."
        )
    pair = _input_pair(LOG_FIELD, rebuilt.log_field, realizations, "")
    return [sampled, SampledInput(LOG_FIELD, "", rebuilt.log_field, realizations, *pair, field_note)]


def _nominal(values: np.ndarray, unit: str) -> str:
    """E₀ on the terminal units in words: one value, or the range of them."""
    values = values[np.isfinite(values)]
    if not values.size:
        return "E₀"
    low, high = float(values.min()), float(values.max())
    unit = f" {unit}" if unit else ""
    if high - low <= 1e-9 * max(abs(low), abs(high)):
        return f"{high:.6g}{unit}"
    return f"{low:.4g} to {high:.4g}{unit}"


def terminal_units(study: xr.Dataset) -> np.ndarray:
    """Which entities are terminal units: those with a positive reference volume.

    Where v0 differs between the samples, its mean over them decides, as in the drawn tree.
    """
    if "v0" in study.variables and study["v0"].dims in (("entity",), ("realization", "entity")):
        v0 = study["v0"]
        v0 = (v0.mean("realization") if "realization" in v0.dims else v0).values
    elif "v_0" in study.variables:
        v0 = study["v_0"].isel(realization=0, time=0).values
    else:
        return np.zeros(study.sizes["entity"], dtype=bool)
    v0 = np.asarray(v0, dtype=float)
    return np.isfinite(v0) & (v0 > 0)


def element_values(study: xr.Dataset, start_name: str, end_name: str) -> np.ndarray:
    """Each run's value per element, (realization, time, entity), from values at both ends.

    An airway gets the value at its middle (the mean of both ends); a terminal unit the value at
    its entrance, as in the 3D view.
    """
    start = np.asarray(study[start_name].values, dtype=float)
    end = np.asarray(study[end_name].values, dtype=float)
    values = 0.5 * (start + end)
    units = terminal_units(study)
    values[..., units] = start[..., units]
    return values


def mean_pressure(study: xr.Dataset) -> TimeQuantity:
    """Mean over the realizations of the pressure at both ends of every element."""
    unit = _unit(study, "p_1")
    return TimeQuantity(
        name="pressure (mean)",
        label=f"pressure [{unit}], mean of {study.sizes['realization']} samples",
        start=ensemble_mean(study["p_1"]).values,
        end=ensemble_mean(study["p_2"]).values,
        members=element_values(study, "p_1", "p_2"),
        member_label="pressure",
        member_note=ELEMENT_VALUE_NOTE,
        unit=unit,
        member_ends=(np.asarray(study["p_1"].values), np.asarray(study["p_2"].values)),
    )


def mean_pressure_differential(study: xr.Dataset) -> TimeQuantity:
    """Mean over the realizations of the pressure drop p_1 - p_2 across each airway.

    Not defined for terminal units: their p_1 - p_2 is their whole driving pressure (hundreds of
    Pa against fractions of a Pa in the airways), a different quantity.
    """
    unit = _unit(study, "p_1")
    units = terminal_units(study)
    differential = study["p_1"] - study["p_2"]
    runs = np.array(differential.values, dtype=float)
    runs[..., units] = np.nan
    drop = np.array(ensemble_mean(differential).values, dtype=float)
    drop[:, units] = np.nan
    return TimeQuantity(
        name="pressure differential (mean)",
        label=f"pressure differential p_1 − p_2 [{unit}], mean of {study.sizes['realization']} samples",
        start=drop,
        end=drop,
        signed=True,
        members=runs,
        member_label="pressure differential p_1 − p_2",
        unit=unit,
    )


def pressure_std(study: xr.Dataset) -> TimeQuantity:
    """Standard deviation over the realizations of the pressure at both ends of every element.

    The sample standard deviation (ddof = 1), as QUEENS uses for its variance.
    """
    unit = _unit(study, "p_1")
    return TimeQuantity(
        name="pressure (std)",
        label=f"pressure standard deviation [{unit}], {study.sizes['realization']} samples",
        start=study["p_1"].std("realization", ddof=1).values,
        end=study["p_2"].std("realization", ddof=1).values,
        uncertain=True,
        members=element_values(study, "p_1", "p_2"),
        member_label="pressure",
        member_note=ELEMENT_VALUE_NOTE,
        unit=unit,
    )


def expansion(study: xr.Dataset) -> xr.DataArray | None:
    """Each run's expansion V/V₀ of every element, (realization, time, entity).

    A terminal unit's volume V over its reference volume V₀, 1 at the reference volume. V₀ is the
    one 4C writes with its results (``v_0``), else the input's (``v0``); it may differ between the
    samples. NaN where the expansion is not defined: on the airways, which have no volume, and
    wherever V₀ is not positive (the input's placeholder zero on airways). None if the study has no
    volumes.
    """
    if "volume" not in study.data_vars:
        return None
    name = next((name for name in ("v_0", "v0") if name in study.variables), None)
    if name is None:
        return None
    reference = study[name].where(study[name] > 0)
    return (study["volume"] / reference).transpose("realization", "time", "entity")


def expansion_quantities(study: xr.Dataset) -> list[TimeQuantity]:
    """Mean and standard deviation of the expansion over the realizations (see ``expansion``).

    "expansion (mean)" and "expansion (std)" (the sample standard deviation, ddof = 1, as for the
    pressure), per element and time step, with every run's expansion as ``members``. Both ends of a
    terminal unit hold its value; the airways are NaN. An empty list without expansion.
    """
    runs = expansion(study)
    if runs is None or not np.isfinite(runs.values).any():
        return []
    count = study.sizes["realization"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # the airways: no run has a value
        mean = np.asarray(ensemble_mean(runs).values, dtype=float)
        std = np.asarray(runs.std("realization", ddof=1).values, dtype=float)
    shared = {
        "members": np.asarray(runs.values, dtype=float),  # one array for both
        "member_label": EXPANSION,
        "member_note": EXPANSION_NOTE,
    }
    return [
        TimeQuantity("expansion (mean)", f"{EXPANSION}, mean of {count} samples", mean, mean, **shared),
        TimeQuantity(
            "expansion (std)",
            f"{EXPANSION} standard deviation, {count} samples",
            std,
            std,
            uncertain=True,
            **shared,
        ),
    ]


def time_quantities(study: xr.Dataset) -> list[TimeQuantity]:
    """Everything the viewer can show over time, in display order: the pressures (where the study
    has p_1 and p_2), then the expansion of the terminal units (where it has volumes)."""
    quantities = []
    if {"p_1", "p_2"} <= set(study.data_vars):
        quantities += [mean_pressure(study), mean_pressure_differential(study), pressure_std(study)]
    return quantities + expansion_quantities(study)


def _unit(study: xr.Dataset, name: str) -> str:
    return study[name].attrs.get("units", "")
