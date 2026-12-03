"""Ensemble statistics and value ranges: pure functions on xarray/numpy data.

The uncertainty bands of runs over time are here as well: ``BANDS`` names the bands a run chart
offers, each a function of the runs that returns a ``Band``. A new band is one more such function.
"""

import warnings
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import xarray as xr


class Spread(NamedTuple):
    """Statistics over the runs, e.g. per time step; NaN (or -1) where no run has a value."""

    mean: np.ndarray
    std: np.ndarray  # sample standard deviation (ddof = 1), as in "pressure (std)"
    lo: np.ndarray  # lowest value
    hi: np.ndarray  # highest value
    lowest: np.ndarray  # which run has the lowest value
    highest: np.ndarray  # which run has the highest value


class FieldSummary(NamedTuple):
    """Statistics of fields over their elements, one value per field; NaN for a field without values."""

    lo: np.ndarray  # lowest value
    hi: np.ndarray  # highest value
    mean: np.ndarray
    std: np.ndarray  # standard deviation of the field's values (ddof = 0)


class BandRange(NamedTuple):
    """One range of a ``Band``: from ``lo`` to ``hi`` at each time step, (time,) each."""

    label: str  # the range in words, e.g. "min–max" or "5–95 %"
    lo: np.ndarray
    hi: np.ndarray
    edges: tuple[str, str]  # its lower and upper edge in words, e.g. ("lowest", "highest") or ("5 %", "95 %")
    runs: tuple[np.ndarray, np.ndarray] | None = None  # which run each edge is (-1: none); None between runs


class Band(NamedTuple):
    """An uncertainty band of runs over time: a line and ranges around it, at each time step.

    E.g. the mean and the range from the lowest to the highest run, or the median and ranges
    between quantiles. The run chart draws the ranges around the line and reads out, at a time
    step, the line's value, the ``spreads`` and the ranges from the inside out.
    """

    line: str  # what the line is, e.g. "mean"
    center: np.ndarray  # (time,): the line's values
    ranges: tuple[BandRange, ...]  # outermost first: each lies within the one before it
    spreads: tuple[tuple[str, np.ndarray], ...] = ()  # more to read out, e.g. ("std", values per time step)


QUANTILES = ((0.05, 0.95), (0.25, 0.75))  # the quantile band: 90 % of the runs and their middle half


def field_summary(fields) -> FieldSummary:
    """Lowest, highest and mean value of each field (row) over its elements, and their spread.

    ``fields`` is (field, element), e.g. one row per sample, or a single field (element,). NaN
    values, elements for which a field is not defined, are left out. The standard deviation is that
    of the field's own values over its elements (ddof = 0): how much the field varies across the
    tree, not an estimate from a few samples, as "pressure (std)" is.
    """
    fields = np.atleast_2d(np.asarray(fields, dtype=float))
    fields = np.where(np.isfinite(fields), fields, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a field without values
        return FieldSummary(
            np.nanmin(fields, axis=1),
            np.nanmax(fields, axis=1),
            np.nanmean(fields, axis=1),
            np.nanstd(fields, axis=1),
        )


def ensemble_mean(values: xr.DataArray) -> xr.DataArray:
    """Mean over the realizations (samples); NaN stays NaN where a value is not defined."""
    return values.mean("realization")


def run_spread(runs: np.ndarray) -> Spread:
    """Mean, standard deviation, lowest and highest value over the runs (the first axis).

    NaN values (a run without a value) are left out.
    """
    runs = np.asarray(runs, dtype=float)
    defined = np.isfinite(runs).any(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # no values, or a single run for the std
        mean, std = np.nanmean(runs, axis=0), np.nanstd(runs, axis=0, ddof=1)
        lo, hi = np.nanmin(runs, axis=0), np.nanmax(runs, axis=0)
    filled = np.where(defined, runs, 0.0)  # nanargmin/nanargmax refuse slices without values
    lowest = np.where(defined, np.nanargmin(filled, axis=0), -1)
    highest = np.where(defined, np.nanargmax(filled, axis=0), -1)
    return Spread(mean, std, lo, hi, lowest, highest)


def symmetric_range(*arrays: xr.DataArray | np.ndarray) -> tuple[float, float]:
    """A range centered on zero that covers every finite value, e.g. for a diverging colormap."""
    lo, hi = value_range(*arrays)
    largest = max(abs(lo), abs(hi))
    return -largest, largest


def value_range(*arrays: xr.DataArray | np.ndarray) -> tuple[float, float]:
    """Smallest and largest finite value over all given arrays, e.g. for a fixed color range."""
    finite = [np.asarray(a, dtype=float) for a in arrays]
    finite = np.concatenate([a[np.isfinite(a)] for a in finite])
    if finite.size == 0:
        return 0.0, 0.0
    return float(finite.min()), float(finite.max())


def quantile_range(values: np.ndarray, low: float, high: float, axis: int | None = None) -> tuple:
    """The values at the quantiles ``low`` and ``high`` (0 to 1) of the finite values.

    E.g. a color range that the few most extreme values do not stretch. Over all values (floats),
    or along ``axis`` (arrays, e.g. one range per time step with ``axis=1`` on (time, element)).
    NaN where there is no finite value.
    """
    values = np.asarray(values, dtype=float)
    values = np.where(np.isfinite(values), values, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a slice without finite values
        lo, hi = np.nanquantile(values, [low, high], axis=axis)
    return (float(lo), float(hi)) if axis is None else (lo, hi)


def minmax_band(runs: np.ndarray) -> Band:
    """The mean of the runs (the first axis) and the range from the lowest to the highest run.

    Read out with the standard deviation (ddof = 1). NaN values (a run without a value) are left
    out, as in ``run_spread``; each edge names its run.
    """
    spread = run_spread(runs)
    whole = BandRange("min–max", spread.lo, spread.hi, ("lowest", "highest"), (spread.lowest, spread.highest))
    return Band("mean", spread.mean, (whole,), (("std", spread.std),))


def quantile_band(runs: np.ndarray, levels: tuple[tuple[float, float], ...] = QUANTILES) -> Band:
    """The median of the runs (the first axis) and a range between two quantiles for each pair in ``levels``.

    ``levels`` are pairs (low, high) of quantiles from 0 to 1, outermost first. A quantile lies
    between two runs (NumPy's linear interpolation of the sorted values): of 12 runs, the 5 %
    quantile lies between the lowest and the second lowest, so the 5–95 % range is not much
    narrower than min–max, while 25–75 % holds about the middle six runs. NaN values are left out.
    """
    runs = np.asarray(runs, dtype=float)
    median, _ = quantile_range(runs, 0.5, 0.5, axis=0)
    ranges = tuple(
        BandRange(
            f"{_percent(low)}–{_percent(high)} %",
            *quantile_range(runs, low, high, axis=0),
            (f"{_percent(low)} %", f"{_percent(high)} %"),
        )
        for low, high in levels
    )
    return Band("median", median, ranges)


BANDS: dict[str, Callable[[np.ndarray], Band]] = {  # the bands a run chart offers, by name; the first by default
    "min–max": minmax_band,
    "quantiles": quantile_band,
}


def _percent(quantile: float) -> str:
    """A quantile in percent, e.g. 0.05 as "5" and 0.025 as "2.5"."""
    return f"{100 * quantile:g}"
