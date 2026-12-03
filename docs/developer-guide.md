# Developer guide

How the code is organized, and how to add a quantity, an input, an uncertainty
band or a view of the clicked element. The public interface of each layer is
listed in the docstring of its `__init__.py`; this guide shows how the pieces
fit together. The [project guide](project-guide.md) describes the project and
its first milestone.

## Setup and tests

```sh
uv sync --locked
uv run --locked pytest -q
```

The tests that read a real study look for `output/random_field/study.json` (4
generations) and `output/random_field_large/study.json` (16 generations), or for
the files that `LUNGSCOPE_STUDY` and `LUNGSCOPE_LARGE_STUDY` name, and are
skipped without them. `output/` is ignored by git; link the study folders there.
Dependencies go into `pyproject.toml` as version ranges (`>=x,<y`); after
changing them, run `uv lock` and commit `uv.lock`.

## The layers

The package `src/lungscope/` has three layers and the app on top:

| Layer | Does | Imports |
| --- | --- | --- |
| `data` | reads the files: a study becomes one `xarray.Dataset` | neither of the others |
| `analysis` | statistics on that dataset; no files, no trame, no rendering | neither of the others |
| `views` | the 3D scene and the plots, for the selections it is handed; no files | `analysis` |
| `app.py` | the command line, the page layout, and the selections that link the views | all three |

`tests/test_layers.py` checks these rules, and that only `data` opens files.
`main()` in `app.py` shows the whole way from the files to the page, in short:

```python
study = load_study(path)                                    # data
quantities, inputs = time_quantities(study), sampled_inputs(study)  # analysis
scene = LungScene(entity_mesh(study), study["time"].values, quantities,
                  inputs=inputs, samples=study["realization"].values)  # views
build_viewer(server, scene, title)                          # app
```

`build_viewer` keeps the selections in trame state variables, such as
`color_by`, `time_index`, `run_pick`, `pick_element` and `pick_band`. Its
`@state.change` handlers redraw the views that a change concerns.

## The study dataset

`data.load_study` returns one `xarray.Dataset`. Its dimensions are
`realization` (the sample id), `time` (the output time in s) and `entity` (the
element id), plus `coefficient`, `end` and `xyz`:

| Variables | Dimensions | Examples |
| --- | --- | --- |
| every 4C result array | (realization, time, entity) | `p_1`, `p_2`, `q_in`, `q_out`, `volume`, `v_0` |
| input arrays that differ between the samples | (realization, entity) | `elasticity_e` |
| input arrays that are the same in every sample (coordinates) | (entity) | `block_id`, `generation`, `radius`, `v0` |
| the element's end points (a coordinate) | (entity, end, xyz) | `endpoints` |
| the random-field coefficients ξ | (realization, coefficient) | `xi` |
| numeric results per sample in `study.json` | (realization) | the QUEENS response |

NaN means "not defined for this element", e.g. `volume` on the airways. Units
are in each variable's `units` attribute, the prior's entries in the dataset's
attributes (`prior_<key>`).

```python
from lungscope.data import load_study

study = load_study("output/random_field/study.json")
study["volume"].sel(realization=3).isel(time=-1)  # sample 3's volumes at the last output time
```

## Where things go

| To add | Write | Then |
| --- | --- | --- |
| a quantity over time | a function that returns a `TimeQuantity`, in `analysis/quantities.py` | add it to `time_quantities` |
| an input computed from the study | a `SampledInput`, in `analysis/quantities.py` | return it from `sampled_inputs` |
| an uncertainty band | a function of the runs that returns a `Band`, in `analysis/statistics.py` | add it to `BANDS` |
| a view of the clicked element | a function of its `RunChart` that returns a Plotly figure, in `views/` | give it a state variable and a widget in `app.py` |

A new public function also goes into its layer's `__init__.py`: into the
docstring, the imports and `__all__`.

### A quantity over time

A `TimeQuantity` holds the values to draw per output time and element, at both
element ends (`start` and `end`, each (time, entity), one array twice for a
value of the whole element), and every run's value per element for the popup
(`members`, (realization, time, entity)). `signed` gives it the blue-to-red
colormap around zero; `uncertain` marks a spread, such as a standard deviation.
The scene offers every quantity of `time_quantities` in "Color by", under
"Changing over time" or, if `uncertain`, under "Uncertain and changing over
time". A mean with `members` also gets a "One sample" choice: "flow (sample)"
for "flow (mean)". The mean flow, from 4C's `q_in` and `q_out`:

```python
def mean_flow(study: xr.Dataset) -> TimeQuantity:
    """Mean over the realizations of the flow into and out of every element."""
    unit = _unit(study, "q_in")
    return TimeQuantity(
        name="flow (mean)",
        label=f"flow [{unit}], mean of {study.sizes['realization']} samples",
        start=ensemble_mean(study["q_in"]).values,
        end=ensemble_mean(study["q_out"]).values,
        signed=True,  # in on inspiration, out on expiration
        members=element_values(study, "q_in", "q_out"),
        member_label="flow",
        member_note=ELEMENT_VALUE_NOTE,
        unit=unit,
    )
```

and in `time_quantities`, before it returns:

```python
    if {"q_in", "q_out"} <= set(study.data_vars):
        quantities.append(mean_flow(study))
```

`test_quantities_for_the_viewer` in `tests/test_real_study.py` lists the real
study's quantities and then needs the new name.

### An input computed from the study

An input array that differs between the samples needs no code: `load_study`
gives it the dimensions (realization, entity), and `sampled_inputs` offers it in
the input mode. An input computed from the study is one more `SampledInput`;
`_input_pair` makes its mean and standard deviation over the samples. In
`sampled_inputs`, before the random field is rebuilt:

```python
    members = ...  # (realization, entity): each sample's value, NaN where it is not defined
    realizations = np.asarray(study["realization"].values)
    mean, std = _input_pair("my input", members, realizations, unit="")
    inputs.append(SampledInput("my input", "", members, realizations, mean, std, note="How it is made."))
```

`_with_field` makes "random field log(E/E₀)" this way. Tests that list a
study's inputs, e.g. in `tests/test_input_mode.py`, then need the new name.

## Worked example 1: an uncertainty band

The popup draws a band around the runs of the clicked element, one of
`analysis.BANDS`: a dict that names a function of the runs, an array
(realization, time), returning an `analysis.Band`. A `Band` is a line, named by
`line` and held per time step in `center`, and the ranges around it, outermost
first, each a `BandRange`: a label, `lo` and `hi` per time step, its two edges in
words, and optionally which run each edge is. `spreads` are more values to read
out, such as the standard deviation.

A band of two standard deviations around the mean takes one function and one
entry, in `analysis/statistics.py`:

```python
def two_std_band(runs: np.ndarray) -> Band:
    """The mean of the runs and the range of two standard deviations (ddof = 1) around it."""
    spread = run_spread(runs)
    twice = BandRange(
        "± 2 std", spread.mean - 2 * spread.std, spread.mean + 2 * spread.std,
        ("mean − 2 std", "mean + 2 std"),
    )
    return Band("mean", spread.mean, (twice,), (("std", spread.std),))


BANDS: dict[str, Callable[[np.ndarray], Band]] = {  # the bands a run chart offers, by name; the first by default
    "min–max": minmax_band,
    "quantiles": quantile_band,
    "± 2 std": two_std_band,
}
```

Nothing else changes. The popup's toggle offers "min–max | quantiles | ± 2 std";
the run chart draws the new range around the mean in both panels; the readout
gives the mean, the std and the range; the histogram draws the range and the
mean behind its bars. Two tests list the bands and need the new name:
`test_the_bands_a_run_chart_offers` in `tests/test_analysis.py` and
`test_viewer_page` in `tests/test_app.py`.

Other quantiles need no new function: `functools.partial(quantile_band,
levels=((0.1, 0.9),))` is a 10–90 % band around the median.

## Worked example 2: a linked view

A view of the popup's selection is a function of the clicked element's
`RunChart` (its runs, `times`, `band`, `unit` and `digits`), the time step, and
the run the 3D view shows, by its position and name (e.g. 3 and "sample 3"),
with None and "" while the coloring shows no single sample. It returns a Plotly
figure as plain data, dicts and lists, which `app.py` puts into a state
variable that a Plotly widget draws. `histogram_at` in `views/run_histogram.py`
is such a view.

An empirical distribution function (ECDF) of the runs at the time step, the
share of runs at or below each value, in a new module `views/run_ecdf.py`:

```python
"""The empirical distribution (ECDF) of one element's runs at the selected time step."""

import numpy as np

from lungscope.views.run_chart import AXIS, MEAN_COLOR, PANELS, PICKED_COLOR, RunChart

ECDF = {  # one panel, styled as the run chart
    **{key: PANELS[key] for key in ("margin", "font", "paper_bgcolor", "plot_bgcolor", "hoverlabel")},
    "hovermode": "closest",
    "showlegend": False,
}


def ecdf_at(chart: RunChart, step: int, run: int | None = None, name: str = "") -> dict:
    """The share of ``chart``'s runs at or below each value at time step ``step``: a Plotly figure.

    ``run`` (a position among the runs), the run the 3D view shows, is marked as ``name``.
    """
    step = min(max(int(step), 0), len(chart.times) - 1)
    values = chart.runs[:, step]
    ranked = np.sort(values[np.isfinite(values)])
    unit = f" {chart.unit}" if chart.unit else ""
    data = [{
        "type": "scatter", "mode": "lines+markers", "x": ranked.tolist(),
        "y": (np.arange(1, len(ranked) + 1) / max(len(ranked), 1)).tolist(),
        "line": {"shape": "hv", "color": MEAN_COLOR}, "marker": {"size": 5},
        "hovertemplate": f"%{{y:.0%}} of the runs ≤ %{{x:.{chart.digits}f}}{unit}<extra></extra>",
    }]
    if isinstance(run, int) and 0 <= run < len(values) and np.isfinite(values[run]):
        value = float(values[run])
        data.append({
            "type": "scatter", "mode": "markers", "x": [value], "y": [float(np.mean(ranked <= value))],
            "marker": {"color": PICKED_COLOR, "size": 10},
            "hovertemplate": f"{name}: %{{x:.{chart.digits}f}}{unit}<extra></extra>",
        })
    title = f"value{f' [{chart.unit}]' if chart.unit else ''} at t = {chart.times[step]:.2f} s"
    layout = {
        **ECDF,
        "xaxis": {**AXIS, "title": {"text": title}},
        "yaxis": {**AXIS, "range": [0, 1.05], "tickformat": ".0%", "title": {"text": "runs ≤ value"}},
    }
    return {"data": data, "layout": layout}
```

Add `ecdf_at` to `views/__init__.py`, then wire it into `app.py` in three
places, after importing it from `lungscope.views`:

```python
# build_viewer: the figure's state variable, beside pick_histogram
state.pick_ecdf = {"data": [], "layout": {}}

# update_popup: the figure for the clicked element, the time step and the sample
        if chart:
            ...
            state.pick_histogram = histogram_at(chart, step, run, name)
            state.pick_ecdf = ecdf_at(chart, step, run, name)

# _popup: its widget, under the readout, for an output's runs
            with html.Div(v_if="pick.runs", classes="px-2 pt-2"):
                add_run_chart("pick_ecdf", 200, mode_bar=False)
```

The popup then shows the ECDF under the readout. Like the histogram, it follows
the time step, the coloring and the sample, since `update_popup` runs on each of
these changes. A test beside the histogram's in `tests/test_views.py`:

```python
def test_the_ecdf_counts_the_runs_with_a_value():
    runs = np.array([[1.0, 2.0], [1.0, np.nan], [1.0, 4.0], [1.0, 3.0]])  # 4 runs, 2 time steps
    chart = run_chart(np.array([0.0, 0.5]), runs, "expansion V/V₀", "", revision="x")
    figure = ecdf_at(chart, 1, run=3, name="sample 3")
    assert figure["data"][0]["x"] == [2.0, 3.0, 4.0]  # the run without a value is left out
    assert figure["data"][0]["y"][-1] == 1.0
    assert figure["data"][1]["y"] == [2 / 3]  # sample 3 (3.0): two of the three runs are at or below it
```
