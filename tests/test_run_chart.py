"""The run chart is the figure plotly's figure objects make, built as plain data.

``plotly_figure`` builds the chart the way run_chart did before, through plotly.graph_objects
(make_subplots, a go.Scatter per trace, update_layout, to_json); run_chart must give the same
figure for any element.
"""

import json
import time

import numpy as np
import plotly.graph_objects as go
import pytest
from plotly.subplots import make_subplots

from lungscope.analysis import run_spread
from lungscope.views import run_chart
from lungscope.views.run_chart import (
    AXIS,
    BAND_COLOR,
    FONT,
    GRID_COLOR,
    MEAN_COLOR,
    PANEL_GAP,
    RUN_COLOR,
    TEXT_COLOR,
    _data,
    _decimals,
    _panel_title,
)


def plotly_figure(times, runs, label, unit, revision) -> dict:
    """The chart's figure through plotly's figure objects, as run_chart built it before."""
    times, runs = np.asarray(times, dtype=float), np.asarray(runs, dtype=float)
    spread = run_spread(runs)
    digits = _decimals(spread)
    suffix = f" {unit}" if unit else ""
    value = f"%{{y:.{digits}f}}{suffix}"
    x, x_runs = _data(times), _data(np.tile(np.append(times, np.nan), len(runs)))
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=PANEL_GAP, row_heights=[0.56, 0.44])
    for row, base in ((1, 0.0), (2, spread.mean)):
        top = row == 1
        joined = np.column_stack([runs - base, np.full(len(runs), np.nan)])
        traces = [
            go.Scatter(
                x=x, y=_data(spread.lo - base, digits), customdata=[int(k) for k in spread.lowest],
                mode="lines", line={"width": 0}, name="lowest", legendgroup="band", showlegend=False,
                hovertemplate=f"{value} · lowest, run %{{customdata}}<extra></extra>",
            ),
            go.Scatter(
                x=x, y=_data(spread.hi - base, digits), customdata=[int(k) for k in spread.highest],
                mode="lines", line={"width": 0}, fill="tonexty", fillcolor=BAND_COLOR,
                name="min–max", legendgroup="band", showlegend=top,
                hovertemplate=f"{value} · highest, run %{{customdata}}<extra></extra>",
            ),
            go.Scatter(
                x=x_runs, y=_data(joined, digits), mode="lines", connectgaps=False,
                line={"color": RUN_COLOR, "width": 1}, name="each run", legendgroup="runs",
                showlegend=top, hoverinfo="skip",
            ),
            go.Scatter(
                x=x, y=_data(spread.mean - base, digits), mode="lines",
                line={"color": MEAN_COLOR, "width": 2}, name="mean", legendgroup="mean", showlegend=top,
                **({"hovertemplate": f"{value} · mean<extra></extra>"} if top else {"hoverinfo": "skip"}),
            ),
        ]
        for trace in traces:
            fig.add_trace(trace, row=row, col=1)
    fig.update_xaxes(**AXIS, hoverformat=".2f", ticksuffix=" s")
    fig.update_yaxes(**AXIS)
    fig.update_xaxes(title={"text": "time", "font": {"size": 11, "color": TEXT_COLOR}}, row=2, col=1)
    named = f"{label} [{unit}]" if unit else label
    difference = f"each run minus the mean [{unit}]" if unit else "each run minus the mean"
    fig.update_layout(
        annotations=[
            _panel_title(named, fig.layout.yaxis.domain[1]),
            _panel_title(difference, fig.layout.yaxis2.domain[1]),
        ],
        margin={"l": 8, "r": 8, "t": 22, "b": 8},
        font={"family": FONT, "size": 11, "color": TEXT_COLOR},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        hoverlabel={
            "bgcolor": "#ffffff", "bordercolor": GRID_COLOR,
            "font": {"family": FONT, "size": 11, "color": "#0b0b0b"},
        },
        legend={
            "orientation": "h", "x": 0, "xanchor": "left", "y": -0.16, "yanchor": "top",
            "traceorder": "reversed", "bgcolor": "rgba(0,0,0,0)", "font": {"size": 11},
        },
        uirevision=revision,
    )
    figure = json.loads(fig.to_json())
    figure["layout"].pop("template", None)
    return figure


def element_runs(seed: int, n_runs: int = 12, n_times: int = 50, gaps: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    runs = 600.0 - np.linspace(0, 120, n_times) + rng.normal(0, 0.02, (n_runs, n_times)).cumsum(axis=1)
    if gaps:
        runs[3, :] = np.nan  # a run without a value at this element
        runs[:, -2] = np.nan  # and a time step without any
    return runs


@pytest.mark.parametrize(
    ("runs", "label", "unit"),
    [
        (element_runs(0), "pressure", "Pa"),
        (element_runs(1, gaps=True), "pressure differential", "Pa"),
        (element_runs(2, n_runs=3, n_times=4) * 1e-6, "volume", ""),
        (np.array([[1.0, 2.0, 3.0], [1.1, 2.2, 3.3], [0.9, 1.8, 2.7]]), "flow", "m³/s"),
    ],
)
def test_the_chart_is_the_figure_plotly_makes(runs, label, unit):
    times = np.linspace(0.02, 1.0, runs.shape[1])
    chart = run_chart(times, runs, label, unit, revision=f"7/{label}")
    assert chart.figure == plotly_figure(times, runs, label, unit, revision=f"7/{label}")
    json.dumps(chart.figure)  # plain data, ready for the page's state


def test_charts_do_not_share_their_layout():
    times = np.linspace(0.02, 1.0, 50)
    first = run_chart(times, element_runs(0), "pressure", "Pa", revision="1/pressure")
    second = run_chart(times, element_runs(1), "volume", "", revision="2/volume")
    assert first.figure["layout"]["annotations"][0]["text"] == "pressure [Pa]"
    assert second.figure["layout"]["annotations"][0]["text"] == "volume"
    assert first.figure["layout"]["uirevision"] == "1/pressure"


def test_a_chart_takes_a_few_milliseconds():
    times = np.linspace(0.02, 1.0, 50)
    run_chart(times, element_runs(0), "pressure", "Pa", revision="0")
    begin = time.perf_counter()
    for element in range(10):
        run_chart(times, element_runs(element), "pressure", "Pa", revision=str(element))
    assert (time.perf_counter() - begin) / 10 < 0.02  # plotly's figure objects took 0.03 s and more
