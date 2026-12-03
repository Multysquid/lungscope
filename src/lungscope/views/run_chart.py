"""The plot of one element: every run of a quantity over time, their band and its line.

The chart is a Plotly figure as plain data (lists and dicts) for trame-plotly. Two panels share
the time axis: the values (each run thin and gray, their band, its line in bold) and each run's
difference from that line, where a spread too small to see beside the values shows (pressures
of hundreds of Pa differ by hundredths of a Pa between the runs). The band is one of
``analysis.BANDS``: by default the range from the lowest to the highest run around the mean, or
ranges between quantiles around the median, the inner ones darker. A vertical line marks the
selected time step, and the run the 3D view shows, if it shows one, is drawn bold.
``add_run_chart`` puts the chart into the page; ``run_histogram`` draws the runs' values at the
selected time step beside it.

In the input mode the plot shows an input of the element instead (``sample_chart``): its value
in every sample as a dot, with the mean and a band of one standard deviation around it, and the
picked sample marked.

Plotly lays the two panels out once (``PANELS``); each chart then fills in its traces and titles
as plain data. That is the figure plotly's figure objects would make, without their checks of
every property, which took 30 ms per chart, and 0.1 s for the first one, on every new click.
"""

import copy
import json
import math
from dataclasses import dataclass

import numpy as np
import pyvista as pv
from plotly.subplots import make_subplots
from trame.widgets import html
from trame.widgets import plotly as plotly_widgets

from lungscope.analysis import BANDS, Band, BandRange, Spread, run_spread

DEFAULT_BAND = next(iter(BANDS))  # "min–max"
MEAN_COLOR = "#2a78d6"  # the accent: the band's line (the mean or the median) is the series the chart is about
RUN_COLOR = "rgba(137, 135, 129, 0.55)"  # each run: muted gray, behind the mean
PICKED_COLOR = "#d55e00"  # the run the 3D view shows: apart from the mean's blue, also for color blindness
BAND_COLOR = "rgba(42, 120, 214, 0.12)"  # min–max: a wash of the mean's hue
BAND_COLORS = (BAND_COLOR, "rgba(42, 120, 214, 0.26)")  # a band's ranges from the outside in: inner ones darker
TEXT_COLOR = "#52514e"
MUTED_COLOR = "#898781"
GRID_COLOR = "#e1e0d9"
AXIS_COLOR = "#c3c2b7"
FONT = "Roboto, system-ui, sans-serif"  # the page's font (Vuetify)
PANEL_GAP = 0.17  # vertical space between the panels (fraction of the plot), for a panel title
AXIS = {
    "showgrid": True, "gridcolor": GRID_COLOR, "gridwidth": 1, "zeroline": False, "showline": True,
    "linecolor": AXIS_COLOR, "linewidth": 1, "ticks": "", "automargin": True,
    "tickfont": {"color": MUTED_COLOR, "size": 10},
}


def _panels() -> dict:
    """The layout every chart shares: two panels on one time axis, styled, without titles."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=PANEL_GAP, row_heights=[0.56, 0.44])
    # the unit on every time tick also puts it into the hover header ("0.50 s")
    fig.update_xaxes(**AXIS, hoverformat=".2f", ticksuffix=" s")
    fig.update_yaxes(**AXIS)
    fig.update_xaxes(title={"text": "time", "font": {"size": 11, "color": TEXT_COLOR}}, row=2, col=1)
    fig.update_layout(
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
    )
    layout = json.loads(fig.to_json())["layout"]
    layout.pop("template", None)  # plotly.py's default look: replaced by the settings above
    return layout


PANELS = _panels()
ONE_PANEL = {  # the layout of the chart of an input in every sample: one panel, styled as PANELS
    **{key: PANELS[key] for key in ("margin", "font", "paper_bgcolor", "plot_bgcolor", "hoverlabel")},
    "hovermode": "closest",
    "legend": {**PANELS["legend"], "y": -0.2},
    "xaxis": {**AXIS, "title": {"text": "sample", "font": {"size": 11, "color": TEXT_COLOR}}},
    "yaxis": {**AXIS},
}


@dataclass
class RunChart:
    """The chart of one element and quantity, and what it shows at each time step."""

    figure: dict  # Plotly figure (data and layout) without the time step marker
    times: np.ndarray
    readouts: list[dict]  # per time step: "time" and "items" (label, value) in words
    runs: np.ndarray | None = None  # (realization, time): the values, for a picked run (figure_at)
    center: np.ndarray | None = None  # (time,): the band's line, e.g. their mean
    digits: int = 2  # decimals of the values in words
    unit: str = ""
    band: Band | None = None  # the band drawn around the line, for the histogram beside the chart


def add_run_chart(state_name: str, height: int, mode_bar: bool = True) -> None:
    """The chart's widget: the Plotly figure in state variable ``state_name`` (data and layout).

    Also for the histogram beside it, without Plotly's buttons (``mode_bar`` False).
    """
    with html.Div(style=f"height: {height}px"):
        plotly_widgets.Figure(
            state_variable_name=state_name,
            display_logo=("false",),
            mode_bar_buttons_to_remove=("['select2d', 'lasso2d']",),
            **({} if mode_bar else {"display_mode_bar": ("false",)}),
        )


def element_title(mesh: pv.UnstructuredGrid, element: int, is_unit: bool) -> str:
    """E.g. "Airway 7 · generation 3" or "Terminal unit 18", numbered like the study's entities."""
    number = int(mesh.cell_data["entity_id"][element]) if "entity_id" in mesh.cell_data else element
    if is_unit:
        return f"Terminal unit {number}"
    title = f"Airway {number}"
    if "generation" in mesh.cell_data and int(mesh.cell_data["generation"][element]) >= 0:
        title += f" · generation {int(mesh.cell_data['generation'][element])}"
    return title


def run_chart(times, runs, label: str, unit: str, revision: str, band: str = DEFAULT_BAND) -> RunChart | None:
    """Chart of one element's runs, an array (realization, time); None if no run has a value.

    ``label`` and ``unit`` name the values. ``band`` names the band of ``analysis.BANDS`` drawn
    around its line: by default min–max around the mean. ``revision`` names the element and
    quantity: while it stays the same, Plotly keeps the reader's zoom when the figure is replaced.
    Runs are numbered from 0, like the realizations (and the output folders) of the study.
    """
    times = np.asarray(times, dtype=float)
    runs = np.asarray(runs, dtype=float)
    if not np.isfinite(runs).any():
        return None
    shown = BANDS[band](runs)
    digits = _decimals(run_spread(runs))  # the same decimals for every band
    suffix = f" {unit}" if unit else ""
    value = f"%{{y:.{digits}f}}{suffix}"  # (plotly.js 3.0 ignores a format with a "+" sign flag)
    x, x_runs = _data(times), _data(np.tile(np.append(times, np.nan), len(runs)))
    data = []
    for row, base in ((1, 0.0), (2, shown.center)):
        top = row == 1
        axes = {"xaxis": "x", "yaxis": "y"} if top else {"xaxis": "x2", "yaxis": "y2"}
        joined = np.column_stack([runs - base, np.full(len(runs), np.nan)])
        traces = [
            trace
            for depth, part in enumerate(shown.ranges)
            for trace in _range_edges(part, depth, x, base, value, digits, top)
        ]
        traces += [
            {
                "x": x_runs, "y": _data(joined, digits), "mode": "lines", "connectgaps": False,
                "line": {"color": RUN_COLOR, "width": 1}, "name": "each run", "legendgroup": "runs",
                "showlegend": top, "hoverinfo": "skip",
            },
            {
                "x": x, "y": _data(shown.center - base, digits), "mode": "lines",
                "line": {"color": MEAN_COLOR, "width": 2}, "name": shown.line, "legendgroup": shown.line,
                "showlegend": top,
                **({"hovertemplate": f"{value} · {shown.line}<extra></extra>"} if top else {"hoverinfo": "skip"}),
            },
        ]
        data += [{"type": "scatter", **trace, **axes} for trace in traces]
    layout = copy.deepcopy(PANELS)
    named = f"{label} [{unit}]" if unit else label
    difference = f"each run minus the {shown.line}" + (f" [{unit}]" if unit else "")
    layout["annotations"] = [
        _panel_title(named, layout["yaxis"]["domain"][1]),
        _panel_title(difference, layout["yaxis2"]["domain"][1]),
    ]
    layout["uirevision"] = revision
    readouts = [_readout(shown, step, time, digits, suffix) for step, time in enumerate(times)]
    return RunChart({"data": data, "layout": layout}, times, readouts, runs, shown.center, digits, unit, shown)


def band_color(depth: int) -> str:
    """The fill of a band's range, ``depth`` 0 being the outermost: the inner ones darker."""
    return BAND_COLORS[min(depth, len(BAND_COLORS) - 1)]


def _range_edges(part: BandRange, depth: int, x: list, base, value: str, digits: int, top: bool) -> list[dict]:
    """The two edges of one range of a band, filled between (``depth`` 0: the outermost range).

    An edge that is a run names it when hovered, e.g. "lowest, run 3"; ``base`` is subtracted
    (the band's line, in the lower panel).
    """
    group = "band" if depth == 0 else f"band {depth + 1}"
    edges = []
    for side, (values, edge) in enumerate(((part.lo, part.edges[0]), (part.hi, part.edges[1]))):
        trace = {"x": x, "y": _data(values - base, digits), "mode": "lines", "line": {"width": 0}}
        if part.runs is not None:
            trace["customdata"] = [int(k) for k in part.runs[side]]
            trace["hovertemplate"] = f"{value} · {edge}, run %{{customdata}}<extra></extra>"
        else:
            trace["hovertemplate"] = f"{value} · {edge}<extra></extra>"
        if side == 0:
            trace |= {"name": edge, "legendgroup": group, "showlegend": False}
        else:
            trace |= {
                "fill": "tonexty", "fillcolor": band_color(depth), "name": part.label, "legendgroup": group,
                "showlegend": top,
            }
        edges.append(trace)
    return edges


def figure_at(chart: RunChart, step: int, run: int | None = None, name: str = "") -> dict:
    """The chart's figure with a vertical line at time step ``step``, across both panels.

    ``run`` (a position among the runs) is drawn bold in both panels, as ``name``, e.g.
    "sample 3": the run the 3D view shows.
    """
    t = float(chart.times[min(max(int(step), 0), len(chart.times) - 1)])
    line = {
        "type": "line", "x0": t, "x1": t, "y0": 0, "y1": 1, "layer": "above",
        "line": {"color": TEXT_COLOR, "width": 1},
    }
    shapes = [{**line, "xref": "x", "yref": "y domain"}, {**line, "xref": "x2", "yref": "y2 domain"}]
    data = chart.figure["data"]
    if _has_run(chart, run):
        x, value = _data(chart.times), f"%{{y:.{chart.digits}f}}{' ' + chart.unit if chart.unit else ''}"
        picked = {"type": "scatter", "x": x, "mode": "lines", "line": {"color": PICKED_COLOR, "width": 2.5}}
        data = [
            *data,
            {**picked, "y": _data(chart.runs[run], chart.digits), "name": name, "legendgroup": "picked",
             "hovertemplate": f"{value} · {name}<extra></extra>", "xaxis": "x", "yaxis": "y"},
            {**picked, "y": _data(chart.runs[run] - chart.center, chart.digits), "name": name, "legendgroup": "picked",
             "showlegend": False, "hoverinfo": "skip", "xaxis": "x2", "yaxis": "y2"},
        ]
    return {"data": data, "layout": {**chart.figure["layout"], "shapes": shapes}}


def run_readout(chart: RunChart, step: int, run: int | None = None, name: str = "") -> dict:
    """What the chart shows at time step ``step``, in words; with ``run``, first its value, as ``name``."""
    step = min(max(int(step), 0), len(chart.readouts) - 1)
    readout = chart.readouts[step]
    if not _has_run(chart, run):
        return readout
    value = chart.runs[run][step]
    shown = f"{value:.{chart.digits}f}{' ' + chart.unit if chart.unit else ''}" if np.isfinite(value) else "none"
    return {**readout, "items": [{"label": name, "value": shown}, *readout["items"]]}


def _has_run(chart: RunChart, run) -> bool:
    return chart.runs is not None and isinstance(run, int) and 0 <= run < len(chart.runs)


@dataclass
class SampleChart:
    """The chart of one element's input: its value in every sample, their mean and spread."""

    figure: dict  # Plotly figure (data and layout) without the picked sample
    ids: np.ndarray  # the sample ids, along the x axis
    values: np.ndarray  # the element's value in each sample, NaN where it has none
    spread: Spread  # over the samples: mean, std (ddof = 1), lowest and highest value
    digits: int
    unit: str


def sample_chart(ids, values, label: str, unit: str, revision: str) -> SampleChart | None:
    """Chart of one element's input in every sample, ``values`` (realization,); None if it has none.

    A dot per sample at its value, the mean as a line and a band of one standard deviation (the
    sample standard deviation, ddof = 1) around it. ``label`` and ``unit`` name the input;
    ``revision`` names the element and input: while it stays the same, Plotly keeps the reader's
    zoom when the figure is replaced.
    """
    ids = np.asarray(ids)
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).any():
        return None
    spread = run_spread(values[:, None])
    digits = _decimals(spread)
    mean = float(spread.mean[0])
    std = float(spread.std[0]) if np.isfinite(spread.std[0]) else 0.0  # NaN: a value in one sample only
    suffix = f" {unit}" if unit else ""
    ends = [float(ids.min()) - 0.5, float(ids.max()) + 0.5]
    data = [
        {"x": ends, "y": _data([mean - std] * 2, digits), "mode": "lines", "line": {"width": 0},
         "hoverinfo": "skip", "showlegend": False, "legendgroup": "band"},
        {"x": ends, "y": _data([mean + std] * 2, digits), "mode": "lines", "line": {"width": 0}, "fill": "tonexty",
         "fillcolor": BAND_COLOR, "name": "mean ± std", "legendgroup": "band", "hoverinfo": "skip"},
        {"x": ends, "y": _data([mean] * 2, digits), "mode": "lines", "line": {"color": MEAN_COLOR, "width": 2},
         "name": "mean", "hoverinfo": "skip"},
        {"x": [int(i) for i in ids], "y": _data(values, digits), "mode": "markers", "name": "each sample",
         "marker": {"color": RUN_COLOR, "size": 8},
         "hovertemplate": f"sample %{{x}}: %{{y:.{digits}f}}{suffix}<extra></extra>"},
    ]
    layout = copy.deepcopy(ONE_PANEL)
    layout["xaxis"]["range"] = ends
    if len(ids) <= 20:
        layout["xaxis"]["dtick"] = 1  # a tick for every sample
    layout["annotations"] = [_panel_title(f"{label} [{unit}]" if unit else label, 1.0)]
    layout["uirevision"] = revision
    figure = {"data": [{"type": "scatter", **trace} for trace in data], "layout": layout}
    return SampleChart(figure, ids, values, spread, digits, unit)


def sample_figure_at(chart: SampleChart, pick) -> dict:
    """The chart's figure with the picked sample marked (``pick``: its position); else unmarked."""
    if not isinstance(pick, int) or not 0 <= pick < len(chart.ids):
        return chart.figure
    sample, value = int(chart.ids[pick]), chart.values[pick]
    marker = {
        "type": "scatter", "x": [sample], "y": _data([value], chart.digits), "mode": "markers",
        "marker": {"color": MEAN_COLOR, "size": 13, "line": {"color": "#ffffff", "width": 2}},
        "name": f"sample {sample}", "hoverinfo": "skip",
    }
    line = {
        "type": "line", "x0": sample, "x1": sample, "xref": "x", "y0": 0, "y1": 1, "yref": "y domain",
        "layer": "below", "line": {"color": AXIS_COLOR, "width": 1},
    }
    return {"data": [*chart.figure["data"], marker], "layout": {**chart.figure["layout"], "shapes": [line]}}


def sample_readout(chart: SampleChart, pick) -> dict:
    """What the chart shows for ``pick``, in words: the picked sample's value, then the statistics."""
    suffix = f" {chart.unit}" if chart.unit else ""

    def number(value: float) -> str:
        return f"{value:.{chart.digits}f}" if np.isfinite(value) else "none"

    spread, items = chart.spread, []
    if isinstance(pick, int) and 0 <= pick < len(chart.ids):
        value = chart.values[pick]
        shown = number(value) + (suffix if np.isfinite(value) else "")
        items.append({"label": f"sample {int(chart.ids[pick])}", "value": shown})
    items += [
        {"label": "mean", "value": f"{number(spread.mean[0])}{suffix}"},
        {"label": "std", "value": f"{number(spread.std[0]) if np.isfinite(spread.std[0]) else '–'}{suffix}"},
        {"label": "min–max", "value": f"{number(spread.lo[0])} – {number(spread.hi[0])}{suffix}"},
    ]
    return {"time": "", "items": items}


def _panel_title(text: str, top: float) -> dict:
    """A panel's title, left-aligned just above it (``top``: the panel's upper edge, 0..1)."""
    return {
        "text": text, "xref": "paper", "yref": "paper", "x": 0, "y": top, "xanchor": "left",
        "yanchor": "bottom", "showarrow": False, "font": {"size": 11, "color": TEXT_COLOR},
    }


def _readout(band: Band, step: int, time: float, digits: int, suffix: str) -> dict:
    """What the chart shows at one time step, in words: the band's line, its spreads (e.g. the
    standard deviation) and its ranges from the inside out, e.g. mean, std, min–max."""
    center = band.center[step]
    if not np.isfinite(center):
        return {"time": f"t = {time:.2f} s", "items": [{"label": "value", "value": "none"}]}
    items = [{"label": band.line, "value": f"{center:.{digits}f}{suffix}"}]
    items += [{"label": label, "value": f"{_significant(values[step])}{suffix}"} for label, values in band.spreads]
    items += [
        {"label": part.label, "value": f"{part.lo[step]:.{digits}f} – {part.hi[step]:.{digits}f}{suffix}"}
        for part in reversed(band.ranges)
    ]
    return {"time": f"t = {time:.2f} s", "items": items}


def _decimals(spread: Spread) -> int:
    """Decimals that resolve about a hundredth of the widest spread between the runs."""
    width = np.nanmax(spread.hi - spread.lo)
    scale = width if np.isfinite(width) and width > 0 else 1e-3 * np.nanmax(np.abs(spread.mean))
    if not np.isfinite(scale) or scale <= 0:
        return 2
    return int(np.clip(math.ceil(-math.log10(scale)) + 2, 0, 8))


def _significant(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}g}" if np.isfinite(value) else "–"


def _data(values, digits: int | None = None) -> list:
    """A plain list for the figure: rounded, NaN as None (a gap in a line)."""
    values = np.asarray(values, dtype=float).ravel()
    if digits is not None:
        values = np.round(values, digits + 2)
    return [float(v) if math.isfinite(v) else None for v in values]
