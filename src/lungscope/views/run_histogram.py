"""The histogram of one element's runs at the selected time step, beside the run chart.

It shows how the runs' values spread at one time: bars count the runs per bin, upright on a
value axis of their own, which spans the values at that time step only (the run chart's axis
spans all of them, where the spread at one time can be too small to see). A tick for each run
marks its value and names the run when hovered. Behind them lies the run chart's band at that
time step, its ranges and its line (e.g. the 5–95 % and 25–75 % ranges and the median), and the
run that the 3D view shows, if it shows one, is marked as the run chart draws it.
``histogram_at`` makes the figure from a ``RunChart``; ``add_run_chart`` puts it into the page.
"""

import copy
import math
from itertools import pairwise

import numpy as np

from lungscope.views.run_chart import (
    AXIS,
    MEAN_COLOR,
    MUTED_COLOR,
    PANELS,
    PICKED_COLOR,
    TEXT_COLOR,
    RunChart,
    _data,
    _has_run,
    _panel_title,
    band_color,
)

BAR_COLOR = "#b4b2a9"  # the runs' gray, solid
BAR_WIDTH = 0.88  # of a bin: a gap between the bars
RUG = -0.45  # where the ticks of the runs stand, left of the bars (in runs per bin)
SAME = 1e-9  # values closer than this, relative to their size, are the same: one bin
HISTOGRAM = {  # the layout every histogram shares: one panel, styled as the run chart
    **{key: PANELS[key] for key in ("margin", "font", "paper_bgcolor", "plot_bgcolor", "hoverlabel")},
    "hovermode": "closest",
    "showlegend": False,
    "xaxis": {
        **AXIS, "showgrid": False, "fixedrange": True,
        "title": {"text": "runs per bin", "font": {"size": 11, "color": TEXT_COLOR}},
    },
    "yaxis": {**AXIS, "fixedrange": True},
}


def histogram_at(chart: RunChart, step: int, run: int | None = None, name: str = "") -> dict:
    """The histogram of ``chart``'s runs at time step ``step``: a Plotly figure as plain data.

    The runs with a value at that step are counted in Sturges' number of bins (5 for 12 runs)
    from the lowest to the highest value; where they are all the same, in one bin around it.
    ``run`` (a position among the runs) is marked as ``name``, e.g. "sample 3", as ``figure_at``
    draws it.
    """
    step = min(max(int(step), 0), len(chart.times) - 1)
    layout = copy.deepcopy(HISTOGRAM)
    layout["annotations"] = [_panel_title(f"at t = {chart.times[step]:.2f} s", 1.0)]
    values = chart.runs[:, step]
    has_value = np.isfinite(values)
    if not has_value.any():
        layout["annotations"].append(_note("No run has a value at this time."))
        layout["xaxis"]["range"], layout["yaxis"]["range"] = [0, 1], [0, 1]
        return {"data": [], "layout": layout}
    counted = values[has_value]
    lo, hi = float(counted.min()), float(counted.max())
    if hi - lo > SAME * max(abs(lo), abs(hi)):
        counts, edges = np.histogram(counted, bins=math.ceil(math.log2(len(counted))) + 1, range=(lo, hi))
    else:
        half = 1e-3 * abs(lo) if lo else 1e-3
        counts, edges = np.array([len(counted)]), np.array([lo - half, lo + half])
    width = float(edges[1] - edges[0])
    places = max(chart.digits, _places(width))
    suffix = f" {chart.unit}" if chart.unit else ""
    positions = np.flatnonzero(has_value)
    data = [
        {
            "type": "bar", "orientation": "h", "x": [int(count) for count in counts],
            "y": _data(0.5 * (edges[:-1] + edges[1:])), "width": BAR_WIDTH * width,
            "marker": {"color": BAR_COLOR}, "name": "runs per bin",
            "customdata": [[float(a), float(b)] for a, b in pairwise(edges)],
            "hovertemplate": (
                f"%{{x}} of {len(counted)} runs: %{{customdata[0]:.{places}f}} – "
                f"%{{customdata[1]:.{places}f}}{suffix}<extra></extra>"
            ),
        },
        {
            "type": "scatter", "mode": "markers", "x": [RUG] * len(positions), "y": _data(values[positions]),
            "marker": {"symbol": "line-ew", "size": 12, "line": {"color": MUTED_COLOR, "width": 1.5}},
            "customdata": [int(k) for k in positions], "cliponaxis": False, "name": "each run",
            "hovertemplate": f"run %{{customdata}}: %{{y:.{places}f}}{suffix}<extra></extra>",
        },
    ]
    shapes = _band_at(chart, step)
    if _has_run(chart, run) and np.isfinite(values[run]):
        value = float(values[run])
        shapes.append(_across(value, PICKED_COLOR))
        data.append({
            "type": "scatter", "mode": "markers", "x": [RUG], "y": [value],
            "marker": {"symbol": "line-ew", "size": 12, "line": {"color": PICKED_COLOR, "width": 2.5}},
            "cliponaxis": False, "name": name, "hovertemplate": f"{name}: %{{y:.{places}f}}{suffix}<extra></extra>",
        })
    pad = 0.08 * (edges[-1] - edges[0])
    layout["shapes"] = shapes
    layout["yaxis"] |= {"range": [float(edges[0] - pad), float(edges[-1] + pad)], "hoverformat": f".{places}f"}
    most = int(counts.max())
    layout["xaxis"] |= {"range": [2 * RUG, most + 0.4], "tick0": 0, "dtick": 1 if most <= 8 else None}
    return {"data": data, "layout": layout}


def _band_at(chart: RunChart, step: int) -> list[dict]:
    """The run chart's band at one time step, as shapes behind the bars: its ranges and its line."""
    if chart.band is None:
        return []
    shapes = []
    for depth, part in enumerate(chart.band.ranges):
        low, high = part.lo[step], part.hi[step]
        if np.isfinite(low) and np.isfinite(high):
            shapes.append({
                "type": "rect", "xref": "x domain", "x0": 0, "x1": 1, "yref": "y", "y0": float(low),
                "y1": float(high), "fillcolor": band_color(depth), "line": {"width": 0}, "layer": "below",
            })
    center = chart.band.center[step]
    if np.isfinite(center):
        shapes.append(_across(float(center), MEAN_COLOR))
    return shapes


def _across(value: float, color: str) -> dict:
    """A line across the panel at ``value``, above the bars."""
    return {
        "type": "line", "xref": "x domain", "x0": 0, "x1": 1, "yref": "y", "y0": value, "y1": value,
        "line": {"color": color, "width": 2}, "layer": "above",
    }


def _note(text: str) -> dict:
    """A line of text in the middle of the panel."""
    return {
        "text": text, "xref": "paper", "yref": "paper", "x": 0.5, "y": 0.5, "showarrow": False,
        "font": {"size": 11, "color": MUTED_COLOR},
    }


def _places(width: float) -> int:
    """Decimals that tell apart the edges of bins ``width`` wide."""
    return int(np.clip(math.ceil(-math.log10(width)) + 1, 0, 10)) if width > 0 else 2
