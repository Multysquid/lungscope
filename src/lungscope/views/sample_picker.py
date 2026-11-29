"""The bottom panel of the input mode: which sample's input the scene shows, and how the samples differ.

On the left a table: first the mean and the standard deviation over the samples per element,
then every sample; each row gives that field's lowest, highest and mean value over its elements
and the standard deviation of its values. On the right a chart through the samples in order: a
band from each sample's lowest to its highest value, mean ± std darker inside it, and a dot at
each sample's mean, on a value axis fitted to the input. A sample whose field varies little across
the tree has a narrow band. Clicking a row, or clicking or dragging across the chart, picks what
the scene shows (state ``input_pick``: MEAN, STD or a sample's position); the arrow keys step
through the samples while the chart has the focus.

``sample_panel`` computes the panel's content for one input, as plain data for the page;
``add_sample_picker`` puts the panel into the page.
"""

import math

import numpy as np
from trame.widgets import html
from trame.widgets import vuetify3 as v3
from trame_client.widgets.core import AbstractElement

from lungscope.analysis import FieldSummary, SampledInput, field_summary
from lungscope.views.coloring import nice_ticks
from lungscope.views.run_chart import BAND_COLOR, GRID_COLOR, MEAN_COLOR, MUTED_COLOR
from lungscope.views.scene import MEAN, STD

TABLE_WIDTH = 400  # px
SPREAD_COLOR = "rgba(42, 120, 214, 0.26)"  # mean ± std: the band's hue, darker
PICK_COLOR = "rgba(42, 120, 214, 0.10)"  # behind the picked sample, and its row
PAD = 0.06  # the value axis reaches this fraction of the values' span beyond them
MAX_LABELS = 16  # sample ids under the chart, at most
CHART_TITLE = "Each sample over its elements: lowest to highest value, mean ± std darker, mean as a dot"

# What the page does. The sample under the pointer, from where it is across the chart (the
# element the handler is on); the sample before or after the picked one (from the mean or the
# std: the first sample); and the table scrolled to the picked sample's row (templates know no
# globals such as document).
POINTED = (
    "Math.min(input_panel.chart.count - 1, Math.max(0, Math.floor(($event.clientX - "
    "$event.currentTarget.getBoundingClientRect().left) / $event.currentTarget.clientWidth "
    "* input_panel.chart.count)))"
)
STEP = (
    "(typeof input_pick === 'number' ? Math.min(input_panel.chart.count - 1, Math.max(0, input_pick {sign} 1)) : 0)"
)
SHOW_ROW = (
    "$event.currentTarget.ownerDocument.querySelector('.lungscope-sample-' + input_pick)"
    "?.scrollIntoView({ block: 'nearest' })"
)
PRESS = f"$event.currentTarget.setPointerCapture($event.pointerId); input_pick = {POINTED}; {SHOW_ROW}"
DRAG = f"if ($event.buttons) {{ input_pick = {POINTED}; {SHOW_ROW} }}"

# How the page draws it, in percent of the chart's plot area (see sample_panel).
PICKED = "typeof input_pick === 'number' && input_panel.chart.samples[input_pick]"
_AT = "input_panel.chart.samples[input_pick]"
ROW_STYLE = (
    "{ cursor: 'pointer', fontStyle: typeof row.key === 'number' ? 'normal' : 'italic', "
    f"background: input_pick === row.key ? '{PICK_COLOR}' : undefined }}"
)
PLOT_STYLE = (  # a drag picks samples: it selects no text and scrolls nothing
    "position: relative; flex: 1 1 0; margin: 6px 20px 20px 52px; cursor: pointer; touch-action: none; "
    "user-select: none"
)
GRID_STYLE = f"{{ position: 'absolute', left: 0, right: 0, top: tick.y + '%', borderTop: '1px solid {GRID_COLOR}' }}"
TICK_STYLE = (
    f"position: absolute; right: 100%; padding-right: 8px; transform: translateY(-50%); "
    f"font-size: 10px; color: {MUTED_COLOR}; white-space: nowrap"
)
COLUMN_STYLE = (
    f"{{ position: 'absolute', top: 0, bottom: 0, left: {_AT}.left + '%', width: {_AT}.width + '%', "
    f"background: '{PICK_COLOR}' }}"
)
RANGE_STYLE = (
    f"{{ position: 'absolute', left: {_AT}.x + '%', top: {_AT}.hi + '%', bottom: (100 - {_AT}.lo) + '%', "
    f"width: '2px', marginLeft: '-1px', background: '{MEAN_COLOR}', borderRadius: '1px' }}"
)
DOT_STYLE = (
    "{ position: 'absolute', left: sample.x + '%', top: sample.mean + '%', "
    "width: input_pick === k ? '11px' : '6px', height: input_pick === k ? '11px' : '6px', "
    f"transform: 'translate(-50%, -50%)', borderRadius: '50%', background: '{MEAN_COLOR}', "
    "boxShadow: input_pick === k ? '0 0 0 2px #ffffff' : 'none' }"
)
LABEL_STYLE = (
    "{ position: 'absolute', left: sample.x + '%', top: '100%', transform: 'translateX(-50%)', "
    f"paddingTop: '3px', fontSize: '10px', color: '{MUTED_COLOR}', whiteSpace: 'nowrap', "
    "fontWeight: input_pick === k ? 600 : 400 }"
)
TIP_STYLE = "{ position: 'absolute', top: 0, bottom: 0, left: sample.left + '%', width: sample.width + '%' }"
SVG_STYLE = "position: absolute; inset: 0; width: 100%; height: 100%; overflow: visible; pointer-events: none"


def sample_panel(sampled: SampledInput) -> dict:
    """What the panel shows of one input, as plain data for the page (state ``input_panel``).

    ``title`` names the input and its unit. ``rows`` are the table's rows: ``key`` (what picking
    the row shows: MEAN, STD or the sample's position), ``label``, the field's ``lo``, ``hi``,
    ``mean`` and ``std`` over its elements as text, and a ``tip``. ``chart`` is the chart, in
    percent of its plot area (x from the left, y from the top): ``count`` samples, the ``band``
    (lowest to highest) and the ``spread`` (mean ± std) as SVG polygon points, the ``line``
    through the means, ``samples`` (each with its ``x``, its column's ``left`` and ``width``,
    ``lo``, ``hi``, ``mean``, a ``label`` under the chart, empty where it is left out, and a
    ``tip``) and the ``ticks`` of the value axis (``y``, ``label``).
    """
    count = len(sampled.realizations)
    each = field_summary(sampled.members)
    sizes = np.abs(np.concatenate([each.lo, each.hi]))
    digits = _digits(float(np.nanmax(sizes)) if np.isfinite(sizes).any() else 0.0)
    over = f"over the {count} samples"
    rows = [
        _row(MEAN, "mean", field_summary(sampled.mean.values), 0, digits, f"Each element's mean {over}"),
        _row(STD, "std", field_summary(sampled.std.values), 0, digits, f"Each element's standard deviation {over}"),
    ]
    for k, sample in enumerate(sampled.realizations):
        rows.append(_row(k, str(int(sample)), each, k, digits, f"Sample {int(sample)}"))
    return {
        "title": f"{sampled.name} [{sampled.unit}]" if sampled.unit else sampled.name,
        "rows": rows,
        "chart": _chart(each, sampled.realizations, digits, f" {sampled.unit}" if sampled.unit else ""),
    }


def add_sample_picker(height: int) -> None:
    """The panel in the page, ``height`` px high, for state ``input_panel`` and ``input_pick``."""
    with html.Div(classes="d-flex w-100 py-2", style=f"height: {height}px; gap: 24px"):
        _table(height - 16)
        _chart_view()


def _row(key, label: str, summary: FieldSummary, k: int, digits: int, tip: str) -> dict:
    """A row of the table: the ``k``-th field of ``summary``, as text with ``digits`` decimals."""
    cells = {name: _text(getattr(summary, name)[k], digits) for name in ("lo", "hi", "mean", "std")}
    return {"key": key, "label": label, **cells, "tip": tip}


def _chart(each: FieldSummary, ids, digits: int, suffix: str) -> dict:
    """The chart of the samples' fields (see ``sample_panel``), from their summaries."""
    count = len(ids)
    finite = np.isfinite(each.lo) & np.isfinite(each.hi)
    low, high = (float(each.lo[finite].min()), float(each.hi[finite].max())) if finite.any() else (0.0, 1.0)
    span = high - low or max(abs(high), 1.0)
    bottom, top = low - PAD * span, high + PAD * span

    def y(value: float) -> float:
        return round(float(100.0 * (top - value) / (top - bottom)), 3)

    middle = 0.5 * (low + high)  # where a sample without values is drawn, as a band of no width
    lo, hi = np.where(finite, each.lo, middle), np.where(finite, each.hi, middle)
    mean, std = np.where(finite, each.mean, middle), np.where(finite, each.std, 0.0)
    upper, lower = np.minimum(mean + std, hi), np.maximum(mean - std, lo)  # mean ± std within the band
    x = [round(100.0 * (k + 0.5) / count, 3) for k in range(count)]
    every = math.ceil(count / MAX_LABELS)
    samples = []
    for k, sample in enumerate(ids):
        values = f"{_text(each.lo[k], digits)} to {_text(each.hi[k], digits)}{suffix}"
        samples.append(
            {
                "x": x[k],
                "left": round(100.0 * k / count, 3),
                "width": round(100.0 / count, 3),
                "lo": y(lo[k]),
                "hi": y(hi[k]),
                "mean": y(mean[k]),
                "label": str(int(sample)) if k % every == 0 else "",
                "tip": f"Sample {int(sample)}: {values}, mean {_text(each.mean[k], digits)}, "
                f"std {_text(each.std[k], digits)}",
            }
        )
    return {
        "count": count,
        "band": _polygon(x, [y(v) for v in hi], [y(v) for v in lo]),
        "spread": _polygon(x, [y(v) for v in upper], [y(v) for v in lower]),
        "line": " ".join(f"{a},{y(b)}" for a, b in zip(x, mean, strict=True)),
        "samples": samples,
        "ticks": [{"y": y(value), "label": label} for value, label in nice_ticks(bottom, top)],
    }


def _polygon(x: list, upper: list, lower: list) -> str:
    """SVG polygon points of a band: along its upper edge, then back along its lower edge."""
    points = [*zip(x, upper, strict=True), *reversed(list(zip(x, lower, strict=True)))]
    return " ".join(f"{a},{b}" for a, b in points)


def _digits(largest: float) -> int:
    """Decimals that give the largest value about four significant digits (0.9492, 3.513, 9741)."""
    if not math.isfinite(largest) or largest <= 0:
        return 2
    return int(np.clip(3 - math.floor(math.log10(largest)), 0, 6))


def _text(value: float, digits: int) -> str:
    return f"{value:.{digits}f}" if np.isfinite(value) else "–"


def _table(height: int) -> None:
    """The table of the samples: a row each, after the mean and the standard deviation."""
    with html.Div(style=f"width: {TABLE_WIDTH}px; flex: none; display: flex; flex-direction: column; min-height: 0"):
        html.Div("{{ input_panel.title }}", classes="text-subtitle-2 px-2", style="line-height: 22px")
        with v3.VTable(
            density="compact",
            fixed_header=True,
            hover=True,
            height=f"{height - 22}px",
            style=(
                "--v-table-row-height: 24px; --v-table-header-height: 26px; font-size: 12px; "
                "font-variant-numeric: tabular-nums"
            ),
        ):
            with html.Thead(), html.Tr():
                html.Th("Sample")
                for name in ("min", "max", "mean", "std"):
                    html.Th(name, classes="text-right")
            with (
                html.Tbody(),
                html.Tr(
                    v_for="row in input_panel.rows",
                    key="row.key",
                    title=("row.tip",),
                    classes=("'lungscope-sample-' + row.key",),
                    style=(ROW_STYLE,),
                    click="input_pick = row.key",
                ),
            ):
                html.Td("{{ row.label }}")
                for name in ("lo", "hi", "mean", "std"):
                    html.Td(f"{{{{ row.{name} }}}}", classes="text-right")


def _chart_view() -> None:
    """The chart of the samples, which picks the sample under the pointer while it is pressed."""
    with html.Div(style="flex: 1 1 0; min-width: 0; display: flex; flex-direction: column"):
        html.Div(CHART_TITLE, classes="text-caption", style=f"color: {MUTED_COLOR}; line-height: 22px")
        with html.Div(
            style=PLOT_STYLE,
            raw_attrs=[
                'tabindex="0"',
                'role="slider"',
                'aria-label="Sample"',
                'aria-valuemin="0"',
                ':aria-valuemax="input_panel.chart.count - 1"',
                ":aria-valuenow=\"typeof input_pick === 'number' ? input_pick : undefined\"",
                f'@pointerdown="{PRESS}"',
                f'@pointermove="{DRAG}"',
                f'@keydown.right.prevent="input_pick = {STEP.format(sign="+")}; {SHOW_ROW}"',
                f'@keydown.left.prevent="input_pick = {STEP.format(sign="-")}; {SHOW_ROW}"',
            ],
        ):
            # the value axis: a grid line and a label at each tick
            with html.Div(v_for="(tick, k) in input_panel.chart.ticks", key="k", style=(GRID_STYLE,)):
                html.Div("{{ tick.label }}", style=TICK_STYLE)
            html.Div(v_if=PICKED, style=(COLUMN_STYLE,))  # the picked sample's column
            with html.Svg(raw_attrs=['viewBox="0 0 100 100"', 'preserveAspectRatio="none"'], style=SVG_STYLE):
                AbstractElement("polygon", raw_attrs=[':points="input_panel.chart.band"', f'fill="{BAND_COLOR}"'])
                AbstractElement("polygon", raw_attrs=[':points="input_panel.chart.spread"', f'fill="{SPREAD_COLOR}"'])
                AbstractElement(
                    "polyline",
                    raw_attrs=[
                        ':points="input_panel.chart.line"',
                        'fill="none"',
                        f'stroke="{MEAN_COLOR}"',
                        'stroke-width="1.5"',
                        'stroke-opacity="0.6"',
                        'vector-effect="non-scaling-stroke"',
                    ],
                )
            html.Div(v_if=PICKED, style=(RANGE_STYLE,))  # the picked sample's values, lowest to highest
            with html.Div(v_for="(sample, k) in input_panel.chart.samples", key="k"):
                html.Div(style=(DOT_STYLE,))  # its mean
                html.Div("{{ sample.label }}", v_if="sample.label", style=(LABEL_STYLE,))
                html.Div(title=("sample.tip",), style=(TIP_STYLE,))  # over its column: a tooltip
