"""Colors for the lung model: the "Color by" choices, legends, and fields that change over time.
"""

from dataclasses import dataclass, field

import matplotlib
import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap

from lungscope.views.geometry import surface

SOLID = "Solid color"
SOLID_COLOR = "#2a78d6"
NOT_DEFINED_COLOR = "#c3c2b7"
NOT_DEFINED_LABEL = "not defined for this element"
COLORMAP = "viridis"
DIVERGING_COLORMAP = "coolwarm"  # blue - neutral gray - red, for values on both sides of zero
# One hue from light to dark for a spread such as a standard deviation: light = certain (no
# spread between the runs), dark = uncertain. It is matplotlib's "Oranges" without its
# near-white end, so that the most certain elements still stand out from the background.
UNCERTAINTY_COLORMAP = "lungscope_uncertainty"
UNCERTAINTY_RAMP = ("Oranges", 0.25, 1.0)
MAX_CLASSES = 8  # integer arrays spanning at most this many values get one color per value
# A field's color range spans the values between these quantiles, so that a few extreme elements
# do not wash out the colors of all others; values beyond take the end colors.
RANGE_QUANTILES = (0.01, 0.99)
LOG_SPAN = 100.0  # values of both signs whose sizes span this factor or more are drawn on a log scale
INTERNAL_ARRAYS = {"element_index", "tube_radius", "Normals", "vtkOriginalCellIds", "vtkOriginalPointIds"}
FIELD_ARRAY = "value"  # point array of the geometry that holds a field's values for one time step


def _register_uncertainty_colormap() -> None:
    """Make UNCERTAINTY_COLORMAP known to matplotlib, where PyVista looks colormaps up by name."""
    if UNCERTAINTY_COLORMAP in matplotlib.colormaps:
        return
    name, first, last = UNCERTAINTY_RAMP
    colors = matplotlib.colormaps[name](np.linspace(first, last, 256))
    matplotlib.colormaps.register(LinearSegmentedColormap.from_list(UNCERTAINTY_COLORMAP, colors))


_register_uncertainty_colormap()


def color_options(mesh: pv.UnstructuredGrid) -> list[str]:
    """Names offered in "Color by": solid color plus the scalar cell arrays of the mesh."""
    names = [
        name for name in mesh.cell_data
        if name not in INTERNAL_ARRAYS and np.asarray(mesh.cell_data[name]).ndim == 1
    ]
    return [SOLID, *names]


def not_defined(mesh: pv.UnstructuredGrid, name: str) -> np.ndarray:
    """Elements for which an array has no meaning.

    NaN values, and placeholder zeros: an element type (``block_id``) whose values are all zero
    while other element types have non-zero values, e.g. ``radius`` on terminal units or
    ``elasticity_e`` on airways in 4C's lung input.
    """
    values = np.asarray(mesh.cell_data[name], dtype=float)
    undefined = ~np.isfinite(values)
    if "block_id" in mesh.cell_data and name != "block_id":
        blocks = np.asarray(mesh.cell_data["block_id"])
        for block in np.unique(blocks):
            inside = blocks == block
            if np.all(values[inside] == 0) and np.any(values[~inside] != 0):
                undefined |= inside
    return undefined


def colormap_colors(n: int, cmap: str = COLORMAP) -> list[str]:
    """n colors spread evenly over a colormap (its middle for n = 1), as hex."""
    table = np.asarray(pv.LookupTable(cmap, n_values=256).values)[:, :3]
    picks = [128] if n == 1 else np.rint(np.linspace(0, 255, n)).astype(int)
    return ["#{:02x}{:02x}{:02x}".format(*table[i]) for i in picks]


def _fmt(value: float) -> str:
    return f"{value:.0f}" if float(value).is_integer() else f"{value:.4g}"


def _fmt_range(lo: float, hi: float) -> tuple[str, str]:
    """Labels for the ends of a range, with enough digits to tell them apart (1000.064, 1000.066)."""
    low, high = _fmt(lo), _fmt(hi)
    digits = 4
    while low == high and digits < 15:
        digits += 1
        low, high = f"{lo:.{digits}g}", f"{hi:.{digits}g}"
    return low, high


def nice_ticks(lo: float, hi: float, target: int = 5) -> list[tuple[float, str]]:
    """Tick values on round numbers (steps of 1, 2, 2.5 or 5 x 10^k) within [lo, hi], with labels."""
    raw = (hi - lo) / (target - 1)
    magnitude = 10.0 ** np.floor(np.log10(raw))
    for factor in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = factor * magnitude
        if step >= raw * (1 - 1e-9):
            break
    first = np.ceil(lo / step - 1e-9) * step
    count = int(np.floor((hi - first) / step + 1e-9)) + 1
    decimals = max(0, int(-np.floor(np.log10(step) + 1e-12)) + (1 if factor == 2.5 else 0))
    values = first + step * np.arange(count)
    ticks = [(v, f"{0.0 if abs(v) < 1e-9 * step else v:.{decimals}f}") for v in values]
    if len(ticks) < 2:  # the range is too narrow for round numbers: label its ends
        return list(zip((lo, hi), _fmt_range(lo, hi), strict=True))
    return ticks


@dataclass
class ColorSpec:
    """How one "Color by" choice maps the elements to colors."""

    title: str
    values: np.ndarray | None = None  # per element; None for the solid color
    undefined: np.ndarray | None = None  # per element: shown gray
    lo: float = 0.0
    hi: float = 0.0
    n_classes: int = 0  # > 0: one color per integer from lo to lo + n_classes - 1
    class_colors: list = field(default_factory=list)
    classes: list = field(default_factory=list)  # the values that occur, with their colors


def color_spec(mesh: pv.UnstructuredGrid, name: str) -> ColorSpec:
    if name == SOLID:
        return ColorSpec(SOLID)
    values = np.asarray(mesh.cell_data[name], dtype=float)
    spec = ColorSpec(name, values, not_defined(mesh, name))
    defined = values[~spec.undefined]
    if defined.size == 0:
        return spec
    spec.lo, spec.hi = float(defined.min()), float(defined.max())
    integers = bool(np.all(defined == np.rint(defined)))
    if spec.lo == spec.hi or (integers and spec.hi - spec.lo + 1 <= MAX_CLASSES):
        spec.n_classes = int(spec.hi - spec.lo) + 1 if integers else 1
        spec.class_colors = colormap_colors(spec.n_classes)
        present = np.unique(defined)
        index = (present - spec.lo).astype(int) if integers else np.zeros(len(present), dtype=int)
        spec.classes = [(float(v), spec.class_colors[k]) for v, k in zip(present, index, strict=True)]
    return spec


@dataclass
class Part:
    """A piece of the geometry with the keyword arguments for ``Plotter.add_mesh``."""

    mesh: pv.PolyData
    kwargs: dict


def lookup(spec: ColorSpec) -> dict:
    """How a coloring with values maps them to colors, as ``add_mesh`` keyword arguments.

    Integer classes get one color each, centered on their value; other values run through
    COLORMAP over their range (lo, hi), or over (lo, lo + 1) if no element has a value.
    """
    if spec.n_classes:
        clim = (spec.lo - 0.5, spec.lo + spec.n_classes - 0.5)
        return {"cmap": spec.class_colors, "n_colors": spec.n_classes, "clim": clim}
    return {"cmap": COLORMAP, "clim": (spec.lo, spec.hi if spec.hi > spec.lo else spec.lo + 1.0)}


def lookup_table(cmap, clim: tuple[float, float], n_colors: int = 256) -> pv.LookupTable:
    """The lookup table that ``add_mesh`` makes of ``cmap``, ``n_colors`` and ``clim``; NaN is gray.

    For geometry that keeps its actors while the coloring changes: ``lookup_table(**lookup(spec))``
    colors as ``color_parts`` does, ``field_lookup(field)`` as ``field_style`` does.
    """
    return pv.LookupTable(cmap, n_values=n_colors, scalar_range=clim, nan_color=NOT_DEFINED_COLOR)


def point_values(spec: ColorSpec, element: np.ndarray) -> np.ndarray:
    """A coloring's values at points given by their element, as a new array; NaN where it is not defined."""
    return np.where(spec.undefined, np.nan, spec.values)[element]


def color_parts(spec: ColorSpec, geometry: pv.PolyData | None) -> list[Part]:
    """Split a piece of geometry into a colored part and a gray (not defined) part."""
    style = {"smooth_shading": True, "show_scalar_bar": False}
    if geometry is None or geometry.n_cells == 0:
        return []
    if spec.values is None:
        return [Part(geometry, {**style, "color": SOLID_COLOR})]
    element = np.asarray(geometry.cell_data["element_index"])
    shown = ~spec.undefined[element]
    parts = []
    if shown.any():
        part = surface(geometry.extract_cells(np.flatnonzero(shown)))
        part_values = spec.values[np.asarray(part.cell_data["element_index"])]
        parts.append(Part(part, {**style, "scalars": part_values, "preference": "cell", **lookup(spec)}))
    if not shown.all():
        rest = surface(geometry.extract_cells(np.flatnonzero(~shown)))
        parts.append(Part(rest, {**style, "color": NOT_DEFINED_COLOR}))
    return parts


def color_legend(spec: ColorSpec, cmap: str = COLORMAP) -> dict | None:
    """Legend for the page: a horizontal color bar (gradient or one block per value) with ticks."""
    if spec.values is None:
        return None
    legend = {"title": spec.title, "gradient": None, "steps": [], "ticks": [], "items": []}
    if spec.n_classes:
        n = len(spec.classes)
        legend["steps"] = [{"color": color} for _, color in spec.classes]
        legend["ticks"] = [
            {"pos": 100 * (k + 0.5) / n, "label": _fmt(value)} for k, (value, _) in enumerate(spec.classes)
        ]
    elif (~spec.undefined).any():
        legend["gradient"] = f"linear-gradient(to right, {', '.join(colormap_colors(11, cmap))})"
        legend["ticks"] = [
            {"pos": 100 * (value - spec.lo) / (spec.hi - spec.lo), "label": label}
            for value, label in nice_ticks(spec.lo, spec.hi)
        ]
    if spec.undefined.any():
        legend["items"].append({"color": NOT_DEFINED_COLOR, "label": NOT_DEFINED_LABEL})
    return legend


@dataclass
class EndField:
    """A quantity known at both ends of every element and at every time step, like pressure.

    It is drawn smoothly: along an airway the color runs linearly from the value at its first end
    to the value at its last end, so it is continuous through the joints. A terminal unit shows
    the value at its first end, its entrance, over its whole length: its last end is not further
    down the tree but on the far side of its alveolar volume, where a boundary pressure acts.
    A quantity of a whole element (like the pressure drop across it) has start == end, so every
    element gets one color. NaN means "not defined for this element" and is drawn gray.

    The colors span either the range of all time steps (``lo``, ``hi``), the same at every step,
    or that of the shown step (``step_lo``, ``step_hi``), which shows how the values differ
    across the tree at that step even where they change much more over time, as a pressure does
    over a breath. On a log scale (``log_from``, see ``scaled``) the colors follow the size of a
    value rather than the value itself.
    """

    title: str
    start: np.ndarray  # (time, element): value at each element's first end
    end: np.ndarray  # (time, element): value at its last end
    lo: float  # color range over all time steps
    hi: float
    cmap: str = COLORMAP
    step_lo: np.ndarray | None = None  # (time,): color range of each time step; None: lo, hi at every step
    step_hi: np.ndarray | None = None
    log_from: float | None = None  # a symmetric log scale, linear within ±log_from; None: a linear scale
    unit: str = ""


def element_positions(
    piece: pv.PolyData, mesh: pv.UnstructuredGrid, at_start: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """For every point of a piece of geometry: its element, and its position along that element.

    The position is 0 at the element's first end and 1 at its last one: the point projected onto
    the line between them, clipped. With ``at_start`` every point gets 0.
    """
    element = np.rint(piece.cell_data_to_point_data()["element_index"]).astype(int)
    if at_start:
        return element, np.zeros(piece.n_points)
    ends = _cell_ends(mesh)[element]
    axis = ends[:, 1] - ends[:, 0]
    along = np.einsum("ij,ij->i", np.asarray(piece.points) - ends[:, 0], axis)
    length2 = np.einsum("ij,ij->i", axis, axis)
    return element, np.clip(along / np.where(length2 > 0, length2, 1.0), 0.0, 1.0)


def end_field_values(field: EndField, step: int, element: np.ndarray, position: np.ndarray) -> np.ndarray:
    """A field's values at points given by element and position, for one time step.

    They run linearly from the value at the element's first end to the value at its last end,
    and are exactly these values at positions 0 and 1; NaN where either end has no value.
    """
    start, end = field.start[step, element], field.end[step, element]
    return (1.0 - position) * start + position * end


def log_scale_from(sizes: np.ndarray) -> float | None:
    """Where a symmetric log scale for values of these sizes (absolute values) turns linear.

    A power of ten at or below the smallest 5 % of the non-zero sizes, if the largest 1 % are
    LOG_SPAN times larger or more: on a linear scale most values would then share the color of
    zero. None if a linear scale shows them well enough.
    """
    sizes = np.asarray(sizes, dtype=float)
    sizes = sizes[np.isfinite(sizes) & (sizes > 0)]
    if sizes.size == 0:
        return None
    small, large = np.quantile(sizes, [0.05, 0.99])
    if large < LOG_SPAN * small:
        return None
    return float(10.0 ** np.floor(np.log10(small)))


def scaled(field: EndField, values) -> np.ndarray:
    """Values as a field's lookup table takes them: unchanged on a linear scale.

    On a log scale sign(v) · log10(1 + |v| / log_from): nearly linear within ±log_from, and one
    more for every tenfold size beyond, on both sides of zero.
    """
    values = np.asarray(values, dtype=float)
    if field.log_from is None:
        return values
    return np.sign(values) * np.log10(1.0 + np.abs(values) / field.log_from)


def field_range(field: EndField, step: int | None = None) -> tuple[float, float]:
    """A field's color range in its own values: that of time step ``step``, or of all steps (None).

    A step without values takes the range of all steps; a range without width is widened by one,
    around zero for a range centered on zero.
    """
    lo, hi = field.lo, field.hi
    if step is not None and field.step_lo is not None:
        step_lo, step_hi = float(field.step_lo[step]), float(field.step_hi[step])
        if np.isfinite(step_lo) and np.isfinite(step_hi):
            lo, hi = step_lo, step_hi
    if not (np.isfinite(lo) and np.isfinite(hi)):
        lo = hi = 0.0
    if hi > lo:
        return float(lo), float(hi)
    return (lo - 1.0, hi + 1.0) if lo == -hi else (float(lo), lo + 1.0)


def drawn_values(field: EndField, step: int, element: np.ndarray, position: np.ndarray) -> np.ndarray:
    """What the geometry draws of a field at one time step: ``end_field_values``, ``scaled``."""
    return scaled(field, end_field_values(field, step, element, position))


def _drawn_range(field: EndField, step: int | None) -> tuple[float, float]:
    lo, hi = scaled(field, field_range(field, step))
    return float(lo), float(hi)


def field_style(field: EndField, step: int | None = None) -> dict:
    """``add_mesh`` keyword arguments for geometry colored by a field (point array FIELD_ARRAY).

    The colors span the range of time step ``step``, or that of all steps (None).
    """
    return {
        "scalars": FIELD_ARRAY,
        "preference": "point",
        "cmap": field.cmap,
        "clim": _drawn_range(field, step),
        "nan_color": NOT_DEFINED_COLOR,
        "smooth_shading": True,
        "show_scalar_bar": False,
    }


def field_lookup(field: EndField, step: int | None = None) -> pv.LookupTable:
    """The lookup table of a field: its colormap over its range, gray for NaN (as field_style)."""
    return lookup_table(field.cmap, _drawn_range(field, step))


def log_ticks(log_from: float, lo: float, hi: float, per_side: int = 3) -> list[dict]:
    """Ticks of a symmetric log scale over [lo, hi] (see ``scaled``), positions in % of the bar.

    Zero and the powers of ten above ``log_from``, at most ``per_side`` on each side (every other
    power, from the largest down, where more would fit); the ends of the range where no power fits.
    """

    def at(value: float) -> float:
        return float(np.sign(value) * np.log10(1.0 + abs(value) / log_from))

    top = max(abs(lo), abs(hi))
    first = round(float(np.log10(log_from))) + 1
    last = int(np.floor(np.log10(top) + 1e-9)) if top > 0 else first - 1
    exponents = list(range(first, last + 1))
    while len(exponents) > per_side:
        exponents = exponents[::-2][::-1]
    powers = [10.0**k for k in exponents]
    values = [v for v in (*(-p for p in reversed(powers)), 0.0, *powers) if lo <= v <= hi]
    if len(values) < 2:
        values = [lo, 0.0, hi] if lo < 0 < hi else [lo, hi]
    a, b = at(lo), at(hi)
    return [{"pos": 100 * (at(v) - a) / (b - a), "label": _fmt(v)} for v in values]


def field_legend(field: EndField, step: int | None = None) -> dict | None:
    """Legend of a field: a gradient over its range, that of ``step`` or of all steps (None).

    With ticks, and gray for no values; on a log scale ticks at powers of ten and a ``note`` on
    the scale. ``over_time`` marks the legend of a field, whose range can follow the time step.
    """
    lo, hi = field_range(field, step)
    undefined = np.isnan(field.start).all(axis=0) & np.isnan(field.end).all(axis=0)
    legend = color_legend(ColorSpec(field.title, np.zeros(len(undefined)), undefined, lo, hi), field.cmap)
    if field.log_from is not None:
        if legend["ticks"]:
            legend["ticks"] = log_ticks(field.log_from, lo, hi)
        unit = f" {field.unit}" if field.unit else ""
        legend["note"] = f"Logarithmic scale, linear within ±{_fmt(field.log_from)}{unit}."
    legend["over_time"] = True
    return legend


def _cell_ends(mesh: pv.UnstructuredGrid) -> np.ndarray:
    """First and last point of every cell, (cells, 2, 3)."""
    offsets = np.asarray(mesh.cell_offsets)
    connectivity = np.asarray(mesh.cell_connectivity)
    points = np.asarray(mesh.points, dtype=float)
    return np.stack([points[connectivity[offsets[:-1]]], points[connectivity[offsets[1:] - 1]]], axis=1)
