"""The 3D scene of a lung model: airway tree, terminal units and the lung surface around them.

``LungScene`` holds the PyVista plotter and draws the scene for the selections the app hands
it: the coloring (``show``), the time step (``paint``), the value window and the dynamic color
range (``set_window``, ``set_dynamic``), which parts are visible, and which element a click hits
(``element_at``). In the input mode it shows an input that differs between the samples instead
(``show_input``): one sample's values, or their mean or standard deviation per element; a new
sample is drawn as a new time step is. ``add_scene_view`` puts the scene into the page.

A large tree is drawn as an overview (see ``overview``) whose actors are made once: a new
coloring or time step only gives them new values and a new lookup table, so their points and
normals stay the same objects, and the browser view gets only the new values. Its lines are too
thin to be hit by a line of sight, so a click on it is picked in pixels of the view (see
``picking``). A smaller tree is drawn whole, and a new coloring makes its actors anew.

The terminal units are spheres in every tree (see ``spheres``), made once: each hangs on its
airway's tip, in the coloring's color at the unit's entrance, and its size follows the unit's
expansion at the shown time step, of the run the coloring shows (the mean, or one sample).

A value window shows only the elements whose values reach into it. Parts colored point by point
(the overview's, and a tree's drawn whole that a quantity over time colors) keep their points
and values and draw the cells of the shown elements only (``DrawnCells``), anew whenever the
window or, for a quantity over time, the time step changes; a part left without cells is hidden.
A tree drawn whole in a constant coloring is drawn anew. A terminal unit that the window hides
gets radius 0. Hidden elements cannot be picked.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pyvista as pv
from trame.widgets import html
from trame_pyvista.ui import get_viewer, plotter_ui

from lungscope.analysis import SampledInput, TimeQuantity, quantile_range
from lungscope.analysis.quantities import EXPANSION
from lungscope.views.coloring import (
    COLORMAP,
    DIVERGING_COLORMAP,
    FIELD_ARRAY,
    RANGE_QUANTILES,
    SOLID_COLOR,
    UNCERTAINTY_COLORMAP,
    EndField,
    _fmt_range,
    color_legend,
    color_options,
    color_parts,
    color_spec,
    drawn_values,
    dynamic_range,
    element_positions,
    element_values,
    field_dynamic_range,
    field_legend,
    field_lookup,
    field_range,
    field_style,
    field_values,
    log_scale_from,
    lookup,
    lookup_table,
    point_values,
    shown_elements,
    window_values,
)
from lungscope.views.geometry import (
    DrawnCells,
    build_geometry,
    is_line_mesh,
    mesh_nodes,
    tube_radii,
    unit_mask,
)
from lungscope.views.lung_shape import (
    LUNG_COLOR,
    LUNG_OPACITY,
    Tree,
    analyse_tree,
    front_view,
    lung_surface,
)
from lungscope.views.overview import (
    LINE_WIDTH,
    build_overview,
    is_large,
    overview_note,
)
from lungscope.views.picking import (
    ElementPicker,
    TreePicker,
    ViewPoint,
    click_ray,
    pointer_view,
    remote_view,
)
from lungscope.views.rendering import images_only_in_server_rendering
from lungscope.views.spheres import (
    SMALLEST,
    SphereSizes,
    UnitSpheres,
    largest_radius,
    sphere_colors,
)
from lungscope.views.update_order import UpdatesInOrder
from lungscope.views.updates import changes_only

BACKGROUND = "#fcfcfb"
DEFAULT_COLOR_BY = "generation"
CONSTANT, CHANGING, UNCERTAIN = "Constant over time", "Changing over time", "Uncertain and changing over time"
ONE_SAMPLE = "One sample, changing over time"  # the "Color by" group of one run's values (see set_run)
RUN_FIELDS_KEPT = 4  # the fields of so many (coloring, sample) pairs are kept, for going back and forth
DRAG = 5  # pixels: a pointer that moved further between press and release rotated the view
POINTER_IN_VIEW = (  # where a pointer event is in the view: CSS pixels from its top left, the view's size, and
    # the device pixels per CSS pixel (the event's view is the window)
    "(box => [$event.clientX - box.left, $event.clientY - box.top, box.width, box.height, "
    "($event.view && $event.view.devicePixelRatio) || 1])"
    "($event.currentTarget.getBoundingClientRect())"
)
OVERVIEW_PARTS = (  # the parts of an overview: group (for the visibility switches), name, add_mesh style
    ("airways", "tubes", {"smooth_shading": True}),  # with the normals that build_overview computed
    ("airways", "lines", {"line_width": LINE_WIDTH, "lighting": False}),
)
MEAN, STD = "mean", "std"  # what of an input the input mode shows, besides a sample's position
SIZES_ONLY = {  # a legend without colors to explain (the solid color), for the sizes of the spheres alone
    "title": "",
    "gradient": None,
    "steps": [],
    "ticks": [],
    "items": [],
    "range": None,
    "classes": [],
    "dynamic": False,
    "zoomed": False,
    "log_from": None,
}


@dataclass(frozen=True)
class InputColors:
    """How an input that differs between the samples is drawn: one sample, their mean, their spread.

    Each is a field (``EndField``) whose steps are not time steps: ``samples`` has one step per
    sample, ``mean`` and ``std`` one step each. Over all samples, the mean's colors span the
    samples' values, so that a color means the same value in the mean as in every sample.
    """

    samples: EndField
    mean: EndField
    std: EndField  # from zero up, in the uncertainty colormap

    def at(self, pick) -> tuple[EndField, int]:
        """The field and its step that show ``pick``: MEAN, STD, or a sample's position."""
        if pick == MEAN:
            return self.mean, 0
        if pick == STD:
            return self.std, 0
        return self.samples, int(pick)


class LungScene:
    """The 3D scene of one lung model, and the quantities it can show over time.

    ``mesh`` is the line mesh to draw (``entity_mesh`` of a study, or a mesh file). ``times``
    (output times in s) and ``quantities`` (values per element and time, in entity order) come
    from a study; quantities are only offered with at least two output times. ``lung`` is the
    lung surface around the tree in mesh coordinates, e.g. ``lobe_surface`` of lobe masks;
    without it, the illustrative lung of ``lung_surface`` is drawn. ``overview`` tells whether the
    tree is drawn as an overview (``build_overview``, for a mesh of LINE cells) or whole; by
    default a large tree (``is_large``) is drawn as an overview. The scene starts colored by
    DEFAULT_COLOR_BY (or the first choice), seen from the front and framed on all that is drawn;
    an overview is framed on the tree alone, without the lung. The colors start with the dynamic
    range (``dynamic``, see ``set_dynamic``): a quantity over time takes the color range of the
    shown time step. ``legend`` is the legend of what is shown.

    Each quantity over time that is a mean over the runs and carries every run's values also gives
    a "One sample" choice, "<name> (sample)" for "<name> (mean)" (``runs``): the values of one run,
    ``run_pick`` (its position; see ``set_run``), drawn like the mean. ``samples`` are the runs'
    sample ids, for the legend ("sample 3"); by default their positions.

    ``inputs`` are the inputs that differ between the samples (from a study), which the input
    mode shows (``show_input``). They are no "Color by" choices: a mesh array of the same name,
    such as the mean radius the tree is drawn with, is no choice there. The dynamic range is set
    apart for them and starts off: an input's colors span the values of all samples.
    """

    def __init__(
        self,
        mesh: pv.UnstructuredGrid,
        times: Sequence[float] | np.ndarray | None = None,
        quantities: Sequence[TimeQuantity] = (),
        lung: pv.PolyData | None = None,
        overview: bool | None = None,
        inputs: Sequence[SampledInput] = (),
        samples: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        self.mesh = mesh
        self.times = np.zeros(0) if times is None else np.asarray(times, dtype=float)
        self.units = unit_mask(mesh)  # which elements are terminal units
        tree = analyse_tree(mesh)  # once, for the front view, the lung and the overview; None if no tree
        over_time = len(self.times) > 1
        self.fields = {q.name: _field(q, self.units) for q in quantities} if over_time else {}
        # the quantities that carry every run's values, for the plot of one element
        self.charted = {q.name: q for q in quantities if q.members is not None} if over_time else {}
        # the "One sample" choices: one run of a mean that carries every run's values
        self.runs = {_one_sample(name): q for name, q in self.charted.items() if not q.uncertain}
        count = next((len(q.members) for q in self.runs.values()), 0)
        self.samples = np.arange(count) if samples is None else np.asarray(samples)
        self.run_pick = 0  # the run the "One sample" choices show, by its position
        self._run_fields = {}  # their fields, by (choice, position): the last RUN_FIELDS_KEPT
        self._run_ranges = {}  # their whole color range over all runs, by choice
        self.inputs = {sampled.name: sampled for sampled in inputs}
        self._input_colors = {name: _input_colors(sampled, self.units) for name, sampled in self.inputs.items()}
        constant = [name for name in color_options(mesh) if name not in self.inputs]
        self.options = [*constant, *self.fields, *self.runs]
        self.groups = [{"title": CONSTANT, "items": constant}]  # the "Color by" choices, by group
        if over_time:
            self.groups += [
                {"title": CHANGING, "items": [q.name for q in quantities if not q.uncertain]},
                {"title": ONE_SAMPLE, "items": list(self.runs)},
                {"title": UNCERTAIN, "items": [q.name for q in quantities if q.uncertain]},
            ]
        if overview is None:
            overview = is_large(mesh)
        self.overview = build_overview(mesh, tree) if overview else None  # None: the tree is drawn whole
        self._note = None if self.overview is None else overview_note(self.overview)  # for the legend
        if self.overview is None:
            self.pieces = (("airways", build_geometry(mesh).airways),)
            self.picker = ElementPicker(dict(self.pieces)) if self.charted or self.inputs else None
        else:
            self.pieces = ()  # the overview's parts are drawn once, by _add_overview
            self.picker = TreePicker.of(self.overview) if self.charted or self.inputs else None
        # the terminal units' spheres, and how large they are drawn; None without terminal units
        self.spheres, self.sizes = self._unit_spheres(quantities if over_time else ())
        self.has_units = self.spheres is not None
        self.units_visible = self.has_units

        self.plotter = pv.Plotter(off_screen=True)
        self.plotter.set_background(BACKGROUND)
        # No depth peeling: on the CPU renderer (llvmpipe) it drops translucent surfaces such as the
        # lung entirely, and the light, uniform lung surfaces do not need it.
        self._actors = {"airways": []}
        if self.spheres is not None:
            self.plotter.add_actor(self.spheres.actor, reset_camera=False, render=False)
        # parts colored point by point: (actor, drawn mesh, element and position per point); the
        # overview's parts, or those of a tree drawn whole that a field colors
        self._painted = []
        self._cells = {}  # the DrawnCells of each painted actor
        self._field = None
        self._spec = None  # the ColorSpec of a constant coloring
        self._step = 0
        self._window = None  # the values the value window spans; None: every element is shown
        self._shown = None  # per element: which ones the value window shows; None: all
        self._table = None  # the painted parts' lookup table: (coloring, range) it was made for
        self._clim = None  # the values the colors span now; None: the coloring's own range
        self._drawn = None  # a tree drawn whole: for which (shown, range) its parts were made
        # what the shown field's steps are: "time" steps (show, paint) or "samples" (show_input)
        self._over = "time"
        self._sample = 0  # the shown step of an input's field: a sample's position, or 0
        # whether the colors span the values drawn now (see set_dynamic), for each kind of field
        self._dynamic = {"time": True, "samples": False}
        self.input_by = None  # the input shown by show_input, and which of it (MEAN, STD or a position)
        self.input_pick = None
        if self.overview is not None:
            self._add_overview()
        self.color_by = DEFAULT_COLOR_BY if DEFAULT_COLOR_BY in self.options else self.options[0]
        self.legend = None
        self.show(self.color_by)
        self.lung_actor = None
        if lung is None and tree is not None:
            lung = lung_surface(mesh, tree=tree)
        if lung is not None:
            self.lung_actor = self.plotter.add_mesh(
                lung, color=LUNG_COLOR, opacity=LUNG_OPACITY, smooth_shading=True, show_scalar_bar=False
            )
            self.lung_actor.SetPickable(False)  # clicks go through the lung to the airways inside
        self.has_lung = self.lung_actor is not None
        self._front_camera(tree, self._bounds())

    @property
    def changes_over_time(self) -> bool:
        """Whether the shown coloring changes with the time step."""
        return self._field is not None and self._over == "time"

    @property
    def sizes_over_time(self) -> bool:
        """Whether the terminal units' spheres change their size with the time step."""
        return self.sizes is not None and self.sizes.follow_expansion

    @property
    def dynamic(self) -> bool:
        """Whether the colors span the values drawn now (see ``set_dynamic``): for an input in the
        input mode, which has its own setting, else for the "Color by" choices."""
        return self._dynamic[self._over]

    def show(self, name: str) -> dict | None:
        """Color the airways and terminal units by one "Color by" choice; returns its legend.

        A quantity over time is drawn at the current time step (see ``paint``). The value window
        opens to the whole range again; the dynamic range stays on or off. The overview of a large
        tree keeps its actors (see ``_recolor``), and its legend notes what it draws as lines
        (``note``). The terminal units' spheres take the coloring's colors, and the expansion of the
        run it shows as their size (see ``_size_run``).
        """
        self._over = "time"
        self.color_by = name
        self._field = self._run_field(name) if name in self.runs else self.fields.get(name)
        self._spec = None if self._field is not None else color_spec(self.mesh, name)
        self._window = None
        self._table = None
        if self.overview is None:
            self._clear()
            if self._field is not None:
                self._add_field_parts()
        else:
            self._recolor()
        if self._field is not None:
            self._paint_values()
        self._update()
        return self.legend

    def set_run(self, position: int) -> dict | None:
        """Pick the run that the "One sample" choices show, by its position among the samples.

        Returns the legend where such a choice is shown, else None: the pick waits for the next
        one. Another run is drawn as another time step is: the value window stays.
        """
        self.run_pick = min(max(int(position), 0), max(len(self.samples) - 1, 0))
        if self._over != "time" or self.color_by not in self.runs:
            return None
        self._field = self._run_field(self.color_by)
        self._paint_values()
        self._update()
        return self.legend

    def _run_field(self, name: str) -> EndField:
        """The field of a "One sample" choice for the picked run; the last RUN_FIELDS_KEPT are kept.

        Its whole color range is that of all runs (``_run_range``): the slider of the value window
        spans the same values for every run, and without the dynamic range a color means the same
        value in every run. With it, the colors span the shown run's values at the shown step.
        """
        key = (name, self.run_pick)
        if key not in self._run_fields:
            quantity = self.runs[name]
            start, end = quantity.run(self.run_pick)
            unit = f" [{quantity.unit}]" if quantity.unit else ""
            label = f"{quantity.member_label}{unit}, sample {int(self.samples[self.run_pick])}"
            field = _end_field(label, start, end, self.units, quantity.signed, unit=quantity.unit)
            lo, hi, log_from = self._run_range(name)
            if len(self._run_fields) >= RUN_FIELDS_KEPT:
                self._run_fields.pop(next(iter(self._run_fields)))  # the oldest
            self._run_fields[key] = replace(field, lo=lo, hi=hi, log_from=log_from)
        return self._run_fields[key]

    def _run_range(self, name: str) -> tuple:
        """The whole color range of a "One sample" choice over all runs, once: from the lowest to the
        highest end of the runs' own ranges (each between the quantiles RANGE_QUANTILES)."""
        if name not in self._run_ranges:
            quantity = self.runs[name]
            fields = [_end_field("", *quantity.run(k), self.units, quantity.signed) for k in range(len(self.samples))]
            logs = [field.log_from for field in fields if field.log_from is not None]
            self._run_ranges[name] = (
                float(np.nanmin([field.lo for field in fields])),
                float(np.nanmax([field.hi for field in fields])),
                min(logs) if logs else None,
            )
        return self._run_ranges[name]

    def show_input(self, name: str, pick) -> dict | None:
        """Color the tree by an input that differs between the samples (``inputs``); returns its legend.

        ``pick`` is a sample's position (a row of ``inputs[name].members``), MEAN or STD: that
        sample's values, or their mean or standard deviation over the samples per element. Such a
        coloring does not change over time. Another sample of the same input is drawn as a new
        time step is: the value window stays, and a tree drawn whole keeps its actors. Another input,
        or its mean or spread, is a new coloring: the value window opens to its whole range again.
        The overview always keeps its actors.
        """
        field, step = self._input_colors[name].at(pick)
        self._over, self._sample = "samples", step
        self.input_by, self.input_pick = name, pick
        if field is not self._field:
            self._field, self._spec = field, None
            self._window = None
            self._table = None
            if self.overview is None:
                self._clear()
                self._add_field_parts()
        self._paint_values()
        self._update()
        return self.legend

    def paint(self, step: int) -> dict | None:
        """Put the shown quantity's values of time step ``step`` on the geometry.

        Every step gets a new array instead of overwriting the old one: the browser caches arrays
        by a hash of their content and fetches them later, and the server answers from the array
        object the hash was made for, so an array must not change after it was sent. A value
        window shows the elements whose values of this step reach into it, and the dynamic range
        spans the values of this step: returns the legend where that changed it, else None. While
        a coloring that does not change over time is shown, such as an input (``show_input``), the
        step only sizes the terminal units' spheres (``sizes_over_time``); in the input mode the
        legend names the step they show.
        """
        self._step = int(step)
        if not self.changes_over_time:
            self._draw_units()
            return self._resize_legend()
        self._paint_values()
        if self._window is None and not self.dynamic:
            self._draw_units()
            return None
        before = self.legend
        self._update()
        return self.legend if self.legend != before else None

    def set_window(self, window) -> dict | None:
        """Show only the elements whose values reach into a value window; returns the legend, or
        None if nothing changed.

        ``window`` is [first, last] as the legend's slider gives it (see ``color_legend`` and
        ``field_legend``): values, on a log scale in the bar's units, or for one block per value
        the index of the first and last block shown. A window over the whole range shows every
        element, also those for which the coloring is not defined; an end of the slider leaves
        that side open (see ``window_values``).
        """
        values = window_values(self.legend, window)
        if values == self._window:
            return None
        self._window = values
        return self.legend if self._update() else None

    def is_window(self, window) -> bool:
        """Whether a value window (as for ``set_window``) is the one the scene shows."""
        return window_values(self.legend, window) == self._window

    def set_dynamic(self, dynamic: bool) -> dict | None:
        """Turn the dynamic range on or off; returns the legend, or None if nothing changed.

        With the dynamic range the colors span the values drawn now: those of the shown elements,
        at this time step, within the value window; for a quantity over time between the quantiles
        RANGE_QUANTILES, as ``field_range`` takes them for a step. A spread still starts at zero,
        values of both signs stay centered on zero, blocks of one color per value keep their
        colors. Without it, the colors span the coloring's whole range, the same at every step.
        It is set for what is shown: the "Color by" choices, or in the input mode the inputs, where
        it spans the shown sample's values, or without it those of all samples.
        """
        dynamic = bool(dynamic)
        if dynamic == self.dynamic:
            return None
        self._dynamic[self._over] = dynamic
        return self.legend if self._update() else None

    def _set_legend(self, legend: dict | None) -> dict | None:
        """Make ``legend`` the scene's legend, with the overview's note after its own and the sizes
        of the terminal units' spheres (``size``, see ``_size_legend``); returns it. Without colors
        to explain (the solid color), the legend explains the sizes alone, where they follow the
        expansion."""
        if legend is not None and self._note is not None:
            legend = {**legend, "note": " ".join(filter(None, (legend.get("note"), self._note)))}
        size = self._size_legend()
        if size is not None:
            legend = {**(legend or SIZES_ONLY), "size": size}
        self.legend = legend
        return legend

    def _size_legend(self) -> dict | None:
        """What the spheres' sizes show (see ``SphereSizes``): the expansion, of which run, and the
        values the smallest and the largest size stand for; None where they follow no expansion.

        The input mode has no time bar, so there the legend names the time step the sizes show.
        """
        if not self.sizes_over_time:
            return None
        run = self._size_run()
        which = f"mean of {len(self.samples)} samples" if run is None else f"sample {int(self.samples[run])}"
        title = f"Sphere size: {EXPANSION}, {which}"
        if self._over == "samples" and self._step < len(self.times):
            title += f", at t = {self.times[self._step]:.2f} s"
        small, large = _fmt_range(self.sizes.lo, self.sizes.hi)
        return {"title": title, "small": f"≤ {small}", "large": f"≥ {large}", "ratio": SMALLEST}

    def _resize_legend(self) -> dict | None:
        """Bring the legend's entry of the spheres' sizes up to date; returns the legend where that
        changed it (in the input mode, it names the time step), else None."""
        if self.legend is None or "size" not in self.legend:
            return None
        size = self._size_legend()
        if size == self.legend["size"]:
            return None
        self.legend = {**self.legend, "size": size}
        return self.legend

    def _size_run(self) -> int | None:
        """The run whose expansion sizes the spheres, by its position; None for the mean of the runs.

        That is the run the scene shows: in the input mode the sample of an input (its mean and
        spread: the mean), else the run of a "One sample" choice; the mean for any other coloring.
        """
        if self._over == "samples":
            run = None if self.input_pick in (MEAN, STD) else int(self.input_pick)
        else:
            run = self.run_pick if self.color_by in self.runs else None
        return run if run is not None and 0 <= run < len(self.samples) else None

    def _input_legend(self, legend: dict | None) -> dict | None:
        """The legend of an input in the input mode: which sample, or the mean or spread over them.

        ``over_samples`` marks it, so that the dynamic range speaks of samples, not time steps.
        """
        if legend is None:
            return None
        legend = {key: value for key, value in legend.items() if key != "over_time"}
        legend["over_samples"] = True
        if self.input_pick not in (MEAN, STD):
            sampled = self.inputs[self.input_by]
            unit = f" [{sampled.unit}]" if sampled.unit else ""
            legend["title"] = f"{sampled.name}{unit}, sample {int(sampled.realizations[int(self.input_pick)])}"
        return legend

    def set_units_visible(self, visible: bool) -> None:
        self.units_visible = bool(visible)
        self._set_visibility()

    def set_lung_visible(self, visible: bool) -> None:
        if self.lung_actor is not None:
            self.lung_actor.SetVisibility(bool(visible))

    def element_at(self, event, at=None) -> int | None:
        """The element a click of the scene view hits; None if it hits none.

        ``event`` is the view's click event, None where the browser drew nothing, and ``at`` where
        the pointer was: [x, y, width, height, ratio], in CSS pixels from the view's top left, the
        view's size, and the page's devicePixelRatio (see ``add_scene_view``; without ratio 1).
        Only the visible parts can be hit, and the lung surface never hides an element. Without
        quantities to plot there is nothing to pick.

        A tree drawn whole is hit where the event's line of sight meets its drawn cells or a
        terminal unit's sphere. The overview of a large tree is picked in pixels of the view
        (``TreePicker``), so that its thin lines can be hit too: at the centre of the device pixel
        under the pointer
        (``pointer_view``), along the line of sight from the server's camera, which follows the
        browser's; in server rendering at the pixel of the server's image that the event names.
        """
        if self.picker is None:
            return None
        parts = ["airways", "units"] if self.units_visible else ["airways"]
        if self.overview is not None:
            view = self._click_view(event, at)
            return None if view is None else self.picker.pick(view, parts, shown=self._shown)
        if not isinstance(event, dict):
            return None
        ray = click_ray(event, self.plotter)
        if ray is None:
            return None
        return self.picker.pick(*ray, parts, shown=self._shown)

    def update_view(self) -> None:
        """Send the scene's changes to the browser; the server renders an image only in server rendering."""
        get_viewer(self.plotter).update()

    def _click_view(self, event, at) -> ViewPoint | None:
        """Where a click on the overview was, as TreePicker takes it; None if the click tells nothing.

        The browser's event has a line of sight through the pointer itself, not through the centre
        of the pixel it is on, so ``at`` decides; a browser event without ``at`` is picked where its
        line of sight appears in the server's render window.
        """
        point = _view_point(at)
        # The server renders no image in local rendering, and its camera follows the browser's
        # without its clipping range: fit that around what is drawn, as the browser does.
        self.plotter.renderer.ResetCameraClippingRange()
        camera = self.plotter.camera
        if isinstance(event, dict) and event.get("mode") == "remote":
            return remote_view(event, self.plotter, None if point is None else point[2])
        if point is not None:
            return pointer_view(camera, *point)
        ray = click_ray(event, self.plotter) if isinstance(event, dict) else None
        if ray is None:
            return None
        view = ViewPoint.of(camera, 0.0, 0.0, *self.plotter.render_window.GetSize())
        return view.moved(*view.to_screen(ray[1])[0])

    def _add(self, group: str, actor) -> None:
        self._actors[group].append(actor)

    def _set_visibility(self) -> None:
        """Show the actors of the parts that draw something: no part whose cells the value window
        all hides (see ``DrawnCells``), and the terminal units' spheres only while they are switched
        on."""
        for actors in self._actors.values():
            for actor in actors:
                cells = self._cells.get(actor)
                actor.SetVisibility(cells is None or not cells.empty)
        if self.spheres is not None:
            self.spheres.actor.SetVisibility(self.units_visible)

    def _clear(self) -> None:
        """Remove the actors of a tree drawn whole."""
        for group in self._actors.values():
            for actor in group:
                self.plotter.remove_actor(actor, render=False)
            group.clear()
        self._painted.clear()
        self._cells.clear()
        self._drawn = None

    def _add_field_parts(self) -> None:
        """The parts of a tree drawn whole that a field colors, point by point (see ``paint``)."""
        for group, piece in self.pieces:
            if piece is None or piece.n_cells == 0:
                continue
            part = piece.copy()
            part.point_data[FIELD_ARRAY] = np.zeros(part.n_points)
            actor = self.plotter.add_mesh(part, render=False, **field_style(self._field))
            # Smooth shading draws a copy with normals; make that copy the mapper's input, so
            # a new array set on it (see paint) reaches the drawing.
            drawn = actor.mapper.dataset
            actor.mapper.dataset = drawn
            self._painted.append((actor, drawn, *element_positions(drawn, self.mesh)))
            self._cells[actor] = DrawnCells(drawn)
            self._add(group, actor)

    @property
    def _shown_step(self) -> int:
        """The shown step of the field: the time step of a quantity, the sample of an input."""
        return self._sample if self._over == "samples" else self._step

    @property
    def coloring(self) -> tuple:
        """Which coloring is shown: a "Color by" choice, or an input's samples, mean or spread.

        The samples of an input are one coloring, as the time steps of a quantity are: they share
        the lookup table and the value window.
        """
        if self._over == "samples":
            return ("input", self.input_by, self.input_pick if self.input_pick in (MEAN, STD) else "samples")
        return ("color_by", self.color_by)

    def _paint_values(self) -> None:
        """Put the field's values of the shown step on the parts colored point by point."""
        for actor, drawn, element, position in self._painted:
            drawn.point_data[FIELD_ARRAY] = drawn_values(self._field, self._shown_step, element, position)
            actor.mapper.Update()  # the browser view sends the mapper's input without rendering first

    def _ranges(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The smallest and the largest value each element draws now; None for the solid color."""
        if self._field is not None:
            return field_values(self._field, self._shown_step, self.units)
        values = element_values(self._spec)
        return None if values is None else (values, values)

    def _color_range(self, ranges, shown) -> tuple[float, float] | None:
        """The values the colors span now (see ``set_dynamic``); None: the coloring's own range."""
        if self._field is not None:
            step = self._shown_step
            if not self.dynamic:
                return field_range(self._field)
            if self._window is not None:
                window = field_dynamic_range(self._field, step, self.units, shown, self._window)
                if window is not None:
                    return window
            return field_range(self._field, step)
        if not self.dynamic or self._window is None or self._spec.n_classes:
            return None
        return dynamic_range(*ranges, shown, self._window)

    def _update(self) -> bool:
        """Draw the elements the value window shows, in the color range that the dynamic range
        asks for, and make the legend; returns whether the drawing or the legend changed.

        A tree drawn whole in a constant coloring is drawn anew; parts colored point by point keep
        their actors, draw the cells of the shown elements, and get a new lookup table where the
        range changed. The terminal units' spheres are drawn as ``_draw_units`` tells.
        """
        ranges = self._ranges()
        shown = None if ranges is None else shown_elements(*ranges, self._window)
        clim = None if ranges is None else self._color_range(ranges, shown)
        self._shown = shown
        self._clim = clim
        changed = False
        if self.overview is None and self._field is None:
            drawn = (None if shown is None else shown.tobytes(), clim)
            if drawn != self._drawn:
                self._clear()
                for group, piece in self.pieces:
                    for part in color_parts(self._spec, piece, shown, clim):
                        self._add(group, self.plotter.add_mesh(part.mesh, render=False, **part.kwargs))
                self._drawn = drawn
                changed = True
        else:
            for actor, *_ in self._painted:
                changed |= self._cells[actor].keep(shown)
            self._set_visibility()
            table = (self.coloring, clim)
            if table != self._table:
                self._table = table
                self._map_values(clim)
                changed = True
        changed |= self._draw_units()
        if self._field is not None:
            legend = field_legend(self._field, clim=clim)
            if self._over == "samples":
                legend = self._input_legend(legend)
        else:
            legend = color_legend(self._spec, clim=clim)
        before = self.legend
        self._set_legend(legend)
        return changed or self.legend != before

    def _add_overview(self) -> None:
        """Add an actor for each part of the overview, once; a coloring only changes their values.

        Every part draws its point array FIELD_ARRAY. The tubes are smooth-shaded with the normals
        that build_overview computed: add_mesh draws a copy of them, which becomes the mapper's
        input, so that a new array set on it reaches the drawing. Lines have no normals and are not
        lit. Empty parts are None and get no actor.
        """
        for group, name, style in OVERVIEW_PARTS:
            part = getattr(self.overview, name)
            if part is None:
                continue
            mesh = part.mesh.copy(deep=False)  # the same points, normals and cells; the values go on the copy
            mesh.point_data[FIELD_ARRAY] = np.zeros(mesh.n_points)
            actor = self.plotter.add_mesh(
                mesh, scalars=FIELD_ARRAY, preference="point", show_scalar_bar=False, render=False, **style
            )
            actor.prop.color = SOLID_COLOR  # drawn while the solid color turns the values off
            drawn = actor.mapper.dataset
            actor.mapper.dataset = drawn
            self._painted.append((actor, drawn, part.element, part.position))
            self._cells[actor] = DrawnCells(drawn)
            self._add(group, actor)

    def _recolor(self) -> None:
        """``show`` for the overview: its actors stay, and get new values and a new lookup table.

        The values per point (FIELD_ARRAY) and the lookup table (see ``_map_values``) color as a
        tree drawn whole is colored: a field as ``field_style`` does (see ``paint``), a constant
        coloring as ``color_parts`` does, from each element's value, with NaN (gray) where it is
        not defined. The solid color turns the values off.
        """
        if self._field is not None or self._spec.values is None:
            return
        for actor, drawn, element, _ in self._painted:
            drawn.point_data[FIELD_ARRAY] = point_values(self._spec, element)
            actor.mapper.Update()

    def _map_values(self, clim: tuple[float, float] | None = None) -> None:
        """Color the parts colored point by point by their values, through the lookup table of the
        coloring, over ``clim`` (values) or the coloring's own range; the solid color turns the
        values off."""
        if self._field is not None:
            table = field_lookup(self._field, clim=clim)
        elif self._spec.values is not None:
            table = lookup_table(**lookup(self._spec, clim))
        else:
            for actor, *_ in self._painted:
                actor.mapper.scalar_visibility = False
            return
        for actor, *_ in self._painted:
            actor.mapper.lookup_table = table
            actor.mapper.scalar_range = table.scalar_range
            actor.mapper.scalar_visibility = True

    def _front_camera(self, tree: Tree | None, bounds: tuple | None = None) -> None:
        """Set and fit the camera: upright, seen from the front, trachea up, right lung on the left.

        ``tree`` is the mesh's ``analyse_tree``; without a tree the camera looks isometric. The
        camera fits ``bounds`` (x_min, x_max, y_min, y_max, z_min, z_max), by default everything
        drawn; the clipping range takes everything drawn. PyVista otherwise places the camera only
        on the first render; the browser view takes this camera over with the first scene.
        """
        if tree is None:
            self.plotter.view_isometric(bounds=bounds)
            return
        direction, up = front_view(self.mesh, tree)
        fit = np.reshape(self.plotter.bounds if bounds is None else bounds, (3, 2))
        focus = fit.mean(axis=1)
        distance = 3 * np.linalg.norm(fit[:, 1] - fit[:, 0])
        self.plotter.camera_position = [tuple(focus - distance * direction), tuple(focus), tuple(up)]
        self.plotter.reset_camera(bounds=bounds)

    def _bounds(self) -> tuple | None:
        """The bounds the camera fits: for an overview, the tree and the terminal units' spheres at
        their largest, without the lung around them; None (everything drawn) for a tree drawn whole."""
        if self.overview is None:
            return None
        boxes = [np.reshape(part.mesh.bounds, (3, 2)) for part in (self.overview.tubes, self.overview.lines) if part]
        if self.spheres is not None:
            boxes.append(np.reshape(self.spheres.bounds(), (3, 2)))
        if not boxes:
            return None
        corners = np.array(boxes)
        return tuple(np.column_stack([corners[:, :, 0].min(axis=0), corners[:, :, 1].max(axis=0)]).ravel())

    def _unit_spheres(self, quantities: Sequence[TimeQuantity]) -> tuple[UnitSpheres | None, SphereSizes | None]:
        """The terminal units' spheres, and how large they are drawn (see ``SphereSizes``): by the
        mean expansion among ``quantities``, with every run's; all of one size without it. (None,
        None) without terminal units, and for a mesh not made of lines, which is drawn as a surface.
        """
        elements = np.flatnonzero(self.units)
        if not elements.size or not is_line_mesh(self.mesh):
            return None, None
        nodes = mesh_nodes(self.mesh, tube_radii(self.mesh)) if self.overview is None else self.overview.nodes
        largest = largest_radius(nodes, elements)
        expansion = next((q for q in quantities if q.member_label == EXPANSION and not q.uncertain), None)
        return UnitSpheres(nodes, elements, largest), SphereSizes.of(largest, elements, expansion)

    def _draw_units(self) -> bool:
        """Draw the terminal units' spheres as the scene shows them now; returns whether that changed them.

        A sphere is as large as its unit's expansion at the time step, of the run that
        ``_size_run`` names; one that the value window hides gets radius 0. It has the color of
        the coloring's value at its unit's entrance, in the colors drawn now (``_unit_coloring``).
        The picker takes the spheres as they are drawn.
        """
        spheres = self.spheres
        if spheres is None:
            return False
        radii = self.sizes.radii(self._step, self._size_run())
        if self._shown is not None:
            radii = np.where(self._shown[spheres.elements], radii, 0.0)
        changed = spheres.resize(radii)
        changed |= spheres.paint(sphere_colors(*self._unit_coloring(), len(spheres.elements)))
        if self.picker is not None:
            self.picker.set_units(spheres.centres(), spheres.radii, spheres.elements)
        return changed

    def _unit_coloring(self) -> tuple[pv.LookupTable | None, np.ndarray | None]:
        """The lookup table and the values that color the terminal units now; (None, None) for the
        solid color.

        As the airways are colored (see ``_map_values``), over the color range drawn now: a field
        by a unit's value at its entrance (its first end) at the shown step, a constant coloring by
        the unit's value, gray where it has none.
        """
        elements = self.spheres.elements
        if self._field is not None:
            values = drawn_values(self._field, self._shown_step, elements, np.zeros(len(elements)))
            return field_lookup(self._field, clim=self._clim), values
        if self._spec.values is not None:
            return lookup_table(**lookup(self._spec, self._clim)), point_values(self._spec, elements)
        return None, None


def add_scene_view(scene: LungScene, click) -> None:
    """The scene's view in the page, rendered in the browser.

    ``click`` is called with (event, moved, at) for every click: the view's event, whether the
    pointer moved more than DRAG pixels between press and release, and where it was released:
    [x, y, width, height, ratio], in CSS pixels from the view's top left, the view's size, and the
    page's devicePixelRatio (the event and ``at`` are for ``LungScene.element_at``). A drag that
    rotates the view ends with a click too, so the pointer's way is noted in the capture phase,
    before the view handles the events. The page's state needs ``pick_modes`` (["click"] to report
    clicks), ``pick_from``, ``pick_moved`` and ``pick_at``. The server renders images of the view
    only while the view's menu switches it to server rendering (see ``rendering``), and an update
    sends the browser only what changed (see ``updates``). The browser applies the updates one at
    a time, in the order they were sent (see ``update_order``).
    """
    with html.Div(
        style="width: 100%; height: 100%",
        raw_attrs=[
            '@pointerdown.capture="pick_from = [$event.clientX, $event.clientY]"',
            (
                '@pointerup.capture="pick_moved = Math.hypot($event.clientX - pick_from[0], '
                f'$event.clientY - pick_from[1]) > {DRAG}; pick_at = {POINTER_IN_VIEW}"'
            ),
        ],
    ) as container:
        # The view's state and callbacks belong to the page's server; without this, plotter_ui
        # would put them on trame's default server (one viewer per plotter, reused from here on)
        get_viewer(scene.plotter, server=container.server)
        # disable_auto_switch: while new geometry loads, the browser view would otherwise show the
        # server-rendered image for a moment (other size, other framing) on every time step
        view = plotter_ui(
            scene.plotter,
            default_server_rendering=False,
            disable_auto_switch=True,
            picking_modes=("pick_modes",),
            click=(click, "[$event, pick_moved, pick_at]"),
        )
        with view:
            # the browser applies each update only after the one sent before it (see update_order)
            UpdatesInOrder()
        # the hidden server-rendered view would otherwise get a server image on every change
        images_only_in_server_rendering(scene.plotter, container.server)
        # and every change would send the whole scene to every page, besides its changes
        changes_only(scene.plotter, container.server)


def _view_point(at) -> tuple[float, float, float, float, float] | None:
    """A point of the view as add_scene_view reports it, [x, y, width, height, ratio] (ratio 1 if it
    is missing); None if it is not one."""
    try:
        values = [float(value) for value in at]
    except (TypeError, ValueError):
        return None
    if len(values) == 4:
        values.append(1.0)
    if len(values) != 5 or not np.isfinite(values).all():
        return None
    x, y, width, height, ratio = values
    return (x, y, width, height, ratio) if width > 0 and height > 0 and ratio > 0 else None


def _one_sample(name: str) -> str:
    """The "One sample" choice of a mean: "pressure (sample)" for "pressure (mean)"."""
    return f"{name.removesuffix(' (mean)')} (sample)"


def _field(quantity: TimeQuantity, units: np.ndarray) -> EndField:
    """How a quantity is drawn: its colormap, its scale and its color ranges (see ``_end_field``)."""
    return _end_field(
        quantity.label, quantity.start, quantity.end, units, quantity.signed, quantity.uncertain, quantity.unit
    )


def _input_colors(sampled: SampledInput, units: np.ndarray) -> InputColors:
    """How an input that differs between the samples is drawn (see ``InputColors``).

    Its samples are the steps of one field, colored like a quantity over time (``_end_field``):
    values of both signs get the diverging colormap. Its mean takes the samples' color range over
    all samples and their scale; its standard deviation the uncertainty colormap from zero.
    """
    members = np.asarray(sampled.members, dtype=float)
    finite = members[np.isfinite(members)]
    signed = bool(finite.size and finite.min() < 0 < finite.max())
    unit = f" [{sampled.unit}]" if sampled.unit else ""
    samples = _end_field(f"{sampled.name}{unit}", members, members, units, signed=signed, unit=sampled.unit)
    mean = np.asarray(sampled.mean.values, dtype=float)[None, :]
    mean_field = _end_field(sampled.mean.label, mean, mean, units, signed=signed, unit=sampled.unit)
    std = np.asarray(sampled.std.values, dtype=float)[None, :]
    return InputColors(
        samples,
        replace(mean_field, lo=samples.lo, hi=samples.hi, log_from=samples.log_from),
        _end_field(sampled.std.label, std, std, units, uncertain=True, unit=sampled.unit),
    )


def _end_field(
    label: str,
    start: np.ndarray,
    end: np.ndarray,
    units: np.ndarray,
    signed: bool = False,
    uncertain: bool = False,
    unit: str = "",
) -> EndField:
    """How values per step and element, at both element ends, are drawn: colormap, scale, ranges.

    The color ranges, over all steps and per step, span the values that are drawn between the
    quantiles RANGE_QUANTILES. A spread (``uncertain``) gets the single-hue uncertainty colormap,
    from zero (certain) up; values of both signs (``signed``) a diverging colormap centered on
    zero, on a log scale where their sizes span decades (``log_scale_from``); other values the
    default one. A terminal unit shows the value at its first end only (``units``: which elements
    are terminal units), so the value at its last end does not widen the range.
    """
    drawn = np.concatenate([start, np.where(units, start, end)], axis=1)
    low, high = RANGE_QUANTILES
    log_from = None
    if signed:
        sizes = np.abs(drawn)
        top, step_top = quantile_range(sizes, high, high)[1], quantile_range(sizes, high, high, axis=1)[1]
        (lo, hi), (step_lo, step_hi) = (-top, top), (-step_top, step_top)
        cmap, log_from = DIVERGING_COLORMAP, log_scale_from(sizes)
    else:
        (lo, hi), (step_lo, step_hi) = quantile_range(drawn, low, high), quantile_range(drawn, low, high, axis=1)
        cmap = COLORMAP
        if uncertain:
            lo, step_lo, cmap = 0.0, np.zeros_like(step_lo), UNCERTAINTY_COLORMAP
    return EndField(
        label,
        start,
        end,
        lo,
        hi,
        cmap=cmap,
        step_lo=step_lo,
        step_hi=step_hi,
        log_from=log_from,
        unit=unit,
    )
