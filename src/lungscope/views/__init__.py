"""Spatial views and linked plots for the trame application.

The views draw what the app selects. They never open files and never import ``data``: the app
hands them the study dataset or mesh, the output times, the quantities from ``analysis`` and the
lobe masks.

Public interface
- ``entity_mesh(study)``: one line cell per entity of a study dataset, with the arrays that are
  the same in every sample, and the mean over the samples of the radius and v0 where they
  differ; the mesh the scene draws.
- ``lobe_surface(masks, mesh_from_index)``: the lung from lobe masks (boolean, indexed i, j, k),
  one smoothed surface per lobe, placed by a 4 x 4 matrix per mask (mesh coordinates of a voxel
  centre); None if the masks are empty.
- ``LungScene(mesh, times=None, quantities=(), lung=None, overview=None, inputs=(), samples=None)``:
  the 3D scene: airway tubes, joint spheres, a sphere for each terminal unit, and the translucent
  lung with its lobes around them: ``lung`` (e.g. from ``lobe_surface``), or else an
  illustrative lung fitted around the tree. A terminal unit's sphere hangs on its airway's tip,
  and its size follows the unit's expansion V/V₀ at the shown time step, of the run the coloring
  shows (the mean, or one sample); without an expansion all have one size.
  A tree of more than 2,000 elements is drawn as an overview instead: tubes for the 1,024
  thickest airways and lines for the other airways (``overview`` True or False decides for any
  tree). The camera starts in front, framed on all that is drawn; on an overview, on the tree
  and its spheres without the lung.
  - What it shows: ``mesh``, ``times`` (output times in s), ``units`` (which elements are
    terminal units), ``charted`` (the quantities with every run's values, by name),
    ``has_units`` and ``has_lung``.
  - The coloring: ``options`` and ``groups`` are the "Color by" choices; ``show(name)`` colors
    by one of them and returns its legend; ``color_by`` and ``legend`` are the current ones;
    ``changes_over_time`` tells whether the coloring follows the time step, ``sizes_over_time``
    whether the terminal units' sizes do.
  - One sample: ``runs`` are the "One sample" choices, "<name> (sample)" for each mean over the
    runs that carries every run's values, by name (the ``TimeQuantity``); they show the run
    ``run_pick`` (a position; ``samples`` are the sample ids). ``set_run(position)`` picks
    another and returns the new legend where such a choice is shown, else None; the value
    window stays.
  - ``paint(step)`` draws a time step; ``set_units_visible`` and ``set_lung_visible`` toggle
    parts; ``element_at(event, at)`` tells which element a click hits (``at``: where the
    pointer was in the view). The overview's lines are picked within a few pixels.
  - ``set_window(window)`` shows only the elements whose values reach into a value window
    (``window`` as the legend's slider gives it; ``is_window`` tells whether it is the one
    shown); hidden elements cannot be picked. ``set_dynamic(on)`` lets the colors span the
    values drawn now, at this time step and within the window (``dynamic``, on to begin with),
    or the whole range. Both, and ``paint`` where they make the step change it, return the new
    legend, else None.
  - The input mode: ``inputs`` are the inputs that differ between the samples (``SampledInput``
    from ``analysis``, by name); ``show_input(name, pick)`` colors by one of them, ``pick`` being
    a sample's position, ``MEAN`` or ``STD`` (the mean or the standard deviation over the samples
    per element), and returns the legend. The value window keeps working; the dynamic range is
    set apart for the inputs (off to begin with: the colors span all samples' values), and
    ``dynamic`` is that of what is shown.
  - ``update_view()`` sends the changes to the browser; call it after ``show``, ``show_input``,
    ``paint``, ``set_window``, ``set_dynamic`` or a visibility change. The server renders an
    image of the view only in server rendering, and a page that opens gets the whole scene.
- ``add_scene_view(scene, click)``: the scene's view in the page, rendered in the browser
  (server rendering from the view's menu); ``click(event, moved, at)``.
- ``add_legend()``: the legend of the coloring (state variable ``legend``); on an overview it
  notes what is drawn as lines. Its slider sets the value window (``value_window``), its switch
  in the top right corner the dynamic range (``dynamic_range``). Below the colors, while the
  terminal units are shown (``show_units``), the expansion that their smallest and largest
  spheres stand for.
- ``run_chart(times, runs, label, unit, revision, band="min–max")``: the plot of one element's
  runs over time, with a band of ``analysis.BANDS`` around its line (min–max around the mean, or
  quantile ranges around the median); a ``RunChart`` with ``figure`` (a Plotly figure as plain
  data, without a time marker), ``times``, ``readouts`` (one per time step) and the ``band``, or
  None if no run has a value. ``figure_at(chart, step, run=None, name="")`` marks a time step
  and draws a run bold (the one the 3D view shows, named e.g. "sample 3");
  ``run_readout(chart, step, run=None, name="")`` says what the plot shows at the step, the
  run's value first. ``element_title(mesh, element, is_unit)`` names the element.
- ``histogram_at(chart, step, run=None, name="")``: the histogram of a ``RunChart``'s runs at
  a time step, as a Plotly figure: bars of runs per bin on a value axis of their own, a tick per
  run, the chart's band at that step behind them and the run the 3D view shows marked.
- ``add_run_chart(state_name, height, mode_bar=True)``: the widget of a plot or a histogram.
- ``sample_chart(ids, values, label, unit, revision)``: the plot of one element's input in every
  sample, a ``SampleChart`` (or None if it has no value); ``sample_figure_at(chart, pick)`` marks
  the picked sample, ``sample_readout(chart, pick)`` says what the plot shows.
- ``sample_panel(sampled)``: what the input mode's bottom panel shows of an input, as plain
  data: a table of the samples and a chart of each sample's lowest to highest value.
  ``add_sample_picker(height)``: the panel, which picks a sample (state ``input_pick``).
- ``add_demo_view()``: the starter scene, which needs no simulation files.

Modules: ``geometry`` (tubes, joint spheres, nodes), ``spheres`` (the terminal units' spheres,
drawn by the GPU from one template), ``overview`` (the overview of a large tree),
``lung_shape`` (the lung with its lobes, from masks or illustrative), ``coloring`` ("Color by"
choices, legends, quantities over time), ``picking`` (what a click hits: the drawn cells, or on
an overview what is drawn within a few pixels), ``rendering`` (server images only in server
rendering), ``updates`` (an update sends only what changed; how the browser gets the spheres),
``update_order`` (the browser
applies the scene's updates one at a time, in order; with its script in ``serve/``), ``scene``,
``legend``, ``run_chart``, ``run_histogram`` (the histogram beside the run chart),
``sample_picker`` and ``demo``.
"""

from lungscope.views.demo import add_demo_view
from lungscope.views.geometry import entity_mesh
from lungscope.views.legend import add_legend
from lungscope.views.lung_shape import lobe_surface
from lungscope.views.run_chart import (
    RunChart,
    SampleChart,
    add_run_chart,
    element_title,
    figure_at,
    run_chart,
    run_readout,
    sample_chart,
    sample_figure_at,
    sample_readout,
)
from lungscope.views.run_histogram import histogram_at
from lungscope.views.sample_picker import add_sample_picker, sample_panel
from lungscope.views.scene import MEAN, STD, LungScene, add_scene_view

__all__ = [
    "MEAN",
    "STD",
    "LungScene",
    "RunChart",
    "SampleChart",
    "add_demo_view",
    "add_legend",
    "add_run_chart",
    "add_sample_picker",
    "add_scene_view",
    "element_title",
    "entity_mesh",
    "figure_at",
    "histogram_at",
    "lobe_surface",
    "run_chart",
    "run_readout",
    "sample_chart",
    "sample_figure_at",
    "sample_panel",
    "sample_readout",
]
