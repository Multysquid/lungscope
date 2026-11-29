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
- ``LungScene(mesh, times=None, quantities=(), lung=None, overview=None)``: the 3D scene: airway
  and terminal-unit tubes, joint spheres, and the translucent lung with its lobes around them:
  ``lung`` (e.g. from ``lobe_surface``), or else an illustrative lung fitted around the tree.
  A tree of more than 2,000 elements is drawn as an overview instead: tubes for the 1,024
  thickest airways, lines for the other airways and dots for the terminal units (``overview``
  True or False decides for any tree). The camera starts in front, framed on all that is drawn;
  on an overview, on the tree without the lung.
  - What it shows: ``mesh``, ``times`` (output times in s), ``units`` (which elements are
    terminal units), ``charted`` (the quantities with every run's values, by name),
    ``has_units`` and ``has_lung``.
  - The coloring: ``options`` and ``groups`` are the "Color by" choices; ``show(name)`` colors
    by one of them and returns its legend; ``color_by`` and ``legend`` are the current ones;
    ``changes_over_time`` tells whether the coloring follows the time step.
  - ``paint(step)`` draws a time step; ``set_units_visible`` and ``set_lung_visible`` toggle
    parts; ``element_at(event, at)`` tells which element a click hits (``at``: where the
    pointer was in the view). The overview's lines and dots are picked within a few pixels.
  - ``set_window(window)`` shows only the elements whose values reach into a value window
    (``window`` as the legend's slider gives it; ``is_window`` tells whether it is the one
    shown); hidden elements cannot be picked. ``set_dynamic(on)`` lets the colors span the
    values drawn now, at this time step and within the window (``dynamic``, on to begin with),
    or the whole range. Both, and ``paint`` where they make the step change it, return the new
    legend, else None.
  - ``update_view()`` sends the changes to the browser; call it after ``show``, ``paint``,
    ``set_window``, ``set_dynamic`` or a visibility change. The server renders an image of the
    view only in server rendering, and a page that opens gets the whole scene.
- ``add_scene_view(scene, click)``: the scene's view in the page, rendered in the browser
  (server rendering from the view's menu); ``click(event, moved, at)``.
- ``add_legend()``: the legend of the coloring (state variable ``legend``); on an overview it
  notes what is drawn as lines and dots. Its slider sets the value window (``value_window``),
  its switch in the top right corner the dynamic range (``dynamic_range``).
- ``run_chart(times, runs, label, unit, revision)``: the plot of one element's runs over time;
  a ``RunChart`` with ``figure`` (a Plotly figure as plain data, without a time marker),
  ``times`` and ``readouts`` (one per time step), or None if no run has a value.
  ``figure_at(chart, step)`` marks a time step, ``element_title(mesh, element, is_unit)``
  names the element.
- ``add_run_chart(state_name, height)``: the plot's widget.
- ``add_demo_view()``: the starter scene, which needs no simulation files.

Modules: ``geometry`` (tubes, spheres, nodes), ``overview`` (the overview of a large tree),
``lung_shape`` (the lung with its lobes, from masks or illustrative), ``coloring`` ("Color by"
choices, legends, quantities over time), ``picking`` (what a click hits: the drawn cells, or on
an overview what is drawn within a few pixels), ``rendering`` (server images only in server
rendering), ``updates`` (an update sends only what changed), ``update_order`` (the browser
applies the scene's updates one at a time, in order; with its script in ``serve/``), ``scene``,
``legend``, ``run_chart`` and ``demo``.
"""

from lungscope.views.demo import add_demo_view
from lungscope.views.geometry import entity_mesh
from lungscope.views.legend import add_legend
from lungscope.views.lung_shape import lobe_surface
from lungscope.views.run_chart import (
    RunChart,
    add_run_chart,
    element_title,
    figure_at,
    run_chart,
)
from lungscope.views.scene import LungScene, add_scene_view

__all__ = [
    "LungScene",
    "RunChart",
    "add_demo_view",
    "add_legend",
    "add_run_chart",
    "add_scene_view",
    "element_title",
    "entity_mesh",
    "figure_at",
    "lobe_surface",
    "run_chart",
]
