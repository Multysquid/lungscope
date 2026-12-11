"""Geometry, the front view and lung of a tree, picking, colors, the scene, the run chart and its
histogram on small synthetic trees, no browser."""

import json

import numpy as np
import pytest
import pyvista as pv
from conftest import binary_tree

from lungscope.analysis import TimeQuantity
from lungscope.views.coloring import (
    DIVERGING_COLORMAP,
    FIELD_ARRAY,
    NOT_DEFINED_COLOR,
    RANGE_QUANTILES,
    UNCERTAINTY_COLORMAP,
    EndField,
    color_legend,
    color_spec,
    colormap_colors,
    drawn_values,
    dynamic_range,
    end_field_values,
    field_dynamic_range,
    field_legend,
    field_range,
    field_values,
    log_scale_from,
    log_ticks,
    scaled,
    shown_elements,
    window_values,
)
from lungscope.views.geometry import DrawnCells, build_geometry, mesh_nodes, tube_radii
from lungscope.views.lung_shape import analyse_tree, front_view, lung_surface
from lungscope.views.picking import ElementPicker
from lungscope.views.run_chart import PICKED_COLOR, figure_at, run_chart, run_readout
from lungscope.views.run_histogram import histogram_at
from lungscope.views.scene import LungScene, _field
from lungscope.views.spheres import LARGEST, SMALLEST, UnitSpheres, sphere_colors


@pytest.fixture
def tree() -> pv.UnstructuredGrid:
    """An airway (radius 2) from z = 0 down to z = -10, then a terminal unit down to z = -15."""
    points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -10.0], [0.0, 0.0, -15.0]])
    cells = np.array([2, 0, 1, 2, 1, 2])
    mesh = pv.UnstructuredGrid(cells, np.full(2, pv.CellType.LINE, dtype=np.uint8), points)
    mesh.cell_data["radius"] = [2.0, 0.0]  # 4C's input gives terminal units a placeholder zero
    mesh.cell_data["v0"] = [0.0, 1000.0]
    return mesh


def test_terminal_units_are_spheres_on_their_airways_tip(tree):
    airways = build_geometry(tree).airways  # the airway's tube and joint spheres; the unit is a sphere of its own
    assert set(np.unique(airways.cell_data["element_index"])) == {0}
    np.testing.assert_allclose(np.reshape(airways.bounds, (3, 2))[2], [-12.6, 2.6], atol=1e-6)  # joints 1.3 x 2
    spheres = LungScene(tree).spheres
    np.testing.assert_array_equal(spheres.elements, [1])
    np.testing.assert_array_equal(spheres.tips, [[0.0, 0.0, -10.0]])  # the airway's tip
    np.testing.assert_array_equal(spheres.directions, [[0.0, 0.0, -1.0]])  # toward the unit's free end
    # a single unit has no neighbour: the largest radius is LARGEST times its length, and without an
    # expansion every sphere has the middle size
    largest = LARGEST * 5.0
    np.testing.assert_allclose(spheres.radii, [largest * (1 + SMALLEST) / 2])
    bounds = np.reshape(spheres.bounds(), (3, 2))  # at their largest
    np.testing.assert_allclose(bounds, [[-largest, largest], [-largest, largest], [-10.0 - 2 * largest, -10.0]])


def test_picking_finds_the_first_element_along_the_line(tree):
    geometry = build_geometry(tree)
    spheres = UnitSpheres(mesh_nodes(tree, tube_radii(tree)), np.array([1]), 2.0)  # from z = -10 to -14
    picker = ElementPicker({"airways": geometry.airways}, units=(spheres.centres(), spheres.radii, spheres.elements))
    assert picker.pick([-50, 0, -5], [50, 0, -5]) == 0  # through the airway
    assert picker.pick([-50, 0, -13], [50, 0, -13]) == 1  # through the terminal unit's sphere
    assert picker.pick([-50, 0, -13], [50, 0, -13], ["airways"]) is None  # units hidden
    assert picker.pick([0, 0, 50], [0, 0, -50]) == 0  # down the axis: the airway comes first
    assert picker.pick([0, 0, -50], [0, 0, 50]) == 1  # up the axis: the terminal unit first
    assert picker.pick([-50, 9, -5], [50, 9, -5]) is None  # beside the tree
    picker.set_units(spheres.centres(), [0.0], spheres.elements)  # drawn with radius 0: hidden by a value window
    assert picker.pick([-50, 0, -13], [50, 0, -13]) is None
    assert picker.pick([0, 0, -50], [0, 0, 50]) == 0


def test_uncertainty_colormap_runs_from_light_to_dark():
    ends = colormap_colors(2, UNCERTAINTY_COLORMAP)  # lowest and highest value, as hex
    light, dark = (sum(int(color[i : i + 2], 16) for i in (1, 3, 5)) for color in ends)
    assert light > dark + 300
    assert light < 3 * 250  # not white: the most certain elements still show


def test_field_ranges(tree):
    start = np.array([[0.0, 0.5], [1.0, 2.0]])
    end = np.array([[0.5, 0.0], [1.5, 900.0]])  # the terminal unit's last end is not drawn
    units = np.array([False, True])
    drawn = np.array([[0.0, 0.5, 0.5, 0.5], [1.0, 2.0, 1.5, 2.0]])  # both ends of the airway, the unit's first twice
    low, high = RANGE_QUANTILES
    mean = _field(TimeQuantity("p", "p", start, end), units)
    assert (mean.lo, mean.hi) == tuple(np.quantile(drawn, [low, high]))
    np.testing.assert_allclose(mean.step_lo, np.quantile(drawn, low, axis=1))
    np.testing.assert_allclose(mean.step_hi, np.quantile(drawn, high, axis=1))
    assert field_range(mean) == (mean.lo, mean.hi)  # all steps
    assert field_range(mean, 1) == (mean.step_lo[1], mean.step_hi[1])
    spread = _field(TimeQuantity("s", "s", start + 1, end + 1, uncertain=True), units)
    assert (spread.lo, spread.hi, spread.cmap) == (0.0, np.quantile(drawn + 1, high), UNCERTAINTY_COLORMAP)
    np.testing.assert_array_equal(spread.step_lo, 0.0)  # from zero up at every step too
    assert mean.log_from is None and spread.log_from is None


def test_each_step_has_its_own_range_that_extremes_do_not_stretch():
    across = np.linspace(0.0, 30.0, 101)  # 30 Pa across the tree, at 0 Pa and at 600 Pa
    breath = np.vstack([across, 600.0 + across])
    breath[1, 50] = 10_000.0  # one extreme element
    field = _field(TimeQuantity("p", "p", breath, breath), np.zeros(101, dtype=bool))
    for step, base in ((0, 0.0), (1, 600.0)):
        lo, hi = field_range(field, step)
        assert base <= lo < base + 1 and base + 29 < hi < base + 30.5  # the extreme does not count
    lo, hi = field_range(field)
    assert lo < 1 and hi > 600  # over all steps: the 30 Pa across the tree are a twentieth of it
    flat = _field(TimeQuantity("p", "p", np.full((2, 3), 5.0), np.full((2, 3), 5.0)), np.zeros(3, dtype=bool))
    assert field_range(flat, 0) == (5.0, 6.0)  # one value: widened by one
    none = np.full((2, 3), np.nan)
    none[1] = 1.0
    gap = _field(TimeQuantity("d", "d", none, none, signed=True), np.zeros(3, dtype=bool))
    assert field_range(gap, 0) == field_range(gap) == (-1.0, 1.0)  # no values at step 0: the range of all steps


def test_drops_whose_sizes_span_decades_get_a_log_scale():
    sizes = np.logspace(-3, 2, 101)  # 0.001 to 100 Pa
    drops = np.vstack([sizes, -sizes])  # the flow, and so the drop, reverses at the second step
    field = _field(TimeQuantity("d", "d [Pa]", drops, drops, signed=True, unit="Pa"), np.zeros(101, dtype=bool))
    assert field.cmap == DIVERGING_COLORMAP
    assert field.log_from == pytest.approx(0.001)  # a power of ten at or below the smallest 5 % of the sizes
    lo, hi = field_range(field, 1)
    assert lo == -hi and hi == pytest.approx(np.quantile(np.concatenate([sizes, sizes]), RANGE_QUANTILES[1]))
    # one more for every tenfold size beyond log_from: 1 + |v| / 0.001 = 10, 10^4, 10^5
    np.testing.assert_allclose(scaled(field, [-99.999, 0.0, 0.009, 9.999]), [-5.0, 0.0, 1.0, 4.0])
    element, position = np.array([0, 50, 100]), np.zeros(3)
    np.testing.assert_allclose(drawn_values(field, 1, element, position), scaled(field, -sizes[element]))

    legend = field_legend(field, 1)
    labels = [tick["label"] for tick in legend["ticks"]]
    assert labels == ["-10", "-0.1", "0", "0.1", "10"]  # every other power of ten, from the largest down
    positions = [tick["pos"] for tick in legend["ticks"]]
    assert positions[2] == pytest.approx(50.0) and positions == sorted(positions)
    assert legend["note"] == "Logarithmic scale, linear within ±0.001 Pa."
    assert legend["over_time"]

    narrow = 1.0 + np.linspace(0.0, 1.0, 101)  # sizes of 1 to 2 Pa: linear
    assert _field(TimeQuantity("d", "d", narrow[None], narrow[None], signed=True), np.zeros(101, dtype=bool)).log_from is None
    assert log_scale_from(np.array([0.0, np.nan])) is None

    # the value window's slider runs in the bar's units over all steps; its ends leave a side open
    assert legend["log_from"] == field.log_from
    whole = field_legend(field)
    span = whole["range"]
    assert (span["min"], span["max"]) == pytest.approx(tuple(scaled(field, field_range(field))))
    assert not whole["zoomed"]
    assert window_values(whole, [span["min"], span["max"]]) is None
    assert window_values(whole, [1.0, span["max"]]) == (pytest.approx(0.009), np.inf)  # back from the bar's units
    assert window_values(whole, [span["min"], -2.0]) == (-np.inf, pytest.approx(-0.099))


def test_a_value_window_shows_the_elements_whose_values_reach_into_it():
    low, high = np.array([0.0, 2.0, 5.0, np.nan]), np.array([1.0, 4.0, 5.0, np.nan])
    assert shown_elements(low, high, None) is None  # no window: everything, also what has no value
    np.testing.assert_array_equal(shown_elements(low, high, (3.0, 5.0)), [False, True, True, False])
    np.testing.assert_array_equal(shown_elements(low, high, (1.0, 2.0)), [True, True, False, False])  # ends count
    np.testing.assert_array_equal(shown_elements(low, high, (-np.inf, 0.5)), [True, False, False, False])

    assert dynamic_range(low, high) == (0.0, 5.0)
    assert dynamic_range(low, high, shown_elements(low, high, (3.0, 5.0)), (3.0, 5.0)) == (3.0, 5.0)
    # cut to the window below, and up to the largest value shown, 4, above
    assert dynamic_range(low, high, shown_elements(low, high, (0.5, 4.5)), (0.5, 4.5)) == (0.5, 4.0)
    assert dynamic_range(low, high, np.array([False, False, True, False])) is None  # one value only
    assert dynamic_range(low, high, np.zeros(4, dtype=bool)) is None  # nothing shown

    start, end = np.array([[1.0, 3.0, 2.0]]), np.array([[2.0, 1.0, 900.0]])
    lo, hi = field_values(EndField("f", start, end, 0.0, 3.0), 0, np.array([False, False, True]))
    np.testing.assert_array_equal(lo, [1.0, 1.0, 2.0])  # a terminal unit draws its first end's value only
    np.testing.assert_array_equal(hi, [2.0, 3.0, 2.0])


def test_the_dynamic_range_of_a_field_spans_what_the_window_shows():
    across = np.linspace(0.0, 100.0, 101)[None]  # one step, 101 airways of one value each
    units = np.zeros(101, dtype=bool)
    pressure = _field(TimeQuantity("p", "p", across, across), units)
    shown = across[0] >= 50.0
    low, high = RANGE_QUANTILES

    def drawn(values):  # both ends of every airway, as the field's ranges take them
        return np.concatenate([values, values])

    lo, hi = field_dynamic_range(pressure, 0, units, shown, (50.0, np.inf))
    assert (lo, hi) == pytest.approx(tuple(np.quantile(drawn(across[0, 50:]), [low, high])))  # of the shown values
    assert field_dynamic_range(pressure, 0, units, shown, (50.0, 60.0))[1] == 60.0  # cut to the window
    spread = _field(TimeQuantity("s", "s", across, across, uncertain=True), units)
    assert field_dynamic_range(spread, 0, units, shown, (-np.inf, np.inf))[0] == 0.0  # a spread from zero up
    drop = _field(TimeQuantity("d", "d", across - 50.0, across - 50.0, signed=True), units)
    lo, hi = field_dynamic_range(drop, 0, units, across[0] <= 60.0, (-np.inf, 10.0))
    assert lo == -hi and hi == pytest.approx(np.quantile(np.abs(drawn(across[0, :61] - 50.0)), high))  # centered on zero
    assert field_dynamic_range(drop, 0, units, across[0] < 60.0, (-5.0, 5.0)) == (-5.0, 5.0)
    assert field_dynamic_range(pressure, 0, units, np.zeros(101, dtype=bool), (50.0, 60.0)) is None


def blocked_tree(depth: int) -> pv.UnstructuredGrid:
    """binary_tree(depth) with 4C's block_id (2 for terminal units), so that their radius 0 is not defined."""
    mesh = binary_tree(depth)
    mesh.cell_data["block_id"] = np.where(np.asarray(mesh.cell_data["v0"]) > 0, 2, 1)
    return mesh


def test_the_legend_carries_the_value_window_and_the_dynamic_range():
    mesh = blocked_tree(4)
    radius = color_legend(color_spec(mesh, "radius"))  # 0 on the terminal units: not defined there
    span = radius["range"]
    assert (span["min"], span["max"], span["step"]) == (pytest.approx(0.7**3), 1.0, 0)
    assert radius["dynamic"] and not radius["classes"] and not radius["zoomed"]
    assert window_values(radius, [span["min"], 1.0]) is None  # the whole range shows everything
    assert window_values(radius, [0.9, 0.5]) == (0.5, 0.9)
    assert window_values(radius, None) is None
    dynamic = color_legend(color_spec(mesh, "radius"), clim=(0.5, 0.9))  # the bar spans the dynamic range
    assert dynamic["zoomed"] and dynamic["range"] == span  # the slider keeps the whole range
    assert [tick["label"] for tick in dynamic["ticks"]] == ["0.5", "0.6", "0.7", "0.8", "0.9"]
    assert [tick["pos"] for tick in dynamic["ticks"]] == pytest.approx([0, 25, 50, 75, 100])

    blocks = color_legend(color_spec(mesh, "generation"))  # -1 on the units, 0 to 3 on the airways
    assert blocks["classes"] == ["-1", "0", "1", "2", "3"]
    assert blocks["range"] == {"min": 0, "max": 4, "step": 1} and not blocks["dynamic"]
    assert window_values(blocks, [1, 2]) == (0.0, 1.0)  # the blocks' values, not their places
    assert window_values(blocks, [0, 4]) is None


def test_drawn_cells_draw_those_of_the_shown_elements():
    piece = pv.PolyData(np.eye(3), verts=[1, 2], lines=[2, 0, 1, 2, 1, 2])
    piece.cell_data["element_index"] = [2, 0, 1]  # the vertex comes first: VTK orders verts, lines, ...
    piece.point_data["value"] = [1.0, 2.0, 3.0]
    cells = DrawnCells(piece)
    assert not piece.cell_data.keys()  # the cells come and go; what is drawn are the point values
    assert not cells.empty
    assert cells.keep(np.array([False, True, False]))
    assert (piece.n_verts, piece.n_lines) == (0, 1) and not cells.empty
    np.testing.assert_array_equal(piece.lines, [2, 1, 2])
    assert not cells.keep(np.array([False, True, False]))  # the same again: nothing changes
    assert cells.keep(np.zeros(3, dtype=bool)) and cells.empty and piece.n_points == 3
    assert cells.keep(None) and not cells.empty
    assert (piece.n_verts, piece.n_lines, piece.n_points) == (1, 2, 3)
    np.testing.assert_array_equal(piece.lines, [2, 0, 1, 2, 1, 2])
    assert not cells.keep(None)


def test_a_value_window_hides_elements_of_a_tree_drawn_whole():
    mesh = blocked_tree(4)
    members = np.ones((2, 2, mesh.n_cells))  # (run, time, element), for a scene that picks
    pressure = TimeQuantity("pressure (mean)", "pressure [Pa]", members[0], members[0], members=members, unit="Pa")
    scene = LungScene(mesh, times=[0.1, 0.2], quantities=[pressure])
    whole = scene.show("radius")["range"]
    ends = np.asarray(mesh.points)[np.asarray(mesh.cell_connectivity).reshape(-1, 2)]
    through = {k: [ends[k].mean(axis=0) + [0, -50, 0], ends[k].mean(axis=0) + [0, 50, 0]] for k in (0, 1)}
    assert scene.element_at({"mode": "local", "ray": through[0]}) == 0
    spheres = scene.spheres
    assert (spheres.radii > 0).all()  # every terminal unit, gray: radius is not defined on them
    gray = np.asarray(pv.Color(NOT_DEFINED_COLOR).int_rgb, dtype=np.uint8)
    np.testing.assert_array_equal(spheres.colors, np.tile(gray, (spheres.elements.size, 1)))

    assert scene.set_window([0.75, 0.85])["range"] == whole  # the radius 0.8 only: element 1
    drawn = np.concatenate([actor.mapper.dataset.cell_data["element_index"] for actor in scene._actors["airways"]])
    assert set(np.unique(drawn)) == {1}
    assert not spheres.radii.any()  # the terminal units hidden too: drawn with radius 0
    assert scene.element_at({"mode": "local", "ray": through[0]}) is None  # hidden elements are not picked
    assert scene.element_at({"mode": "local", "ray": through[1]}) == 1
    assert scene.set_window([0.75, 0.85]) is None  # nothing changed
    colors = scene._actors["airways"][0].mapper.lookup_table.scalar_range
    assert colors == pytest.approx((whole["min"], whole["max"]))  # one value shown: no range of its own
    assert scene.set_window([0.75, 1.0]) is not None  # 0.8 and 1.0: the colors span them
    assert scene._actors["airways"][0].mapper.lookup_table.scalar_range == pytest.approx((0.8, 1.0))
    scene.set_dynamic(False)
    assert scene._actors["airways"][0].mapper.lookup_table.scalar_range == pytest.approx((whole["min"], whole["max"]))

    scene.set_window([whole["min"], whole["max"]])  # the whole range: everything again
    assert (spheres.radii > 0).all()
    assert scene.element_at({"mode": "local", "ray": through[0]}) == 0


def test_the_dynamic_range_follows_the_values_of_the_time_step(tree):
    members = np.array([[[1.0, 2.0], [3.0, 4.0]], [[1.5, 2.5], [3.5, 4.5]]])  # (run, time, element)
    mean = members.mean(axis=0)  # step 0: 1.25, 2.25; step 1: 3.25, 4.25
    pressure = TimeQuantity("pressure (mean)", "pressure [Pa]", mean, mean + 1, members=members, unit="Pa")
    scene = LungScene(tree, times=[0.1, 0.2], quantities=[pressure])
    field = scene.fields["pressure (mean)"]
    scene.show("pressure (mean)")
    ((airway, *_),) = scene._painted
    assert scene.dynamic and scene.paint(1)["zoomed"]  # the range of step 1
    assert airway.mapper.lookup_table.scalar_range == pytest.approx(field_range(field, 1))

    legend = scene.set_dynamic(False)
    assert airway.mapper.lookup_table.scalar_range == pytest.approx(field_range(field))
    assert not legend["zoomed"] and scene.paint(0) is None  # the same at every step
    scene.set_dynamic(True)
    scene.paint(1)

    cells, unit = airway.mapper.dataset.n_cells, scene.spheres
    span = scene.legend["range"]
    scene.set_window([4.0, span["max"]])  # both reach into it at step 1: airway 3.25 to 4.25, unit 4.25
    assert airway.mapper.dataset.n_cells == cells and unit.radii[0] > 0
    assert airway.mapper.lookup_table.scalar_range[0] == pytest.approx(4.0)  # within the window
    scene.paint(0)  # neither does at step 0
    assert airway.mapper.dataset.n_cells == 0 and unit.radii[0] == 0
    assert not airway.GetVisibility()  # a part without cells is hidden; a sphere of radius 0 draws nothing
    assert scene.element_at({"mode": "local", "ray": [[0, 0, -50], [0, 0, 50]]}) is None
    scene.paint(1)
    assert airway.GetVisibility() and unit.radii[0] > 0
    assert scene.element_at({"mode": "local", "ray": [[0, 0, -50], [0, 0, 50]]}) == 1  # up the axis: the unit


def test_log_ticks_where_no_power_of_ten_fits():
    ticks = log_ticks(0.01, -0.05, 0.05)
    assert [tick["label"] for tick in ticks] == ["-0.05", "0", "0.05"]
    assert [tick["pos"] for tick in ticks] == pytest.approx([0.0, 50.0, 100.0])


def test_field_values_run_exactly_from_end_to_end():
    start, end = np.array([[0.1, 100.0, np.nan]]), np.array([[-0.2, 101.0, 5.0]])
    field = EndField("f", start, end, -1.0, 1.0)
    element, position = np.array([0, 0, 0, 1, 2, 2]), np.array([0.0, 0.5, 1.0, 1.0, 0.0, 1.0])
    values = end_field_values(field, 0, element, position)
    assert (values[0], values[2], values[3]) == (0.1, -0.2, 101.0)  # 0.1 + (-0.2 - 0.1) is not -0.2
    assert values[1] == pytest.approx(-0.05)
    assert np.isnan(values[4:]).all()  # an element with a NaN end has no values


def drawn(actor) -> np.ndarray:
    """The field values an actor draws: those of its mapper's input, which the browser view gets."""
    actor.mapper.GetInputAlgorithm().Update()
    return np.asarray(pv.wrap(actor.mapper.GetInputDataObject(0, 0)).point_data[FIELD_ARRAY])


def test_scene_colors_paints_and_picks(tree):
    members = np.array([[[1.0, 2.0], [3.0, 4.0]], [[1.5, 2.5], [3.5, 4.5]]])  # (run, time, element)
    mean = members.mean(axis=0)
    pressure = TimeQuantity("pressure (mean)", "pressure [Pa]", mean, mean + 1, members=members, unit="Pa")
    scene = LungScene(tree, times=[0.1, 0.2], quantities=[pressure])
    assert scene.options == ["Solid color", "radius", "v0", "pressure (mean)", "pressure (sample)"]
    assert scene.color_by == "Solid color"  # no generation array to start with
    assert [group["items"] for group in scene.groups][1:] == [["pressure (mean)"], ["pressure (sample)"], []]
    assert scene.has_units

    assert scene.show("pressure (mean)")["title"] == "pressure [Pa]"
    assert scene.changes_over_time
    scene.paint(1)
    ((airway, *_),) = scene._painted
    values = drawn(airway)
    assert values.min() == pytest.approx(3.25) and values.max() == pytest.approx(4.25)  # p_1 to p_2
    unit = scene.spheres  # a terminal unit: the color of its entrance value, in the airway's colors
    np.testing.assert_array_equal(unit.colors, sphere_colors(airway.mapper.lookup_table, np.array([4.25]), 1))

    click = {"mode": "local", "ray": [[0, 0, -50], [0, 0, 50]]}  # up the axis, into the terminal unit first
    assert scene.element_at(click) == 1
    scene.set_units_visible(False)
    assert not unit.actor.GetVisibility()
    assert scene.element_at(click) == 0  # then the airway behind it
    assert scene.element_at(None) is None

    assert scene.show("radius")["title"] == "radius"
    assert not scene.changes_over_time


def test_small_trees_are_drawn_whole(tree):
    for mesh in (tree, binary_tree(4)):  # 2 and 23 elements
        scene = LungScene(mesh)
        assert scene.overview is None
        airways = build_geometry(mesh).airways
        assert sum(actor.mapper.dataset.n_points for actor in scene._actors["airways"]) == airways.n_points
        units = np.flatnonzero(np.asarray(mesh.cell_data["v0"]) > 0)
        np.testing.assert_array_equal(scene.spheres.elements, units)  # a sphere for each terminal unit
        assert scene.spheres.points.n_points == units.size


def test_scene_without_quantities_has_nothing_to_pick(tree):
    scene = LungScene(tree)
    assert scene.groups == [{"title": "Constant over time", "items": ["Solid color", "radius", "v0"]}]
    assert scene.element_at({"mode": "local", "ray": [[-50, 0, -5], [50, 0, -5]]}) is None


def test_front_view_and_lung_accept_a_tree():
    mesh = binary_tree(4)
    assert (mesh.n_cells, np.count_nonzero(mesh.cell_data["v0"])) == (15 + 8, 8)  # airways and terminal units
    tree = analyse_tree(mesh)
    assert len(tree.lobes) == 2
    np.testing.assert_array_equal(mesh_nodes(mesh, tube_radii(mesh)).positions[tree.inlet_node], [0.0, 0.0, 0.0])
    for given, analysed in zip(front_view(mesh, tree), front_view(mesh), strict=True):
        np.testing.assert_array_equal(given, analysed)  # direction, then view-up
    lung = lung_surface(mesh, tree=tree)
    assert lung.n_cells > 0
    np.testing.assert_array_equal(lung.points, lung_surface(mesh).points)


def test_the_scene_analyses_its_tree_once(monkeypatch):
    mesh = binary_tree(4)
    direction, up = front_view(mesh)
    lung = lung_surface(mesh)
    analysed = []

    def counted(mesh):
        analysed.append(mesh)
        return analyse_tree(mesh)

    monkeypatch.setattr("lungscope.views.lung_shape.analyse_tree", counted)
    monkeypatch.setattr("lungscope.views.scene.analyse_tree", counted)
    scene = LungScene(mesh)
    assert len(analysed) == 1
    np.testing.assert_array_equal(scene.lung_actor.mapper.dataset.points, lung.points)  # the same lung
    np.testing.assert_allclose(scene.plotter.camera.direction, direction, atol=1e-12)  # and the same front view
    np.testing.assert_allclose(scene.plotter.camera.up, up, atol=1e-12)


def test_run_chart():
    times = np.array([0.1, 0.2, 0.3])
    runs = np.array([[1.0, 2.0, 3.0], [1.1, 2.2, 3.3], [0.9, 1.8, 2.7]])
    chart = run_chart(times, runs, "pressure", "Pa", revision="7/pressure")
    assert len(chart.figure["data"]) == 8  # per panel: two band edges, the runs, the mean
    assert chart.figure["layout"]["uirevision"] == "7/pressure"
    assert "template" not in chart.figure["layout"]
    runs_trace = chart.figure["data"][2]
    assert runs_trace["y"].count(None) == 3  # the runs are one line with a gap after each run
    assert chart.readouts[1]["time"] == "t = 0.20 s"
    assert [item["label"] for item in chart.readouts[1]["items"]] == ["mean", "std", "min–max"]
    figure = figure_at(chart, 2)
    assert [shape["x0"] for shape in figure["layout"]["shapes"]] == [0.3, 0.3]
    assert "shapes" not in chart.figure["layout"]  # the cached figure stays without a marker
    assert run_chart(times, np.full((3, 3), np.nan), "pressure", "Pa", revision="x") is None


def test_the_run_chart_draws_the_run_the_view_shows_bold():
    times = np.array([0.1, 0.2, 0.3])
    runs = np.array([[1.0, 2.0, 3.0], [1.1, 2.2, 3.3], [0.9, 1.8, 2.7]])
    chart = run_chart(times, runs, "pressure", "Pa", revision="7/pressure")
    figure = figure_at(chart, 1, run=1, name="sample 1")
    top, bottom = figure["data"][-2:]
    assert (top["name"], top["line"]["width"], top["yaxis"], bottom["yaxis"]) == ("sample 1", 2.5, "y", "y2")
    np.testing.assert_allclose(top["y"], [1.1, 2.2, 3.3])
    np.testing.assert_allclose(bottom["y"], runs[1] - runs.mean(axis=0), atol=1e-9)  # its difference from the mean
    assert len(chart.figure["data"]) == 8  # the cached figure stays without it
    readout = run_readout(chart, 1, run=1, name="sample 1")
    assert readout["items"][0] == {"label": "sample 1", "value": f"{2.2:.{chart.digits}f} Pa"}
    assert readout["items"][1:] == chart.readouts[1]["items"] and readout["time"] == "t = 0.20 s"
    assert run_readout(chart, 1) == chart.readouts[1] and len(figure_at(chart, 1)["data"]) == 8  # no run: as before


def test_the_run_chart_draws_quantile_ranges_around_the_median():
    times = np.linspace(0.1, 1.0, 4)
    runs = np.random.default_rng(5).lognormal(0.0, 0.2, (12, 4))
    chart = run_chart(times, runs, "expansion V/V₀", "", revision="3/expansion", band="quantiles")
    upper, lower = chart.figure["data"][:6], chart.figure["data"][6:]
    assert [trace["name"] for trace in upper] == ["5 %", "5–95 %", "25 %", "25–75 %", "each run", "median"]
    outer_lo, outer_hi, _, inner_hi = upper[:4]
    assert outer_hi["fill"] == inner_hi["fill"] == "tonexty" and outer_hi["fillcolor"] != inner_hi["fillcolor"]
    assert (outer_hi["legendgroup"], inner_hi["legendgroup"]) == ("band", "band 2")
    assert "customdata" not in outer_lo and outer_lo["hovertemplate"].endswith(" · 5 %<extra></extra>")
    median = np.median(runs, axis=0)
    np.testing.assert_allclose(upper[5]["y"], median, atol=1e-5)
    np.testing.assert_allclose(lower[5]["y"], 0.0, atol=1e-9)  # the lower panel: each run minus the median
    assert chart.figure["layout"]["annotations"][1]["text"] == "each run minus the median"
    assert [item["label"] for item in chart.readouts[2]["items"]] == ["median", "25–75 %", "5–95 %"]
    bold = figure_at(chart, 2, run=3, name="sample 3")["data"][-1]
    np.testing.assert_allclose(bold["y"], runs[3] - median, atol=1e-5)


def test_the_histogram_counts_the_runs_at_the_time_step():
    times = np.array([0.1, 0.2, 0.3])
    runs = np.array([[1.0, 2.0, 3.0], [1.0, 2.2, 3.3], [1.0, 1.8, np.nan], [1.0, 2.1, 2.7]])
    chart = run_chart(times, runs, "pressure", "Pa", revision="7/pressure", band="quantiles")
    figure = histogram_at(chart, 1)
    bars, ticks = figure["data"]
    assert len(bars["x"]) == 3 and sum(bars["x"]) == 4  # Sturges' rule: 3 bins for 4 runs
    assert ticks["customdata"] == [0, 1, 2, 3] and ticks["y"] == [2.0, 2.2, 1.8, 2.1]  # a tick per run
    low, high = figure["layout"]["yaxis"]["range"]
    assert 1.7 < low < 1.8 and 2.2 < high < 2.3  # an axis of its own: the values at this step
    assert figure["layout"]["annotations"][0]["text"] == "at t = 0.20 s"
    ranges = [shape for shape in figure["layout"]["shapes"] if shape["type"] == "rect"]
    np.testing.assert_allclose([ranges[0]["y0"], ranges[0]["y1"]], np.quantile(runs[:, 1], [0.05, 0.95]))
    (median,) = [shape for shape in figure["layout"]["shapes"] if shape["type"] == "line"]
    assert median["y0"] == pytest.approx(np.median(runs[:, 1]))

    assert sum(histogram_at(chart, 2)["data"][0]["x"]) == 3  # a run without a value is not counted
    assert histogram_at(chart, 0)["data"][0]["x"] == [4]  # all the same: one bin
    picked = histogram_at(chart, 1, run=2, name="sample 2")
    assert picked["data"][-1]["name"] == "sample 2" and picked["data"][-1]["y"] == [1.8]
    assert (picked["layout"]["shapes"][-1]["y0"], picked["layout"]["shapes"][-1]["line"]["color"]) == (1.8, PICKED_COLOR)
    json.dumps(picked)  # plain data, ready for the page's state
    lonely = run_chart(times, np.array([[1.0, np.nan, 2.0]]), "pressure", "Pa", revision="x")
    assert histogram_at(lonely, 1)["data"] == []  # no run has a value at this step


def test_one_sample_choices_draw_one_run_like_the_mean(tree):
    members = np.array([[[1.0, 2.0], [3.0, 4.0]], [[1.5, 2.5], [3.5, 4.5]]])  # (run, time, element)
    ends = (members - 0.25, members + 0.25)  # each run's values at both ends
    mean = members.mean(axis=0)
    pressure = TimeQuantity(
        "pressure (mean)", "pressure [Pa], mean of 2 samples", mean - 0.25, mean + 0.25,
        members=members, member_label="pressure", unit="Pa", member_ends=ends,
    )
    spread = TimeQuantity("pressure (std)", "spread", mean, mean, uncertain=True, members=members)
    scene = LungScene(tree, times=[0.1, 0.2], quantities=[pressure, spread], samples=[7, 9])
    assert list(scene.runs) == ["pressure (sample)"]  # a mean that carries every run, not a spread
    assert scene.groups[2] == {"title": "One sample, changing over time", "items": ["pressure (sample)"]}
    legend = scene.show("pressure (sample)")
    assert legend["title"] == "pressure [Pa], sample 7" and scene.changes_over_time
    whole = legend["range"]  # the slider's range: that of all runs, the same for every run
    scene.paint(1)
    ((airway, *_),) = scene._painted
    assert drawn(airway).min() == pytest.approx(2.75) and drawn(airway).max() == pytest.approx(3.25)  # run 0's ends
    unit = scene.spheres  # a terminal unit: the color of its entrance value, 3.75
    np.testing.assert_array_equal(unit.colors, sphere_colors(airway.mapper.lookup_table, np.array([3.75]), 1))
    scene.set_window([2.9, 10.0])
    legend = scene.set_run(1)
    assert legend["title"] == "pressure [Pa], sample 9" and scene.run_pick == 1
    assert legend["range"] == whole
    assert scene.is_window([2.9, 10.0])  # another run keeps the value window, as another time step does
    assert drawn(airway).min() == pytest.approx(3.25) and drawn(airway).max() == pytest.approx(3.75)
    assert scene.set_run(5) is not None and scene.run_pick == 1  # beyond the last run: the last
    scene.show("radius")
    assert scene.set_run(0) is None and scene.run_pick == 0  # no run shown: the pick waits for the next
    assert scene.show("pressure (sample)")["title"] == "pressure [Pa], sample 7"
    assert len(scene._run_fields) <= 4
