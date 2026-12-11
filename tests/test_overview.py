"""The overview of large trees: which elements become tubes and lines, and how they are drawn."""

import itertools

import numpy as np
import pytest
import pyvista as pv
from conftest import binary_tree

from lungscope.analysis import TimeQuantity
from lungscope.views.coloring import (
    FIELD_ARRAY,
    NOT_DEFINED_COLOR,
    SOLID_COLOR,
    color_legend,
    color_spec,
    drawn_values,
    end_field_values,
    field_legend,
    field_range,
    lookup,
)
from lungscope.views.geometry import mesh_nodes, tube_radii
from lungscope.views.lung_shape import analyse_tree
from lungscope.views.overview import (
    OVERVIEW_ABOVE,
    OVERVIEW_TUBES,
    build_overview,
    hops_from,
    is_large,
    overview_note,
    tube_order,
)
from lungscope.views.scene import LungScene
from lungscope.views.spheres import DIRECTION_ARRAY, sphere_colors

TUBE_POINTS = 96  # a capped tube of 24 sides: a ring of points at each end for its side, one for each cap
SPHERE_POINTS = 162  # a joint sphere of 16 x 12: 16 points on each of 10 rings, and the poles
WITHOUT_VALUES = [5, 2046, 2047]  # binary_tree(11): a tube airway, the thinnest airway (a line), a terminal unit


def chain(count: int, cell_type=pv.CellType.LINE) -> pv.UnstructuredGrid:
    """``count`` elements in a row along x, each a cell of two points."""
    points = np.column_stack([np.arange(count + 1.0), np.zeros(count + 1), np.zeros(count + 1)])
    cells = np.column_stack([np.full(count, 2), np.arange(count), np.arange(1, count + 1)]).ravel()
    return pv.UnstructuredGrid(cells, np.full(count, cell_type, dtype=np.uint8), points)


def test_trees_of_more_than_2000_lines_are_large():
    assert binary_tree(11).n_cells == 3071 and is_large(binary_tree(11))
    assert not is_large(binary_tree(10))  # 1,535 elements
    assert not is_large(binary_tree(4))  # 23, like the small study
    assert not is_large(chain(OVERVIEW_ABOVE)) and is_large(chain(OVERVIEW_ABOVE + 1))
    polylines = chain(3000, pv.CellType.POLY_LINE)
    assert not is_large(polylines)  # drawn whole
    with pytest.raises(ValueError, match="LINE cells"):
        build_overview(polylines)


def test_hops_from_the_inlet():
    mesh = binary_tree(11)
    nodes = mesh_nodes(mesh, tube_radii(mesh))
    generation = np.asarray(mesh.cell_data["generation"])
    hops = hops_from(nodes, analyse_tree(mesh).inlet_node)
    np.testing.assert_array_equal(hops, np.where(generation >= 0, generation, 11))  # the units follow generation 10
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0], [6.0, 0.0, 0.0]])
    cells = np.array([2, 0, 1, 2, 1, 2, 2, 3, 4])  # the last element does not touch the others
    apart = pv.UnstructuredGrid(cells, np.full(3, pv.CellType.LINE, dtype=np.uint8), points)
    assert list(hops_from(mesh_nodes(apart, tube_radii(apart)), 0)) == [0, 1, -1]  # node 0 is the one at x = 0


def test_tube_order():
    airways, radii = np.array([0, 1, 2, 3]), np.array([1.0, 2.0, 2.0, 0.5])
    assert list(tube_order(airways, radii)) == [1, 2, 0, 3]  # the thickest first, then the element order
    hops = np.array([2, 0, -1, 1])
    assert list(tube_order(airways, np.ones(4), hops)) == [1, 3, 0, 2]  # equally thick: the nearest first
    assert list(tube_order(airways, radii, hops)) == [1, 2, 0, 3]


def test_the_thickest_airways_are_tubes():
    mesh = binary_tree(11)
    radius, generation = np.asarray(mesh.cell_data["radius"]), np.asarray(mesh.cell_data["generation"])
    airways = np.flatnonzero(generation >= 0)
    thickest = np.sort(radius[airways])[::-1]
    assert thickest[20] > thickest[21] + 1e-6  # 0.8**5 and 0.8**2 * 0.7**2: no tie at the cut
    tubes = np.flatnonzero(build_overview(mesh, max_tubes=21).is_tube)
    np.testing.assert_array_equal(tubes, airways[radius[airways] >= thickest[20]])
    assert generation[tubes].max() == 5  # the thickest airway of generation 5 is thicker than most of generation 4


def test_equally_thick_airways_go_by_hops_from_the_inlet():
    mesh = binary_tree(11)
    del mesh.cell_data["radius"]  # as in 4C's result files: every airway gets the same thin tube
    generation = np.asarray(mesh.cell_data["generation"])
    tubes = np.flatnonzero(build_overview(mesh, max_tubes=31).is_tube)
    np.testing.assert_array_equal(tubes, np.flatnonzero((generation >= 0) & (generation <= 4)))  # 1 + 2 + ... + 16


def test_every_element_is_drawn_once_and_spheres_sit_at_the_nodes_tubes_own():
    mesh = binary_tree(11)
    overview = build_overview(mesh, max_tubes=21)
    tubes, lines = overview.tubes, overview.lines
    tube_airways = np.flatnonzero(overview.is_tube)
    units = np.flatnonzero(np.asarray(mesh.cell_data["v0"]) > 0)  # spheres of their own (see test_spheres)
    drawn = np.concatenate([tube_airways, lines.element[::2], units])
    np.testing.assert_array_equal(np.sort(drawn), np.arange(mesh.n_cells))
    # a tube airway's points: its tube, and a sphere at every node where it is the thickest element
    owned = np.bincount(overview.nodes.owner, minlength=mesh.n_cells)
    per_element = np.bincount(tubes.element, minlength=mesh.n_cells)
    np.testing.assert_array_equal(per_element, np.where(overview.is_tube, TUBE_POINTS + SPHERE_POINTS * owned, 0))
    np.testing.assert_array_equal(np.unique(tubes.mesh.cell_data["element_index"]), tube_airways)
    assert tubes.mesh.point_data.active_normals is not None  # for smooth shading, computed here once
    for part in (tubes, lines):
        assert part.element.shape == part.position.shape == (part.mesh.n_points,)


def test_lines_run_between_their_airways_ends():
    mesh = binary_tree(11)
    overview = build_overview(mesh, max_tubes=21)
    lines = overview.lines
    airways = lines.element[::2]
    np.testing.assert_array_equal(lines.element[1::2], airways)
    np.testing.assert_array_equal(lines.position, np.tile([0.0, 1.0], airways.size))  # exactly 0 and 1
    ends = np.asarray(mesh.points)[np.asarray(mesh.cell_connectivity).reshape(-1, 2)]
    np.testing.assert_array_equal(np.reshape(lines.mesh.points, (-1, 2, 3)), ends[airways])
    assert (lines.mesh.n_lines, lines.mesh.n_cells) == (airways.size, airways.size)
    own_points = np.arange(2 * airways.size).reshape(-1, 2)  # no line shares a point with another
    np.testing.assert_array_equal(lines.mesh.lines.reshape(-1, 3)[:, 1:], own_points)
    np.testing.assert_array_equal(lines.mesh.cell_data["element_index"], airways)


def test_point_budget():
    mesh = binary_tree(11)  # 2,047 airways and 1,024 terminal units
    overview = build_overview(mesh)
    tubes = np.count_nonzero(overview.is_tube)
    spheres = np.count_nonzero(overview.is_tube[overview.nodes.owner])
    assert (tubes, spheres) == (OVERVIEW_TUBES, OVERVIEW_TUBES + 1)  # each tube's lower end, and the inlet
    points = [part.mesh.n_points for part in (overview.tubes, overview.lines)]
    assert points == [TUBE_POINTS * tubes + SPHERE_POINTS * spheres, 2 * (2047 - tubes)]


def test_empty_parts_are_none():
    mesh = binary_tree(10, units=3)  # 1,023 airways and 1,536 terminal units
    assert is_large(mesh)
    overview = build_overview(mesh)
    assert overview.lines is None  # every airway is a tube
    assert np.count_nonzero(overview.is_tube) == 1023
    assert build_overview(mesh, max_tubes=0).tubes is None


def large_scene() -> LungScene:
    """The scene of binary_tree(11) with a pressure over 3 time steps, and cell arrays as in 4C's input.

    block_id tells airways (1) from terminal units (2), so radius is not defined on the terminal
    units; lobe has three classes, and none on the terminal units. The pressure has values of
    both signs, and none on the elements WITHOUT_VALUES.
    """
    mesh = binary_tree(11)
    units = np.asarray(mesh.cell_data["v0"]) > 0
    mesh.cell_data["block_id"] = np.where(units, 2, 1)
    mesh.cell_data["lobe"] = np.where(units, np.nan, np.arange(mesh.n_cells) % 3)
    rng = np.random.default_rng(0)
    start = rng.normal(0.0, 10.0, (3, mesh.n_cells))
    end = start + rng.normal(0.0, 1.0, start.shape)
    start[:, WITHOUT_VALUES] = end[:, WITHOUT_VALUES] = np.nan
    pressure = TimeQuantity("pressure (mean)", "pressure [Pa]", start, end, signed=True, unit="Pa")
    return LungScene(mesh, times=[0.1, 0.2, 0.3], quantities=[pressure])


def made_by_add_mesh(**kwargs) -> pv.LookupTable:
    """The lookup table that add_mesh makes of its keyword arguments, as for a tree drawn whole."""
    sphere = pv.Sphere()
    actor = pv.Plotter(off_screen=True).add_mesh(sphere, scalars=np.zeros(sphere.n_points), **kwargs)
    return actor.mapper.lookup_table


def value_arrays(scene: LungScene) -> list:
    """The value array (FIELD_ARRAY) that each part of the overview draws, as vtk objects."""
    return [drawn.GetPointData().GetArray(FIELD_ARRAY) for _, drawn, *_ in scene._painted]


def shapes(scene: LungScene) -> list:
    """What the overview draws its values on, as vtk objects: the points, normals and cells of its parts,
    and the points of the terminal units' spheres with the direction each lies in."""
    found = []
    for _, drawn, *_ in scene._painted:
        found += [drawn.GetPoints().GetData(), drawn.GetPointData().GetNormals()]
        found += [drawn.GetPolys(), drawn.GetLines(), drawn.GetVerts()]
    points = scene.spheres.points
    return [*found, points.GetPoints().GetData(), points.GetPointData().GetArray(DIRECTION_ARRAY)]


def test_the_overview_keeps_its_actors_through_every_coloring():
    scene = large_scene()
    assert scene.overview is not None and is_large(scene.mesh)
    tubes, lines = (actor for actor, *_ in scene._painted)
    assert scene._actors == {"airways": [tubes, lines]}
    actors = list(scene.plotter.renderer.actors.values())
    assert len(actors) == 4 and scene.spheres.actor in actors  # the two parts, the terminal units' spheres, the lung
    kept = shapes(scene)
    assert kept[1] is not None  # the tubes' normals, for smooth shading
    gray = np.asarray(pv.Color(NOT_DEFINED_COLOR).int_rgb, dtype=np.uint8)
    for name in ("radius", "lobe", "pressure (mean)", "Solid color", "generation", "pressure (mean)", "radius"):
        before = value_arrays(scene)
        legend = scene.show(name)
        assert all(a is b for a, b in zip(scene.plotter.renderer.actors.values(), actors, strict=True))
        colors = scene.spheres.colors
        if name == "Solid color":
            assert legend is None  # no sizes to explain either: the scene has no expansion
            for actor, *_ in scene._painted:
                assert not actor.mapper.scalar_visibility and actor.prop.color == SOLID_COLOR
            np.testing.assert_array_equal(colors, np.tile(pv.Color(SOLID_COLOR).int_rgb, (len(colors), 1)))
            continue
        tables = [actor.mapper.lookup_table for actor, *_ in scene._painted]
        assert tables[0] is tables[1]  # one lookup table for the two parts
        assert legend.pop("note") == overview_note(scene.overview)  # what is drawn as lines
        assert "size" not in legend
        field = scene.fields.get(name)
        if field is not None:
            assert field.log_from is None  # sizes that span less than LOG_SPAN: a linear scale
            assert legend == field_legend(field, 0)  # the range of the shown step
            reference = made_by_add_mesh(cmap=field.cmap, clim=field_range(field, 0))
        else:
            spec = color_spec(scene.mesh, name)
            assert legend == color_legend(spec)
            reference = made_by_add_mesh(**lookup(spec))  # as color_parts colors a tree drawn whole
            assert tables[0].n_values == (spec.n_classes or 256)
            for _, drawn, element, _ in scene._painted:  # each element's value, NaN where it is not defined
                expected = np.where(spec.undefined, np.nan, spec.values)[element]
                np.testing.assert_array_equal(drawn.point_data[FIELD_ARRAY], expected)
        np.testing.assert_array_equal(tables[0].values, reference.values)
        assert tables[0].scalar_range == reference.scalar_range
        assert tables[0].nan_color == NOT_DEFINED_COLOR
        for actor, *_ in scene._painted:
            assert actor.mapper.scalar_visibility and actor.mapper.scalar_range == reference.scalar_range
        # the terminal units in the same colors: their values through the same lookup table
        units = scene.spheres.elements
        if field is not None:
            values = drawn_values(field, 0, units, np.zeros(len(units)))  # a unit's entrance value
        else:
            values = np.where(spec.undefined, np.nan, spec.values)[units]
        np.testing.assert_array_equal(colors, sphere_colors(tables[0], values, len(units)))
        # new arrays, which the browser gets anew; nothing else is new
        assert all(new is not old for new, old in zip(value_arrays(scene), before, strict=True))
        assert all(a is b for a, b in zip(shapes(scene), kept, strict=True))
    np.testing.assert_array_equal(scene.spheres.colors, np.tile(gray, (len(units), 1)))  # no radius on the units


def test_the_overview_draws_a_quantity_from_its_first_end_to_its_last():
    scene = large_scene()
    tube, line, unit = WITHOUT_VALUES
    assert scene.overview.is_tube[tube] and not scene.overview.is_tube[line] and scene.units[unit]
    scene.show("pressure (mean)")
    field = scene.fields["pressure (mean)"]
    (tube_actor, tubes, *tube_points), (_, lines, line_element, _) = scene._painted
    spheres = scene.spheres
    gray = np.asarray(pv.Color(NOT_DEFINED_COLOR).int_rgb, dtype=np.uint8)
    for step in (0, 2):
        before = value_arrays(scene)
        scene.paint(step)
        assert all(new is not old for new, old in zip(value_arrays(scene), before, strict=True))
        start, end = field.start[step], field.end[step]
        values = np.asarray(lines.point_data[FIELD_ARRAY])
        np.testing.assert_array_equal(values[0::2], start[line_element[0::2]])  # exactly p_1 at the first end
        np.testing.assert_array_equal(values[1::2], end[line_element[1::2]])  # and p_2 at the last one
        np.testing.assert_array_equal(tubes.point_data[FIELD_ARRAY], end_field_values(field, step, *tube_points))
        for drawn, element in ((tubes, tube_points[0]), (lines, line_element)):
            without = np.isin(element, WITHOUT_VALUES)
            assert without.any()
            assert np.isnan(drawn.point_data[FIELD_ARRAY][without]).all()  # drawn gray
            assert np.isfinite(drawn.point_data[FIELD_ARRAY][~without]).all()
        # a terminal unit: the color of its entrance value, gray where it has none
        table = tube_actor.mapper.lookup_table
        np.testing.assert_array_equal(spheres.colors, sphere_colors(table, start[spheres.elements], len(spheres.elements)))
        without = np.isin(spheres.elements, WITHOUT_VALUES)
        assert without.any() and (spheres.colors[without] == gray).all()


def test_a_large_tree_is_framed_without_the_lung():
    def framing(scene: LungScene, bounds) -> tuple:
        """Where VTK's camera reset puts the focal point for bounds, and the distance that fits them."""
        fit = np.reshape(bounds, (3, 2))
        radius = 0.5 * np.linalg.norm(fit[:, 1] - fit[:, 0])
        return fit.mean(axis=1), radius / np.sin(np.radians(scene.plotter.camera.view_angle / 2))

    scene = large_scene()
    overview = scene.overview
    largest = scene.spheres.largest  # the terminal units' spheres at their largest, on their airways' tips
    centres = scene.spheres.tips + largest * scene.spheres.directions
    spheres = np.column_stack([centres.min(axis=0) - largest, centres.max(axis=0) + largest])
    boxes = np.array([np.reshape(overview.tubes.mesh.bounds, (3, 2)), np.reshape(overview.lines.mesh.bounds, (3, 2)), spheres])
    tree = np.column_stack([boxes[:, :, 0].min(axis=0), boxes[:, :, 1].max(axis=0)]).ravel()
    centre, distance = framing(scene, tree)
    np.testing.assert_allclose(scene.plotter.camera.focal_point, centre, rtol=0, atol=1e-9)
    np.testing.assert_allclose(scene.plotter.camera.distance, distance, rtol=1e-9)
    with_lung, _ = framing(scene, scene.plotter.bounds)
    assert np.linalg.norm(with_lung - centre) > 1  # the lung would move the view
    camera = scene.plotter.camera
    np.testing.assert_allclose(camera.direction, -analyse_tree(scene.mesh).anterior, atol=1e-12)
    corners = np.array(list(itertools.product(*np.reshape(scene.plotter.bounds, (3, 2)))))
    depths = (corners - np.asarray(camera.position)) @ np.asarray(camera.direction)
    assert camera.clipping_range[0] <= depths.min() and depths.max() <= camera.clipping_range[1]  # the lung too
    small = LungScene(binary_tree(4))  # drawn whole: framed on everything, as before
    centre, distance = framing(small, small.plotter.bounds)
    np.testing.assert_allclose(small.plotter.camera.focal_point, centre, rtol=0, atol=1e-9)
    np.testing.assert_allclose(small.plotter.camera.distance, distance, rtol=1e-9)


def test_a_large_tree_without_lines_and_a_small_one_as_an_overview():
    mesh = binary_tree(10, units=3)  # more than 2,000 elements, but only 1,023 airways: all of them tubes
    scene = LungScene(mesh)
    assert scene.overview.lines is None
    (tubes,) = (actor for actor, *_ in scene._painted)
    assert scene._actors == {"airways": [tubes]} and scene.spheres.elements.size == 1536
    assert scene.show("radius")["title"] == "radius"
    small = LungScene(binary_tree(4), overview=True)  # 15 airways, all of them tubes
    assert small.overview.lines is None and len(small._painted) == 1
    assert LungScene(binary_tree(4)).overview is None  # drawn whole by default
    without_units = binary_tree(11)
    del without_units.cell_data["v0"]
    scene = LungScene(without_units)
    assert scene.spheres is None and not scene.has_units and scene.overview is not None


def test_the_legend_notes_what_the_overview_draws_as_lines():
    scene = large_scene()
    note = "Airways of radius under 0.06884 are drawn as lines."
    assert scene.legend["note"] == note and scene.show("pressure (mean)")["note"] == note
    assert scene.show("Solid color") is None  # no legend, and so no note
    overview = scene.overview
    thinnest = overview.radii[overview.is_tube].min()  # 0.8**4 * 0.7**5, which the note rounds down; 36 lines too
    assert 0.06884 < thinnest < 0.06885 and overview.radii[overview.lines.element].max() == thinnest
    assert "note" not in LungScene(binary_tree(4)).legend  # a tree drawn whole

    mesh = binary_tree(11)
    del mesh.cell_data["radius"]  # every airway equally thick: the tubes are the airways nearest the inlet
    assert overview_note(build_overview(mesh)) == "Airways other than the 1,024 tubes are drawn as lines."
    assert overview_note(build_overview(binary_tree(11), max_tubes=0)) == "All airways are drawn as lines."
    assert overview_note(build_overview(binary_tree(10, units=3))) is None  # no lines
    without_units = binary_tree(4)
    del without_units.cell_data["v0"]  # 23 airways; the 7 thickest are 0.512 and more, the next 0.49
    assert overview_note(build_overview(without_units, max_tubes=7)) == "Airways of radius under 0.512 are drawn as lines."
    assert overview_note(build_overview(without_units)) is None  # only tubes
