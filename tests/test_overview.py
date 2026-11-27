"""The overview of large trees: which elements become tubes, lines and dots, and how they are drawn."""

import numpy as np
import pytest
import pyvista as pv
from conftest import binary_tree

from lungscope.views.geometry import mesh_nodes, tube_radii, unit_centres
from lungscope.views.lung_shape import analyse_tree
from lungscope.views.overview import (
    OVERVIEW_ABOVE,
    OVERVIEW_TUBES,
    build_overview,
    hops_from,
    is_large,
    tube_order,
)

TUBE_POINTS = 96  # a capped tube of 24 sides: a ring of points at each end for its side, one for each cap
SPHERE_POINTS = 162  # a joint sphere of 16 x 12: 16 points on each of 10 rings, and the poles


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
    tubes, lines, dots = overview.tubes, overview.lines, overview.dots
    tube_airways = np.flatnonzero(overview.is_tube)
    drawn = np.concatenate([tube_airways, lines.element[::2], dots.element])
    np.testing.assert_array_equal(np.sort(drawn), np.arange(mesh.n_cells))
    np.testing.assert_array_equal(dots.element, np.flatnonzero(np.asarray(mesh.cell_data["v0"]) > 0))
    # a tube airway's points: its tube, and a sphere at every node where it is the thickest element
    owned = np.bincount(overview.nodes.owner, minlength=mesh.n_cells)
    per_element = np.bincount(tubes.element, minlength=mesh.n_cells)
    np.testing.assert_array_equal(per_element, np.where(overview.is_tube, TUBE_POINTS + SPHERE_POINTS * owned, 0))
    np.testing.assert_array_equal(np.unique(tubes.mesh.cell_data["element_index"]), tube_airways)
    assert tubes.mesh.point_data.active_normals is not None  # for smooth shading, computed here once
    for part in (tubes, lines, dots):
        assert part.element.shape == part.position.shape == (part.mesh.n_points,)


def test_lines_run_between_their_airways_ends_and_dots_sit_at_unit_centres():
    mesh = binary_tree(11)
    overview = build_overview(mesh, max_tubes=21)
    lines, dots = overview.lines, overview.dots
    airways = lines.element[::2]
    np.testing.assert_array_equal(lines.element[1::2], airways)
    np.testing.assert_array_equal(lines.position, np.tile([0.0, 1.0], airways.size))  # exactly 0 and 1
    ends = np.asarray(mesh.points)[np.asarray(mesh.cell_connectivity).reshape(-1, 2)]
    np.testing.assert_array_equal(np.reshape(lines.mesh.points, (-1, 2, 3)), ends[airways])
    assert (lines.mesh.n_lines, lines.mesh.n_cells) == (airways.size, airways.size)
    own_points = np.arange(2 * airways.size).reshape(-1, 2)  # no line shares a point with another
    np.testing.assert_array_equal(lines.mesh.lines.reshape(-1, 3)[:, 1:], own_points)
    np.testing.assert_array_equal(lines.mesh.cell_data["element_index"], airways)

    units = dots.element
    np.testing.assert_array_equal(dots.mesh.points, unit_centres(overview.nodes, units))
    np.testing.assert_array_equal(dots.position, 0.0)  # a terminal unit shows its entrance value
    assert (dots.mesh.n_verts, dots.mesh.n_cells) == (units.size, units.size)
    np.testing.assert_array_equal(dots.mesh.cell_data["element_index"], units)


def test_point_budget():
    mesh = binary_tree(11)  # 2,047 airways and 1,024 terminal units
    overview = build_overview(mesh)
    tubes = np.count_nonzero(overview.is_tube)
    spheres = np.count_nonzero(overview.is_tube[overview.nodes.owner])
    assert (tubes, spheres) == (OVERVIEW_TUBES, OVERVIEW_TUBES + 1)  # each tube's lower end, and the inlet
    points = [part.mesh.n_points for part in (overview.tubes, overview.lines, overview.dots)]
    assert points == [TUBE_POINTS * tubes + SPHERE_POINTS * spheres, 2 * (2047 - tubes), 1024]


def test_empty_parts_are_none():
    mesh = binary_tree(10, units=3)  # 1,023 airways and 1,536 terminal units
    assert is_large(mesh)
    overview = build_overview(mesh)
    assert overview.lines is None  # every airway is a tube
    assert np.count_nonzero(overview.is_tube) == 1023 and overview.dots.mesh.n_points == 1536
    assert build_overview(mesh, max_tubes=0).tubes is None
    without_units = binary_tree(11)
    del without_units.cell_data["v0"]
    assert build_overview(without_units).dots is None
