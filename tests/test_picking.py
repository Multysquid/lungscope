"""Picking on the overview of a large tree: the tree picker, which counts in pixels of the view, and the
line of sight from the camera, no browser."""

import numpy as np
import pytest
import pyvista as pv
from conftest import binary_tree

from lungscope.views.geometry import SPHERE_SCALE
from lungscope.views.overview import build_overview
from lungscope.views.picking import (
    PICK_PIXELS,
    ElementPicker,
    TreePicker,
    ViewPoint,
    display_ray,
    pointer_view,
)
from lungscope.views.spheres import unit_anchors

SIDE = 200  # pixels: the views of these tests are square
DOWN = ([0.0, 0.0, 20.0], [0.0, 0.0, -20.0])  # a line of sight down the z axis
PIXEL = 0.01  # a pixel 0.01 wide at every depth (parallel projection)
EXACT = 1e-6  # pixels so small that only what the line of sight passes through is under it or near it
TUBE = ([[[-5.0, 0.0, 0.0], [5.0, 0.0, 0.0]]], [1.0], [0])  # element 0 across the line of sight, radius 1
THINNER = 0.96  # the drawn cylinders (24 sides) and joint spheres (16 x 12) are at least 0.991 and 0.971 radii thick


def looking(near, far, pixel: float = PIXEL, perspective: bool = False, scale: float = 1.0) -> ViewPoint:
    """The middle of a view whose line of sight runs from ``near`` to ``far``, with pixels ``pixel`` wide:
    in parallel projection everywhere, in perspective one unit before ``near``, where the camera is.
    ``scale`` pixels make a CSS pixel."""
    near, far = np.asarray(near, dtype=float), np.asarray(far, dtype=float)
    length = float(np.linalg.norm(far - near))
    direction = (far - near) / length
    across = np.eye(3)[np.argmin(np.abs(direction))]
    camera = pv.Camera()
    camera.position, camera.focal_point = near - direction, far
    camera.up = across - (across @ direction) * direction
    camera.clipping_range = (1.0, 1.0 + length)
    if perspective:
        camera.view_angle = 2 * np.degrees(np.arctan(pixel * SIDE / 2))
    else:
        camera.parallel_projection, camera.parallel_scale = True, pixel * SIDE / 2
    return ViewPoint.of(camera, SIDE / 2, SIDE / 2, SIDE, SIDE, scale)


def line(y: float, z: float, element: int) -> tuple:
    """A line across the line of sight at height z, y beside it."""
    return [[[-5.0, y, z], [5.0, y, z]]], [element]


def test_tree_picker_takes_what_is_under_the_cursor():
    down = looking(*DOWN)
    assert TreePicker(tubes=TUBE, lines=line(0.0, 3.0, 1)).pick(down) == 1  # a line in front of a tube
    assert TreePicker(tubes=TUBE, lines=line(0.004, 3.0, 1)).pick(down) == 1  # 0.4 px off: 1 px wide
    assert TreePicker(tubes=TUBE, lines=line(0.008, 3.0, 1)).pick(down) == 0  # 0.8 px off: the tube
    assert TreePicker(tubes=TUBE, lines=line(0.02, 3.0, 1)).pick(down) == 0  # 2 px beside a tube hit
    assert TreePicker(tubes=TUBE, lines=line(0.0, -3.0, 1)).pick(down) == 0  # a line behind the tube
    up = looking(*DOWN[::-1])
    assert TreePicker(tubes=TUBE, lines=line(0.0, -3.0, 1)).pick(up) == 1  # seen from below
    beside = ([[[-5.0, 1.003, 0.0], [5.0, 1.003, 0.0]]], [1.0], [0])  # its side 0.3 px beside the line of sight
    assert TreePicker(tubes=beside, lines=line(0.004, -3.0, 1)).pick(down) == 1  # what is drawn there
    unit = TreePicker(tubes=TUBE, units=([[0.009, 0.0, 3.0]], [0.05], [9]))  # a unit's sphere in front
    assert unit.pick(down) == 9
    joint = TreePicker(tubes=TUBE, spheres=([[0.0, 0.0, 5.0]], [0.5], [7]))
    assert joint.pick(down) == 7  # a joint sphere belongs to the element that owns it
    tube = TreePicker(tubes=TUBE)
    assert tube.pick(looking([-20.0, 0.0, 0.0], [20.0, 0.0, 0.0], EXACT)) == 0  # along the axis, through a cap
    assert tube.pick(looking([-20.0, 0.0, 0.9], [20.0, 0.0, 0.9], EXACT)) == 0  # inside, along the side
    assert tube.pick(looking([-20.0, 0.0, 1.1], [20.0, 0.0, 1.1], EXACT)) is None  # outside
    assert tube.pick(looking([6.5, 0.0, 20.0], [6.5, 0.0, -20.0], EXACT)) is None  # beyond the cap
    assert tube.pick(looking([0.0, 0.0, 20.0], [0.0, 0.0, 5.0])) is None  # it lies beyond the far end


def test_tree_picker_takes_units_and_lines_where_they_are_drawn():
    down = looking(*DOWN)  # screen x runs along x, screen y against y
    behind = line(0.0, -3.0, 1)  # under the pointer, behind the rest
    # a terminal unit is a sphere: in front of the line where the line of sight passes through it, even
    # near its rim; not just beside it, nor while it is drawn with radius 0 (hidden by the value window)
    # (spheres 5 px in radius, their centres 4.95 and 5.09 px off the line of sight)
    assert TreePicker(lines=behind, units=([[0.035, -0.035, 3.0]], [0.05], [9])).pick(down) == 9
    assert TreePicker(lines=behind, units=([[0.036, -0.036, 3.0]], [0.05], [9])).pick(down) == 1
    assert TreePicker(lines=behind, units=([[0.0, 0.0, 3.0]], [0.0], [9])).pick(down) == 1
    # a line is a band 1 px wide between its ends, without round caps: ending 0.3 px before the pointer, in
    # line with it, or beginning 0.3 px after it, it leaves the pointer's pixel to the tube behind
    for ends in ([[-1.0, 0.0, 3.0], [-0.003, 0.0, 3.0]], [[0.003, 0.0, 3.0], [1.0, 0.0, 3.0]]):
        assert TreePicker(tubes=TUBE, lines=([ends], [1])).pick(down) == 0
    offset = 0.0045 * np.sqrt(2)  # x + y = offset: a line at 45 degrees, 0.45 px from the line of sight
    diagonal = [[[offset + 1.0, -1.0, 3.0], [offset - 1.0, 1.0, 3.0]]], [1]
    assert TreePicker(tubes=TUBE, lines=diagonal).pick(down) == 1  # the band covers the pixel's centre


def test_view_point_cuts_segments_at_the_clipping_planes():
    camera = pv.Camera()
    camera.position, camera.focal_point, camera.up = (0.0, 0.0, 10.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    camera.clipping_range = (1.0, 20.0)  # the near plane at z = 9, the far one at z = -10
    view = ViewPoint.of(camera, 100.0, 100.0, 200.0, 200.0)
    first = [[1.0, 0.0, 20.0], [1.0, 1.0, -30.0], [0.0, 1.0, 15.0], [2.0, 0.0, 5.0]]
    last = [[1.0, 0.0, 0.0], [1.0, 1.0, 5.0], [0.0, 1.0, 12.0], [2.0, 2.0, 5.0]]
    a, b, seen = view.segments_on_screen(first, last)
    assert seen.tolist() == [True, True, False, True]  # the third lies behind the camera
    cut = [[1.0, 0.0, 9.0], [1.0, 1.0, -10.0], first[3]]  # the first from behind the camera, the second from beyond
    np.testing.assert_allclose(a[[0, 1, 3]], view.to_screen(cut), rtol=0, atol=1e-9)
    np.testing.assert_allclose(b[[0, 1, 3]], view.to_screen([last[0], last[1], last[3]]), rtol=0, atol=1e-9)


def test_tree_picker_tolerance():
    assert PICK_PIXELS == 4
    down = looking(*DOWN)
    small = [0.005, 0.005]  # spheres of terminal units, half a pixel in radius
    unit = TreePicker(units=([[0.035, 0.0, 0.0]], small[:1], [9]))  # its rim 3 px beside the line of sight
    assert unit.pick(down) == 9
    assert unit.pick(down, reach=2) is None
    assert unit.pick(down, ["airways"]) is None  # hidden terminal units are never picked
    assert unit.pick(looking(*DOWN, scale=0.5)) is None  # the reach counts CSS pixels: here 3 px are 6 CSS px
    under = TreePicker(lines=line(0.03, 0.0, 1), units=([[0.0, 0.0, 0.0]], small[:1], [9]))
    assert under.pick(down) == 9
    assert under.pick(down, ["airways"]) == 1  # the units hidden: the line 3 px away
    assert under.pick(looking(*DOWN, EXACT), ["airways"]) is None  # tiny pixels: only what the line of sight hits
    # the nearest within reach, then the front-most
    assert TreePicker(units=([[0.04, 0.0, 5.0], [0.035, 0.0, -5.0]], small, [12, 13])).pick(down) == 13
    assert TreePicker(units=([[0.035, 0.0, -5.0], [0.0, 0.035, 5.0]], small, [13, 12])).pick(down) == 12
    # in perspective a pixel grows with the depth: of two units as far off the line of sight, the far one
    # is fewer pixels off
    perspective = looking(*DOWN, 0.001, perspective=True)  # 0.001 per unit of depth from the camera at z = 21
    tiny = [1e-4, 1e-4]
    units = TreePicker(units=([[0.0, 0.09, 10.0], [0.09, 0.0, -10.0]], tiny, [11, 10]))
    assert units.pick(perspective) == 10  # 2.9 px off at depth 31; the other 8.2 px off at depth 11
    assert TreePicker(units=([[0.0, 0.09, 10.0]], tiny[:1], [11])).pick(perspective) is None


def test_tree_picker_counts_device_pixels():
    # The browser draws the view in device pixels; a click is picked at the centre of the one under the
    # pointer, and a line is 1 device pixel wide (half a CSS pixel at a devicePixelRatio of 2).
    camera = pv.Camera()
    camera.position, camera.focal_point, camera.up = (0.0, 0.0, 20.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    camera.clipping_range = (1.0, 40.0)
    camera.parallel_projection, camera.parallel_scale = True, PIXEL * SIDE / 2  # a CSS pixel is 0.01 wide
    view = pointer_view(camera, 100.0, 100.0, SIDE, SIDE)  # a mouse at whole pixels: at a pixel's corner
    assert (view.x, view.y, view.width, view.height, view.scale) == (100.5, 100.5, SIDE, SIDE, 1.0)
    # a line 0.3 px below the centre of the pixel under the pointer is drawn there, 0.8 px below its corner
    assert TreePicker(tubes=TUBE, lines=line(-0.008, 3.0, 1)).pick(view) == 1  # (screen y runs down)
    assert TreePicker(tubes=TUBE, lines=line(-0.008, 3.0, 1)).pick(view.moved(100.0, 100.0)) == 0
    for ratio, wanted in ((1.0, 1), (2.0, 0)):  # a line 0.4 CSS px from the line of sight
        view = pointer_view(camera, 100.25, 100.25, SIDE, SIDE, ratio)
        y = view.sight()[0][1] + 0.004
        beside = [[[-5.0, y, 3.0], [5.0, y, 3.0]]], [1]
        assert TreePicker(tubes=TUBE, lines=beside).pick(view) == wanted
    view = pointer_view(camera, 100.25, 100.75, SIDE, SIDE, 2.0)
    assert (view.x, view.y, view.width, view.height, view.scale) == (200.5, 201.5, 2 * SIDE, 2 * SIDE, 2.0)
    assert pointer_view(camera, 17 / 1.75, 0.0, SIDE, SIDE, 1.75).x == 17.5  # on device pixel 17, not 16
    view = pointer_view(camera, 10.0, 0.0, 1000.4, 600.0)  # trame-vtk's canvas: 1,000 x 600 device pixels
    assert (view.width, view.height, view.x) == (1000.0, 600.0, 9.5)


def tube_shapes(overview, thinner: int | None = None) -> dict:
    """The tubes and joint spheres that an overview draws, for TreePicker; those of element ``thinner``
    THINNER times as thick."""
    nodes, radii = overview.nodes, overview.radii
    radii = np.where(np.arange(radii.size) == thinner, THINNER * radii, radii)
    tubes = np.flatnonzero(overview.is_tube)
    joints = np.flatnonzero(overview.is_tube[nodes.owner])
    owner = nodes.owner[joints]
    return {
        "tubes": (nodes.positions[nodes.ends[tubes]], radii[tubes], tubes),
        "spheres": (nodes.positions[joints], SPHERE_SCALE * radii[owner], owner),
    }


def test_tree_picker_agrees_with_element_picker():
    """Lines of sight through random points of the tubes' axes, in random directions, find the element whose
    drawn cells they meet first, wherever this is certain: the drawn cells lie between the exact shapes and
    shapes THINNER times as thick, so a line of sight that meets the found element's thinner shapes before
    the exact shapes of any other element meets its cells first."""
    overview = build_overview(binary_tree(11))
    cells = ElementPicker({"airways": overview.tubes.mesh})
    picker, exact = TreePicker.of(overview), TreePicker(**tube_shapes(overview))
    nodes, tubes = overview.nodes, np.flatnonzero(overview.is_tube)
    rng = np.random.default_rng(0)
    compared = 0
    for _ in range(400):
        first, last = nodes.positions[nodes.ends[rng.choice(tubes)]]
        aim = first + rng.uniform(0.05, 0.95) * (last - first)
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        near, far = aim - 100 * direction, aim + 100 * direction
        view = looking(near, far, EXACT)
        found = picker.pick(view)
        assert found is not None and found == exact.pick(view)
        if TreePicker(**tube_shapes(overview, thinner=found)).pick(view) == found:
            assert cells.pick(near, far) == found
            compared += 1
    assert compared >= 340  # 369 here; 355 to 369 with other seeds


def test_tree_picker_of_an_overview_without_lines():
    mesh = binary_tree(10, units=3)  # more than 2,000 elements, but every airway is a tube
    # terminal units 1 long, so that their spheres reach out of the joint spheres where they hang
    is_unit = np.asarray(mesh.cell_data["v0"]) > 0
    ends = np.asarray(mesh.cell_connectivity).reshape(-1, 2)[is_unit]
    points = np.array(mesh.points)
    along = points[ends[:, 1]] - points[ends[:, 0]]
    points[ends[:, 1]] = points[ends[:, 0]] + along / np.linalg.norm(along, axis=1)[:, None]
    mesh.points = points
    overview = build_overview(mesh)
    assert overview.lines is None
    picker = TreePicker.of(overview)
    assert picker.pick(looking([-50.0, 0.0, -5.0], [50.0, 0.0, -5.0], EXACT)) == 0  # through the trachea
    units = np.flatnonzero(is_unit)
    tips, directions = unit_anchors(overview.nodes, units)  # where each unit's sphere hangs, and which way
    radius = 0.3
    centres = tips + radius * directions
    picker.set_units(centres, np.full(units.size, radius), units)  # spheres 0.6 long, on their units
    unit, tip, out = units[0], tips[0], directions[0]
    inner = overview.nodes.ends[unit, 0]
    np.testing.assert_array_equal(tip, overview.nodes.positions[inner])  # it hangs on its airway's tip
    far_side = tip + 2 * radius * out
    view = looking(far_side + out, tip - 2 * out, 0.001)  # seen from beyond the unit's sphere, back along it
    assert picker.pick(view) == unit
    airway = overview.nodes.owner[inner]  # the airway the unit hangs on, and its joint sphere
    assert airway < 1023 and picker.pick(view, ["airways"]) == airway  # units hidden
    picker.set_units(centres, np.zeros(units.size), units)  # all of them hidden by a value window
    assert picker.pick(view) == airway


def test_view_point_sight_matches_display_ray():
    plotter = pv.Plotter(off_screen=True, window_size=(640, 480))
    plotter.add_mesh(pv.Sphere(radius=5.0))
    plotter.camera_position = [(30.0, -60.0, 10.0), (0.0, 0.0, -10.0), (0.0, 0.0, 1.0)]
    plotter.reset_camera()
    camera = plotter.camera
    points = [(320.0, 240.0), (0.0, 0.0), (640.0, 0.0), (0.0, 480.0), (640.0, 480.0), (123.4, 456.7)]
    for parallel in (False, True):
        camera.parallel_projection = parallel
        for x, y in points:  # from the top left, as the page counts; display_ray counts from the bottom left
            view = ViewPoint.of(camera, x, y, 640, 480)
            for got, end in zip(view.sight(), display_ray(plotter.renderer, x, 480 - y), strict=True):
                np.testing.assert_allclose(got, end, rtol=0, atol=1e-9)
            np.testing.assert_allclose(view.to_screen(view.sight()[1]), [[x, y]], rtol=0, atol=1e-6)


def test_view_point_pixel_sizes():
    camera = pv.Camera()
    camera.position, camera.focal_point, camera.view_angle = (0.0, 0.0, 10.0), (0.0, 0.0, 0.0), 30.0
    camera.clipping_range = (2.0, 20.0)
    per_depth = 2 * np.tan(np.radians(15.0)) / 500
    for x, y in ((250.0, 250.0), (100.0, 400.0)):  # on the near and the far clipping plane, at depths 2 and 20
        view = ViewPoint.of(camera, x, y, 500, 500)
        np.testing.assert_allclose(view.pixel_sizes(), [2 * per_depth, 20 * per_depth])
    camera.parallel_projection, camera.parallel_scale = True, 5.0
    assert ViewPoint.of(camera, 100.0, 400.0, 500, 500).pixel_sizes() == pytest.approx((0.02, 0.02))
