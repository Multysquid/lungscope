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
    camera_ray,
    display_ray,
    pixel_sizes,
)

DOWN = ([0.0, 0.0, 20.0], [0.0, 0.0, -20.0])  # a line of sight down the z axis
PIXEL = (0.01, 0.01)  # parallel projection: a pixel is 0.01 wide at every depth
TUBE = ([[[-5.0, 0.0, 0.0], [5.0, 0.0, 0.0]]], [1.0], [0])  # element 0 across the line of sight, radius 1
THINNER = 0.96  # the drawn cylinders (24 sides) and joint spheres (16 x 12) are at least 0.991 and 0.971 radii thick


def line(y: float, z: float, element: int) -> tuple:
    """A line across the line of sight at height z, y beside it."""
    return [[[-5.0, y, z], [5.0, y, z]]], [element]


def test_tree_picker_takes_what_is_under_the_cursor():
    assert TreePicker(tubes=TUBE, lines=line(0.0, 3.0, 1)).pick(*DOWN, pixel=PIXEL) == 1  # a line in front of a tube
    assert TreePicker(tubes=TUBE, lines=line(0.004, 3.0, 1)).pick(*DOWN, pixel=PIXEL) == 1  # 0.4 px off: 1 px wide
    assert TreePicker(tubes=TUBE, lines=line(0.008, 3.0, 1)).pick(*DOWN, pixel=PIXEL) == 0  # 0.8 px off: the tube
    assert TreePicker(tubes=TUBE, lines=line(0.02, 3.0, 1)).pick(*DOWN, pixel=PIXEL) == 0  # 2 px beside a tube hit
    assert TreePicker(tubes=TUBE, lines=line(0.0, -3.0, 1)).pick(*DOWN, pixel=PIXEL) == 0  # a line behind the tube
    up = DOWN[::-1]
    assert TreePicker(tubes=TUBE, lines=line(0.0, -3.0, 1)).pick(*up, pixel=PIXEL) == 1  # seen from below
    beside = ([[[-5.0, 1.003, 0.0], [5.0, 1.003, 0.0]]], [1.0], [0])  # its side 0.3 px beside the line of sight
    assert TreePicker(tubes=beside, lines=line(0.004, -3.0, 1)).pick(*DOWN, pixel=PIXEL) == 1  # what is drawn there
    dot = TreePicker(tubes=TUBE, dots=([[0.009, 0.0, 3.0]], [9]))  # 0.9 px off, in front: a dot is 2 px wide
    assert dot.pick(*DOWN, pixel=PIXEL) == 9
    joint = TreePicker(tubes=TUBE, spheres=([[0.0, 0.0, 5.0]], [0.5], [7]))
    assert joint.pick(*DOWN, pixel=PIXEL) == 7  # a joint sphere belongs to the element that owns it
    tube = TreePicker(tubes=TUBE)
    assert tube.pick([-20.0, 0.0, 0.0], [20.0, 0.0, 0.0]) == 0  # along the axis, through a cap; exact hits only
    assert tube.pick([-20.0, 0.0, 0.9], [20.0, 0.0, 0.9]) == 0  # inside, along the side
    assert tube.pick([-20.0, 0.0, 1.1], [20.0, 0.0, 1.1]) is None  # outside
    assert tube.pick([6.5, 0.0, 20.0], [6.5, 0.0, -20.0]) is None  # beyond the cap
    assert tube.pick([0.0, 0.0, 20.0], [0.0, 0.0, 5.0], pixel=PIXEL) is None  # it lies beyond the far end


def test_tree_picker_tolerance():
    assert PICK_PIXELS == 4
    dot = TreePicker(dots=([[0.03, 0.0, 0.0]], [9]))  # 3 px beside the line of sight
    assert dot.pick(*DOWN, pixel=PIXEL) == 9
    assert dot.pick(*DOWN, pixel=PIXEL, reach=2) is None
    assert dot.pick(*DOWN, ["airways"], pixel=PIXEL) is None  # hidden terminal units are never picked
    under = TreePicker(lines=line(0.03, 0.0, 1), dots=([[0.0, 0.0, 0.0]], [9]))
    assert under.pick(*DOWN, pixel=PIXEL) == 9
    assert under.pick(*DOWN, ["airways"], pixel=PIXEL) == 1  # the units hidden: the line 3 px away
    assert under.pick(*DOWN, ["airways"]) is None  # with pixels of no size, only what the line of sight hits
    # the nearest within reach, then the front-most
    assert TreePicker(dots=([[0.03, 0.0, 5.0], [0.02, 0.0, -5.0]], [12, 13])).pick(*DOWN, pixel=PIXEL) == 13
    assert TreePicker(dots=([[0.02, 0.0, -5.0], [0.0, 0.02, 5.0]], [13, 12])).pick(*DOWN, pixel=PIXEL) == 12
    # in perspective a pixel grows with the depth: of two dots as far off the line of sight, the far one
    # is fewer pixels off
    perspective = (0.0, 0.04)  # 0.001 per unit of depth from the near end
    dots = TreePicker(dots=([[0.0, 0.09, 10.0], [0.09, 0.0, -10.0]], [11, 10]))
    assert dots.pick(*DOWN, pixel=perspective) == 10  # 3 px off at depth 30; the other 9 px off at depth 10
    assert TreePicker(dots=([[0.0, 0.09, 10.0]], [11])).pick(*DOWN, pixel=perspective) is None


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
        found = picker.pick(near, far)
        assert found is not None and found == exact.pick(near, far)
        if TreePicker(**tube_shapes(overview, thinner=found)).pick(near, far) == found:
            assert cells.pick(near, far) == found
            compared += 1
    assert compared >= 340  # 369 here; 355 to 369 with other seeds


def test_tree_picker_of_an_overview_without_lines():
    mesh = binary_tree(10, units=3)  # more than 2,000 elements, but every airway is a tube
    # terminal units 1 long, so that their dots lie outside the joint spheres where they hang
    ends = np.asarray(mesh.cell_connectivity).reshape(-1, 2)[np.asarray(mesh.cell_data["v0"]) > 0]
    points = np.array(mesh.points)
    along = points[ends[:, 1]] - points[ends[:, 0]]
    points[ends[:, 1]] = points[ends[:, 0]] + along / np.linalg.norm(along, axis=1)[:, None]
    mesh.points = points
    overview = build_overview(mesh)
    assert overview.lines is None
    picker = TreePicker.of(overview)
    assert picker.pick([-50.0, 0.0, -5.0], [50.0, 0.0, -5.0]) == 0  # through the trachea
    unit, tip = overview.dots.element[0], overview.dots.mesh.points[0]  # a dot at the free end of its unit
    inner = overview.nodes.ends[unit, 0]
    out = (tip - overview.nodes.positions[inner]) / np.linalg.norm(tip - overview.nodes.positions[inner])
    near, far = tip + out, tip - 2 * out  # seen from beyond the unit's tip, back along it
    assert picker.pick(near, far, pixel=(0.001, 0.001)) == unit
    airway = overview.nodes.owner[inner]  # the airway the unit hangs on, and its joint sphere
    assert airway < 1023 and picker.pick(near, far, ["airways"], pixel=(0.001, 0.001)) == airway  # units hidden


def test_camera_ray_matches_display_ray():
    plotter = pv.Plotter(off_screen=True, window_size=(640, 480))
    plotter.add_mesh(pv.Sphere(radius=5.0))
    plotter.camera_position = [(30.0, -60.0, 10.0), (0.0, 0.0, -10.0), (0.0, 0.0, 1.0)]
    plotter.reset_camera()
    camera = plotter.camera
    points = [(320.0, 240.0), (0.0, 0.0), (640.0, 0.0), (0.0, 480.0), (640.0, 480.0), (123.4, 456.7)]
    for parallel in (False, True):
        camera.parallel_projection = parallel
        for x, y in points:  # from the top left, as the page counts; display_ray counts from the bottom left
            ray, wanted = camera_ray(camera, x, y, 640, 480), display_ray(plotter.renderer, x, 480 - y)
            for got, end in zip(ray, wanted, strict=True):
                np.testing.assert_allclose(got, end, rtol=0, atol=1e-9)


def test_pixel_sizes():
    camera = pv.Camera()
    camera.position, camera.focal_point, camera.view_angle = (0.0, 0.0, 10.0), (0.0, 0.0, 0.0), 30.0
    near, far = [1.0, 0.0, 8.0], [0.0, 1.0, -10.0]  # at depths 2 and 20
    per_depth = 2 * np.tan(np.radians(15.0)) / 500
    np.testing.assert_allclose(pixel_sizes(camera, near, far, 500), [2 * per_depth, 20 * per_depth])
    camera.parallel_projection, camera.parallel_scale = True, 5.0
    assert pixel_sizes(camera, near, far, 500) == pytest.approx((0.02, 0.02))
