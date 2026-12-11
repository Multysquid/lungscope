"""The terminal units' spheres: where they hang, how large they are drawn and in which colors, what the
browser gets of them, and how the scene sizes them by the expansion of the run it shows; no browser."""

import numpy as np
import pytest
import pyvista as pv
from conftest import binary_tree, with_volumes
from test_input_mode import sampled_study
from vtkmodules.vtkRenderingCore import vtkGlyph3DMapper

from lungscope.analysis import TimeQuantity, sampled_inputs, time_quantities
from lungscope.analysis.quantities import EXPANSION
from lungscope.views import MEAN, STD, LungScene, entity_mesh
from lungscope.views import spheres as spheres_module
from lungscope.views.coloring import NOT_DEFINED_COLOR, SOLID_COLOR, lookup_table
from lungscope.views.geometry import mesh_nodes, tube_radii, unit_centres
from lungscope.views.spheres import (
    COARSE_RESOLUTION,
    COLOR_ARRAY,
    DIRECTION_ARRAY,
    LARGEST,
    RADIUS_ARRAY,
    RESOLUTION,
    SERVER_RESOLUTION,
    SIZE_QUANTILES,
    SMALLEST,
    SphereSizes,
    UnitSpheres,
    browser_glyph,
    largest_radius,
    sphere_colors,
    unit_anchors,
)

GRAY = np.asarray(pv.Color(NOT_DEFINED_COLOR).int_rgb, dtype=np.uint8)


def lines(points, cells) -> pv.UnstructuredGrid:
    cells = np.asarray(cells)
    connectivity = np.column_stack([np.full(len(cells), 2), cells]).ravel()
    return pv.UnstructuredGrid(connectivity, np.full(len(cells), pv.CellType.LINE, dtype=np.uint8), np.asarray(points, dtype=float))


def test_a_sphere_hangs_on_its_airways_tip_toward_its_units_free_end():
    points = [[0, 0, 0], [0, 0, -10], [4, 0, -10], [0, -4, -14], [0, -4, -17], [0, -4, -14]]
    # an airway, a unit from its tip, a second airway, a unit given from its free end to the tip, and
    # a unit of no length at that tip (its own point, at the same place)
    mesh = lines(points, [[0, 1], [1, 2], [1, 3], [4, 3], [3, 5]])
    nodes = mesh_nodes(mesh, tube_radii(mesh))
    tips, directions = unit_anchors(nodes, np.array([1, 3, 4]))
    np.testing.assert_array_equal(tips, [[0, 0, -10], [0, -4, -14], [0, -4, -14]])
    np.testing.assert_array_equal(directions, [[1, 0, 0], [0, 0, -1], [1, 0, 0]])  # no length: along x
    spheres = UnitSpheres(nodes, np.array([1, 3]), 2.0)
    np.testing.assert_array_equal(spheres.centres(), [[2, 0, -10], [0, -4, -16]])  # at radius 2, touching the tip
    np.testing.assert_array_equal(spheres.centres([1.0, 0.5]), [[1, 0, -10], [0, -4, -14.5]])
    np.testing.assert_array_equal(spheres.bounds(), [-2, 4, -6, 2, -18, -8])  # every sphere at its largest
    assert spheres.points.n_points == 2 and spheres.points.n_verts == 2
    np.testing.assert_array_equal(spheres.points.point_data[DIRECTION_ARRAY], directions[:2])
    np.testing.assert_array_equal(spheres.points.point_data[RADIUS_ARRAY], [2.0, 2.0])


def test_the_largest_sphere_follows_the_spacing_of_the_units():
    mesh = binary_tree(4)  # 8 terminal units
    nodes = mesh_nodes(mesh, tube_radii(mesh))
    units = np.flatnonzero(np.asarray(mesh.cell_data["v0"]) > 0)
    centres = unit_centres(nodes, units)
    apart = np.linalg.norm(centres[:, None] - centres[None], axis=-1)
    np.fill_diagonal(apart, np.inf)
    assert largest_radius(nodes, units) == pytest.approx(LARGEST * np.median(apart.min(axis=1)))
    # a single unit has no neighbour: its length decides
    single = lines([[0, 0, 0], [0, 0, -10], [0, 0, -15]], [[0, 1], [1, 2]])
    assert largest_radius(mesh_nodes(single, tube_radii(single)), np.array([1])) == pytest.approx(LARGEST * 5.0)


def expansion_quantity(units: np.ndarray, count: int, runs: int = 3, steps: int = 4, seed: int = 1) -> TimeQuantity:
    """The mean expansion of ``runs`` runs over ``steps`` steps, on ``units`` of ``count`` elements."""
    members = np.full((runs, steps, count), np.nan)
    members[:, :, units] = 1.0 + np.random.default_rng(seed).uniform(0.0, 0.3, (runs, steps, units.size))
    mean = members.mean(axis=0)
    label = f"{EXPANSION}, mean of {runs} samples"
    return TimeQuantity("expansion (mean)", label, mean, mean, members=members, member_label=EXPANSION)


def test_sizes_follow_the_expansion_between_its_quantiles():
    units = np.array([1, 2, 4])
    quantity = expansion_quantity(units, 5)
    sizes = SphereSizes.of(2.0, units, quantity)
    lo, hi = np.quantile(quantity.members[:, :, units], SIZE_QUANTILES)
    assert (sizes.lo, sizes.hi) == (pytest.approx(lo), pytest.approx(hi)) and sizes.follow_expansion
    for step, run in ((0, None), (3, None), (2, 0), (2, 2)):
        values = quantity.start[step, units] if run is None else quantity.members[run, step, units]
        share = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
        np.testing.assert_allclose(sizes.radii(step, run), 2.0 * (SMALLEST + (1 - SMALLEST) * share))
    np.testing.assert_array_equal(sizes.radii(1, 7), sizes.radii(1))  # no such run: the mean
    # the extremes take the end sizes, a unit without expansion the smallest
    members = quantity.members.copy()
    members[0, 0, units] = [lo - 1.0, hi + 1.0, np.nan]
    extremes = SphereSizes(2.0, units, TimeQuantity("e", "e", quantity.start, quantity.end, members=members), lo, hi)
    np.testing.assert_allclose(extremes.radii(0, 0), [2.0 * SMALLEST, 2.0, 2.0 * SMALLEST])
    # without an expansion, or with one that does not vary, the middle size
    middle = 2.0 * (1 + SMALLEST) / 2
    np.testing.assert_allclose(SphereSizes.of(2.0, units, None).radii(0), middle)
    assert not SphereSizes.of(2.0, units, None).follow_expansion
    flat = np.ones_like(quantity.start)
    np.testing.assert_allclose(SphereSizes.of(2.0, units, TimeQuantity("e", "e", flat, flat)).radii(1), middle)


def test_colors_are_those_of_the_lookup_table_and_gray_where_there_is_no_value():
    table = lookup_table("viridis", (0.0, 1.0))
    values = np.array([0.0, 0.25, 1.0, 2.0, np.nan])
    colors = sphere_colors(table, values, len(values))
    assert colors.dtype == np.uint8 and colors.shape == (5, 3)
    for color, value in zip(colors[:4], values[:4], strict=True):
        expected = np.asarray(table.map_value(min(value, 1.0)))[:3] * 255  # beyond the range: its end color
        np.testing.assert_allclose(color, expected, atol=1)
    np.testing.assert_array_equal(colors[4], GRAY)  # NaN: the gray of values that are not defined
    solid = np.asarray(pv.Color(SOLID_COLOR).int_rgb, dtype=np.uint8)
    np.testing.assert_array_equal(sphere_colors(None, None, 3), np.tile(solid, (3, 1)))


def test_new_sizes_and_colors_are_new_arrays():
    mesh = binary_tree(4)
    units = np.flatnonzero(np.asarray(mesh.cell_data["v0"]) > 0)
    spheres = UnitSpheres(mesh_nodes(mesh, tube_radii(mesh)), units, 1.0)
    radii, colors = (spheres.points.GetPointData().GetArray(name) for name in (RADIUS_ARRAY, COLOR_ARRAY))
    assert not spheres.resize(np.full(units.size, 1.0)) and not spheres.paint(spheres.colors.copy())  # the same
    assert spheres.points.GetPointData().GetArray(RADIUS_ARRAY) is radii
    assert spheres.resize(np.linspace(0.5, 1.0, units.size)) and spheres.paint(np.zeros((units.size, 3)))
    # the browser caches arrays by a hash of their content: an array sent once must stay as it is
    assert spheres.points.GetPointData().GetArray(RADIUS_ARRAY) is not radii
    assert spheres.points.GetPointData().GetArray(COLOR_ARRAY) is not colors
    np.testing.assert_array_equal(spheres.points.point_data[RADIUS_ARRAY], np.linspace(0.5, 1.0, units.size))


def triangles(resolution) -> int:
    theta, phi = resolution
    return pv.Sphere(theta_resolution=theta, phi_resolution=phi).n_cells


def test_many_units_get_a_coarser_sphere_on_the_server_than_in_the_browser(monkeypatch):
    # The server draws the spheres only in server rendering, on the CPU: many of them as a coarse
    # template. The browser's GPU draws a rounder one, which goes along with the mapper.
    mesh = binary_tree(4)
    units = np.flatnonzero(np.asarray(mesh.cell_data["v0"]) > 0)
    nodes = mesh_nodes(mesh, tube_radii(mesh))
    few = UnitSpheres(nodes, units, 1.0)
    assert few.glyph.n_cells == few.mapper.GetSource().GetNumberOfCells() == triangles(RESOLUTION)
    monkeypatch.setattr(spheres_module, "MANY_UNITS", units.size - 1)
    many = UnitSpheres(nodes, units, 1.0)
    assert many.glyph.n_cells == triangles(COARSE_RESOLUTION) > triangles(SERVER_RESOLUTION)
    assert many.mapper.GetSource().GetNumberOfCells() == triangles(SERVER_RESOLUTION)
    for spheres in (few, many):
        assert browser_glyph(spheres.mapper) is spheres.glyph
        for template in (spheres.glyph, spheres.mapper.GetSource()):  # each touches the tip, however coarse
            np.testing.assert_allclose(template.GetBounds()[:2], [0.0, 2.0], atol=1e-6)
    mapper = vtkGlyph3DMapper()  # a glyph mapper that carries no template for the browser: its own
    mapper.SetSourceData(few.glyph)
    assert browser_glyph(mapper).GetNumberOfCells() == few.glyph.n_cells


def expansion_scene() -> LungScene:
    """binary_tree(4) with the expansion of 3 runs over 4 time steps: their mean and their spread."""
    mesh = binary_tree(4)
    units = np.flatnonzero(np.asarray(mesh.cell_data["v0"]) > 0)
    mean = expansion_quantity(units, mesh.n_cells)
    std = mean.members.std(axis=0, ddof=1)
    spread = TimeQuantity(
        "expansion (std)", "spread", std, std, uncertain=True, members=mean.members, member_label=EXPANSION
    )
    return LungScene(mesh, times=[0.1, 0.2, 0.3, 0.4], quantities=[mean, spread])


def test_the_scene_sizes_the_units_by_the_expansion_of_the_run_it_shows():
    scene = expansion_scene()
    spheres, sizes = scene.spheres, scene.sizes
    assert scene.color_by == "generation" and scene.sizes_over_time and not scene.changes_over_time
    np.testing.assert_array_equal(spheres.radii, sizes.radii(0))  # the mean at the first step
    assert scene.legend["size"] == {
        "title": "Sphere size: expansion V/V₀, mean of 3 samples",
        "small": f"≤ {sizes.lo:.4g}",
        "large": f"≥ {sizes.hi:.4g}",
        "ratio": SMALLEST,
    }
    legend = scene.legend
    assert scene.paint(2) is None and scene.legend == legend  # a constant coloring: the sizes follow the step
    np.testing.assert_array_equal(spheres.radii, sizes.radii(2))
    scene.show("expansion (sample)")  # one run: its own expansion
    np.testing.assert_array_equal(spheres.radii, sizes.radii(2, 0))
    assert scene.legend["size"]["title"] == "Sphere size: expansion V/V₀, sample 0"
    scene.set_run(2)
    np.testing.assert_array_equal(spheres.radii, sizes.radii(2, 2))
    scene.paint(3)
    np.testing.assert_array_equal(spheres.radii, sizes.radii(3, 2))
    scene.show("expansion (std)")  # a spread: the mean's sizes
    np.testing.assert_array_equal(spheres.radii, sizes.radii(3))
    legend = scene.show("Solid color")  # no colors to explain: the legend explains the sizes alone
    assert legend["title"] == "" and legend["range"] is None and legend["size"]["title"].endswith("mean of 3 samples")


def test_the_picker_takes_the_spheres_as_they_are_drawn():
    scene = expansion_scene()
    spheres = scene.spheres
    k = int(np.argmax(spheres.radii))
    centre, out, radius = spheres.centres()[k], spheres.directions[k], spheres.radii[k]

    def from_beyond() -> dict:  # a line of sight from just beyond the sphere as drawn now, back along its unit
        r = spheres.radii[k]
        return {"mode": "local", "ray": [(centre + (r + 0.01 * radius) * out).tolist(), (centre - 3 * radius * out).tolist()]}

    assert scene.element_at(from_beyond()) == spheres.elements[k]
    scene.set_units_visible(False)
    assert scene.element_at(from_beyond()) != spheres.elements[k]
    scene.set_units_visible(True)
    scene.show("generation")
    scene.set_window([1, len(scene.legend["classes"]) - 1])  # generation 0 and on: the units (-1) are hidden
    assert not spheres.radii.any()
    assert scene.element_at(from_beyond()) != spheres.elements[k]


def test_in_the_input_mode_the_sizes_follow_the_sample_at_the_time_step_left():
    study = with_volumes(sampled_study())  # 2 samples, 3 time steps, an elasticity on the terminal units
    scene = LungScene(entity_mesh(study), study["time"].values, time_quantities(study), inputs=sampled_inputs(study))
    spheres, sizes = scene.spheres, scene.sizes
    scene.paint(1)
    np.testing.assert_array_equal(spheres.radii, sizes.radii(1))
    legend = scene.show_input("elasticity_e", 1)
    np.testing.assert_array_equal(spheres.radii, sizes.radii(1, 1))
    assert legend["size"]["title"] == "Sphere size: expansion V/V₀, sample 1, at t = 0.20 s"  # no time bar there
    legend = scene.show_input("elasticity_e", MEAN)
    np.testing.assert_array_equal(spheres.radii, sizes.radii(1))
    assert legend["size"]["title"] == "Sphere size: expansion V/V₀, mean of 2 samples, at t = 0.20 s"
    legend = scene.paint(2)  # the legend names the step the sizes show
    assert legend["size"]["title"].endswith("at t = 0.30 s") and scene.legend is legend
    np.testing.assert_array_equal(spheres.radii, sizes.radii(2))
    scene.show_input("elasticity_e", STD)
    np.testing.assert_array_equal(spheres.radii, sizes.radii(2))
    assert scene.show("generation")["size"]["title"] == "Sphere size: expansion V/V₀, mean of 2 samples"
