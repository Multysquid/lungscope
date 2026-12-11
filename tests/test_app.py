"""The app's pages and the handlers that link their views, without a browser.

``server.state.ready()`` runs every change handler once, as ``server.start()`` does, and
``send`` applies a change the way one arrives from the browser.
"""

import asyncio
import re

import numpy as np
import pytest
import pyvista as pv
import xarray as xr
from conftest import binary_tree, with_volumes
from trame.app import get_server

from lungscope.analysis import time_quantities
from lungscope.app import build_starter, build_viewer, main
from lungscope.views import LungScene, entity_mesh, figure_at, histogram_at, run_chart
from lungscope.views.coloring import (
    FIELD_ARRAY,
    end_field_values,
    field_legend,
    field_range,
    field_values,
)
from lungscope.views.picking import ViewPoint
from lungscope.views.spheres import sphere_colors

THROUGH_AIRWAY_1 = {"mode": "local", "ray": [[2.5, -50, -12.5], [2.5, 50, -12.5]]}  # (0,0,-10)-(5,0,-15)
THROUGH_UNIT_3 = {"mode": "local", "ray": [[6.5, -50, -16.5], [6.5, 50, -16.5]]}  # (5,0,-15)-(7,0,-17)
VIEW = (800.0, 600.0)  # CSS pixels: the 3D view of the page in these tests


def tiny_study() -> xr.Dataset:
    """2 runs x 3 times, like data.load_study gives: a trachea splitting into two airways, each
    ending in a terminal unit."""
    ends = np.array(
        [
            [[0, 0, 0], [0, 0, -10]],
            [[0, 0, -10], [5, 0, -15]],
            [[0, 0, -10], [-5, 0, -16]],
            [[5, 0, -15], [7, 0, -17]],
            [[-5, 0, -16], [-7, 0, -18]],
        ],
        dtype=float,
    )
    rng = np.random.default_rng(0)
    p_1 = 100 + rng.normal(0, 0.01, (2, 3, 5))
    dims = ("realization", "time", "entity")
    study = xr.Dataset(
        {"p_1": (dims, p_1), "p_2": (dims, p_1 - 0.1)},
        coords={
            "realization": [0, 1],
            "time": [0.1, 0.2, 0.3],
            "entity": np.arange(5),
            "endpoints": (("entity", "end", "xyz"), ends),
            "block_id": ("entity", [1, 1, 1, 2, 2]),
            "generation": ("entity", [0, 1, 1, -1, -1]),
            "radius": ("entity", [2.0, 1.5, 1.4, 0.0, 0.0]),
            "v0": ("entity", [0.0, 0.0, 0.0, 1000.0, 1000.0]),
        },
    )
    study["p_1"].attrs["units"] = study["p_2"].attrs["units"] = "Pa"
    return study


def tree_study(depth: int = 11, unit_length: float | None = None) -> xr.Dataset:
    """2 runs x 3 times on binary_tree(depth), like tiny_study; depth 11 gives 3,071 elements.

    ``unit_length`` makes the terminal units that long, on in the direction of their airway: those
    of binary_tree are short and sit in the joint spheres of the thicker deepest airways.
    """
    mesh = binary_tree(depth)
    ends = np.asarray(mesh.points)[np.asarray(mesh.cell_connectivity).reshape(-1, 2)]
    if unit_length is not None:
        units = np.asarray(mesh.cell_data["v0"]) > 0
        along = ends[units, 1] - ends[units, 0]
        ends[units, 1] = ends[units, 0] + unit_length * along / np.linalg.norm(along, axis=1)[:, None]
    count = mesh.n_cells
    p_1 = 100 + np.random.default_rng(0).normal(0, 0.01, (2, 3, count))
    dims = ("realization", "time", "entity")
    v0 = np.asarray(mesh.cell_data["v0"])
    study = xr.Dataset(
        {"p_1": (dims, p_1), "p_2": (dims, p_1 - 0.1)},
        coords={
            "realization": [0, 1],
            "time": [0.1, 0.2, 0.3],
            "entity": np.arange(count),
            "endpoints": (("entity", "end", "xyz"), ends),
            "block_id": ("entity", np.where(v0 > 0, 2, 1)),
            "generation": ("entity", np.asarray(mesh.cell_data["generation"])),
            "radius": ("entity", np.asarray(mesh.cell_data["radius"])),
            "v0": ("entity", v0),
        },
    )
    study["p_1"].attrs["units"] = study["p_2"].attrs["units"] = "Pa"
    return study


def viewer(name: str, started: bool = True):
    """The viewer page of tiny_study on its own server, and its scene."""
    server = get_server(name, client_type="vue3")
    study = tiny_study()
    scene = LungScene(entity_mesh(study), study["time"].values, time_quantities(study))
    layout = build_viewer(server, scene, "tiny (2 samples)")
    if started:
        server.state.ready()
    return server, scene, layout


def send(state, **changes):
    """Apply a change as it comes from the browser."""
    state.update(changes)
    state.flush()


def click(server, event, moved=False, at=None):
    """A click in the 3D view, as the view reports it."""
    server.controller.trigger_fn("click_element")(event, moved, at)
    server.state.flush()


def pointing_at(scene, point) -> tuple[dict, list]:
    """A click of the browser's view (VIEW large) with the pointer over a point of the scene: the event
    with its line of sight from the scene's camera, as where the browser drew something, and where the
    pointer was."""
    scene.plotter.renderer.ResetCameraClippingRange()
    view = ViewPoint.of(scene.plotter.camera, 0.0, 0.0, *VIEW)
    x, y = view.to_screen(point)[0]
    near, far = view.moved(x, y).sight()
    return {"mode": "local", "ray": [near.tolist(), far.tolist()]}, [x, y, *VIEW, 1]


def drawn(scene) -> list[np.ndarray]:
    """The field values each colored part draws (its mapper's input, which the browser gets)."""
    values = []
    for actor, *_ in scene._painted:
        actor.mapper.GetInputAlgorithm().Update()
        values.append(np.asarray(pv.wrap(actor.mapper.GetInputDataObject(0, 0)).point_data[FIELD_ARRAY]))
    return values


def test_viewer_page():
    server, _, layout = viewer("test_viewer_page", started=False)
    state = server.state
    assert state.color_by == "generation"
    assert state.legend["title"] == "generation"
    assert [group["title"] for group in state.color_groups] == [
        "Constant over time",
        "Changing over time",
        "One sample, changing over time",
        "Uncertain and changing over time",
    ]
    assert state.color_groups[2]["items"] == ["pressure (sample)", "pressure differential (sample)"]
    assert state.color_groups[3]["items"] == ["pressure (std)"]
    assert state.pick_modes == ["click"]
    assert state.pick is None
    assert (state.pick_bands, state.pick_band) == (["min–max", "quantiles"], "min–max")
    page = layout.html
    for part in (
        "Color by", "Terminal units", "pick_chart", "pick_histogram", "band in pick_bands",
        "t = {{ times[time_index].toFixed(2) }} s",
    ):
        assert part in page
    assert "vtk-remote-local-view" in page  # the 3D view
    view_id = re.search(r'viewId="([^"]+)"', page).group(1)
    assert view_id in state  # its state lives on this page's server, not on trame's default one
    assert "pick_at = (box =>" in page and "[$event, pick_moved, pick_at]" in page  # where a click was
    assert "$event.view.devicePixelRatio" in page  # in device pixels, which the browser view draws in
    assert state.pick_at is None
    assert "legend.note" in page and "note" not in state.legend  # only an overview's legend has a note


def test_viewer_page_for_a_mesh_has_no_time_bar_and_no_picking():
    server = get_server("test_viewer_mesh", client_type="vue3")
    scene = LungScene(entity_mesh(tiny_study()))
    layout = build_viewer(server, scene, "lung.vtu")
    assert server.state.pick_modes == []
    assert [group["title"] for group in server.state.color_groups] == ["Constant over time"]
    assert "time_index" not in layout.html


def test_starter_page():
    server = get_server("test_starter_page", client_type="vue3")
    page = build_starter(server).html
    assert "Starter scene" in page


def test_no_page_keeps_trames_footer():
    """trame's page layouts bring a footer with links to trame and Kitware; no page shows it.
    Without a time bar the footer is hidden and out of the app layout, so it keeps no space free."""
    starter = build_starter(get_server("test_footer_starter", client_type="vue3"))
    mesh_scene = LungScene(entity_mesh(tiny_study()))
    mesh = build_viewer(get_server("test_footer_mesh", client_type="vue3"), mesh_scene, "lung.vtu")
    _, _, study = viewer("test_footer_study", started=False)
    for layout in (starter, mesh, study):
        assert "Kitware" not in layout.html
        assert "Powered by trame" not in layout.html
    for layout in (starter, mesh):
        footer = layout.footer.html
        assert 'style="display: none"' in footer
        assert " app" not in footer
    assert "time_index" in study.footer.html  # the study's footer is its time bar


def test_pages_title_the_browser_tab():
    """trame titles the browser tab "Trame"; every page sets LungScope instead."""
    starter_server = get_server("test_tab_starter", client_type="vue3")
    build_starter(starter_server)
    study_server, _, _ = viewer("test_tab_study", started=False)
    assert starter_server.state.trame__title == study_server.state.trame__title == "LungScope"


def test_popup_follows_the_click_the_time_step_and_the_coloring():
    server, scene, _ = viewer("test_popup")
    state = server.state
    click(server, THROUGH_AIRWAY_1, moved=True)  # the end of a drag that rotated the view
    assert state.pick is None
    click(server, THROUGH_AIRWAY_1)
    assert state.pick_element == 1
    assert state.pick["title"] == "Airway 1 · generation 1"
    assert state.pick["subtitle"] == "pressure [Pa] of 2 runs"  # the coloring is constant over time
    pressure = scene.charted["pressure (mean)"]
    chart = run_chart(scene.times, pressure.members[:, :, 1], "pressure", "Pa", revision="x")
    assert [trace["y"] for trace in state.pick_chart["data"]] == [trace["y"] for trace in figure_at(chart, 0)["data"]]
    assert state.pick["readout"]["time"] == "t = 0.10 s"

    send(state, time_index=2)
    assert state.pick["readout"]["time"] == "t = 0.30 s"
    assert {shape["x0"] for shape in state.pick_chart["layout"]["shapes"]} == {0.3}

    send(state, color_by="pressure differential (mean)")
    assert state.legend["title"].startswith("pressure differential p_1 − p_2 [Pa]")
    assert state.pick["subtitle"] == "pressure differential p_1 − p_2 [Pa] of 2 runs"
    click(server, THROUGH_UNIT_3)
    assert state.pick["title"] == "Terminal unit 3"
    assert state.pick["missing"]  # no pressure drop across a terminal unit

    send(state, pick=None, pick_element=None)  # the × button
    assert state.pick is None


def test_the_popup_toggles_its_band_and_shows_a_histogram_of_the_time_step():
    server, scene, _ = viewer("test_popup_band")
    state = server.state
    click(server, THROUGH_AIRWAY_1)
    assert state.pick["runs"] is True
    assert {"min–max", "mean"} <= {trace.get("name") for trace in state.pick_chart["data"]}
    assert sum(state.pick_histogram["data"][0]["x"]) == 2  # both runs of tiny_study
    assert state.pick_histogram["layout"]["annotations"][0]["text"] == "at t = 0.10 s"

    send(state, pick_band="quantiles")
    pressure = scene.charted["pressure (mean)"]
    chart = run_chart(scene.times, pressure.members[:, :, 1], "pressure", "Pa", revision="x", band="quantiles")
    assert [trace["y"] for trace in state.pick_chart["data"]] == [trace["y"] for trace in figure_at(chart, 0)["data"]]
    assert [item["label"] for item in state.pick["readout"]["items"]] == ["median", "25–75 %", "5–95 %"]
    send(state, time_index=2)  # the histogram follows the time step
    assert state.pick_histogram == histogram_at(chart, 2)
    assert state.pick_histogram["layout"]["annotations"][0]["text"] == "at t = 0.30 s"

    send(state, color_by="pressure (sample)", run_pick=1)  # the run the view shows is marked in it
    assert state.pick_histogram["data"][-1]["name"] == "sample 1"
    send(state, pick_band="no such band")  # e.g. from the page of an older app: the default
    assert state.pick_band == "min–max"
    assert [item["label"] for item in state.pick["readout"]["items"]] == ["sample 1", "mean", "std", "min–max"]


def test_one_sample_colorings_show_the_run_that_the_time_bar_picks():
    server, scene, layout = viewer("test_one_sample")
    state = server.state
    assert (state.run_names, state.run_ids, state.run_pick) == (
        ["pressure (sample)", "pressure differential (sample)"], [0, 1], 0
    )
    assert "run_names.includes(color_by)" in layout.html and "Next sample" in layout.html  # the sample picker
    study = tiny_study()
    send(state, color_by="pressure (sample)", time_index=1)
    assert state.legend["title"] == "pressure [Pa], sample 0"
    np.testing.assert_array_equal(scene._field.start, study["p_1"].values[0])  # run 0, at both ends
    np.testing.assert_array_equal(scene._field.end, study["p_2"].values[0])
    for got, (_, _, element, position) in zip(drawn(scene), scene._painted, strict=True):
        np.testing.assert_allclose(got, end_field_values(scene._field, 1, element, position))

    click(server, THROUGH_UNIT_3)
    bold = state.pick_chart["data"][-2]  # the run the view shows, in the upper panel
    assert bold["name"] == "sample 0" and state.pick["readout"]["items"][0]["label"] == "sample 0"
    send(state, run_pick=1)
    assert state.legend["title"] == "pressure [Pa], sample 1"
    np.testing.assert_array_equal(scene._field.start, study["p_1"].values[1])
    bold = state.pick_chart["data"][-2]
    assert bold["name"] == "sample 1"
    np.testing.assert_allclose(bold["y"], study["p_1"].values[1, :, 3], atol=1e-6)  # unit 3: its entrance
    send(state, run_pick=7)  # beyond the last sample: the last
    assert state.run_pick == 1
    send(state, color_by="pressure (mean)")  # the mean: no run drawn bold
    assert all(trace.get("name") != "sample 1" for trace in state.pick_chart["data"])
    assert [item["label"] for item in state.pick["readout"]["items"]] == ["mean", "std", "min–max"]


def test_a_large_trees_overview_shows_one_sample():
    server = get_server("test_large_one_sample", client_type="vue3")
    study = with_volumes(tree_study())
    scene = LungScene(entity_mesh(study), study["time"].values, time_quantities(study))
    assert scene.overview is not None
    build_viewer(server, scene, "tree (2 samples)")
    server.state.ready()
    state = server.state
    send(state, color_by="expansion (sample)", time_index=2, run_pick=1)
    assert state.legend["title"] == "expansion V/V₀, sample 1"
    assert state.legend["size"]["title"] == "Sphere size: expansion V/V₀, sample 1"  # the sizes show it too
    expansion = scene.runs["expansion (sample)"].members[1]
    np.testing.assert_array_equal(scene._field.start, expansion)
    values = drawn(scene)
    for got, (_, _, element, position) in zip(values, scene._painted, strict=True):
        np.testing.assert_allclose(got, end_field_values(scene._field, 2, element, position))
    tubes, lines = values
    assert np.isnan(tubes).all() and np.isnan(lines).all()  # the airways have no expansion
    spheres, table = scene.spheres, scene._painted[0][0].mapper.lookup_table
    units = spheres.elements
    np.testing.assert_array_equal(spheres.colors, sphere_colors(table, expansion[2, units], len(units)))
    np.testing.assert_array_equal(spheres.radii, scene.sizes.radii(2, 1))  # run 1 at step 2
    assert not np.array_equal(spheres.radii, scene.sizes.radii(2))  # not the mean's


def test_the_expansion_colors_the_terminal_units_and_a_click_plots_their_runs():
    """With the volumes 4C writes, the terminal units' expansion V/V₀ is a coloring over time (the
    airways have none), and a click on a unit plots it in every run."""
    server = get_server("test_expansion", client_type="vue3")
    study = with_volumes(tiny_study())
    scene = LungScene(entity_mesh(study), study["time"].values, time_quantities(study))
    build_viewer(server, scene, "tiny (2 samples)")
    server.state.ready()
    state = server.state
    assert state.color_groups[1]["items"] == ["pressure (mean)", "pressure differential (mean)", "expansion (mean)"]
    assert state.color_groups[2]["items"] == ["pressure (sample)", "pressure differential (sample)", "expansion (sample)"]
    assert state.color_groups[3]["items"] == ["pressure (std)", "expansion (std)"]

    send(state, color_by="expansion (mean)", time_index=1)
    assert state.legend["title"] == "expansion V/V₀, mean of 2 samples"
    field = scene.fields["expansion (mean)"]
    for got, (_, _, element, position) in zip(drawn(scene), scene._painted, strict=True):
        np.testing.assert_allclose(got, end_field_values(field, 1, element, position))
        assert np.isfinite(got[scene.units[element]]).all() and np.isnan(got[~scene.units[element]]).all()

    click(server, THROUGH_UNIT_3)
    assert state.pick["title"] == "Terminal unit 3"
    assert state.pick["subtitle"] == "expansion V/V₀ of 2 runs"
    assert state.pick["note"] == "V/V₀: the terminal unit's volume over its reference volume."
    runs = scene.charted["expansion (mean)"].members[:, :, 3]
    np.testing.assert_allclose(runs, study["volume"].values[:, :, 3] / 1000.0)
    chart = run_chart(scene.times, runs, "expansion V/V₀", "", revision="x")
    assert [trace["y"] for trace in state.pick_chart["data"]] == [trace["y"] for trace in figure_at(chart, 1)["data"]]
    assert state.pick["readout"]["time"] == "t = 0.20 s"

    send(state, color_by="expansion (std)")  # the spread: the popup plots the same runs
    assert state.legend["title"] == "expansion V/V₀ standard deviation, 2 samples"
    assert state.pick["subtitle"] == "expansion V/V₀ of 2 runs"
    click(server, THROUGH_AIRWAY_1)
    assert state.pick["title"] == "Airway 1 · generation 1"
    assert state.pick["missing"] == "The expansion V/V₀ is not defined for this element."


def test_a_large_trees_units_take_the_expansion():
    """An overview draws the terminal units as spheres: they show the expansion in their color and
    size; its tubes and lines (the airways) are not defined."""
    server = get_server("test_large_expansion", client_type="vue3")
    study = with_volumes(tree_study())
    scene = LungScene(entity_mesh(study), study["time"].values, time_quantities(study))
    assert scene.overview is not None
    build_viewer(server, scene, "tree (2 samples)")
    server.state.ready()
    state = server.state
    send(state, color_by="expansion (mean)", time_index=2)
    field = scene.fields["expansion (mean)"]
    values = drawn(scene)
    for got, (_, _, element, position) in zip(values, scene._painted, strict=True):
        np.testing.assert_allclose(got, end_field_values(field, 2, element, position))
    tubes, lines = values
    assert np.isnan(tubes).all() and np.isnan(lines).all()
    assert all(actor.GetVisibility() for actor, *_ in scene._painted)
    spheres, table = scene.spheres, scene._painted[0][0].mapper.lookup_table
    units = spheres.elements
    np.testing.assert_array_equal(spheres.colors, sphere_colors(table, field.start[2, units], len(units)))
    np.testing.assert_array_equal(spheres.radii, scene.sizes.radii(2))  # the mean at step 2
    assert spheres.actor.GetVisibility()
    unit = int(np.flatnonzero(scene.units)[0])
    send(state, pick_element=unit)
    assert state.pick["subtitle"] == "expansion V/V₀ of 2 runs" and state.pick_chart["data"]


def test_time_step_recolors_and_switches_hide():
    server, scene, _ = viewer("test_paint")
    state = server.state
    send(state, color_by="pressure (mean)")
    send(state, time_index=2)
    for got, (_, _, element, position) in zip(drawn(scene), scene._painted, strict=True):
        np.testing.assert_allclose(got, end_field_values(scene.fields["pressure (mean)"], 2, element, position))

    click(server, THROUGH_UNIT_3)
    assert state.pick_element == 3
    send(state, pick=None, pick_element=None)
    send(state, show_units=False)
    assert not scene.spheres.actor.GetVisibility()
    click(server, THROUGH_UNIT_3)  # hidden terminal units cannot be picked
    assert state.pick_element is None
    assert scene.has_lung
    send(state, show_lung=False)
    assert not scene.lung_actor.GetVisibility()


def test_the_color_range_follows_the_time_step_or_spans_all_steps():
    server, scene, layout = viewer("test_color_range")
    state = server.state
    assert 'v-model="dynamic_range"' in layout.html and "VSwitch" in layout.html
    assert state.dynamic_range is True and "over_time" not in state.legend  # the dynamic range is on
    assert not state.legend["dynamic"]  # generation: one color per value, no dynamic range
    send(state, color_by="pressure (mean)")
    field = scene.fields["pressure (mean)"]
    assert state.legend == field_legend(field, 0) and state.legend["over_time"]

    def table_range() -> list:
        return [actor.mapper.lookup_table.scalar_range for actor, *_ in scene._painted]

    assert table_range() == [field_range(field, 0)] * len(scene._painted)
    send(state, time_index=2)
    assert state.legend == field_legend(field, 2)  # the range of step 2
    assert table_range() == [field_range(field, 2)] * len(scene._painted)

    send(state, dynamic_range=False)
    assert state.legend == field_legend(field) and table_range() == [field_range(field)] * len(scene._painted)
    assert not state.legend["zoomed"]  # the bar spans the slider's range
    send(state, time_index=1)
    assert state.legend == field_legend(field)  # the same at every step
    assert table_range() == [field_range(field)] * len(scene._painted)
    send(state, color_by="radius", dynamic_range=True)
    assert state.legend["title"] == "radius" and not state.legend["zoomed"]  # without a window: its whole range


def slide(state, scene, *windows) -> int:
    """Move the value window's slider through ``windows``, all at once as while it is dragged, and wait
    until the last is drawn; returns how often the scene drew a window."""
    drawn = []
    set_window = scene.set_window

    def counted(window):
        drawn.append(list(window))
        return set_window(window)

    scene.set_window = counted

    async def move():
        for window in windows:
            send(state, value_window=list(window))
        for _ in range(40):
            await asyncio.sleep(0.05)
            if scene.is_window(windows[-1]) and drawn:
                break

    asyncio.run(move())
    scene.set_window = set_window
    assert drawn[-1] == list(windows[-1])
    return len(drawn)


def test_the_value_window_hides_elements_and_the_dynamic_range_follows_it():
    server, scene, layout = viewer("test_window")
    state = server.state
    page = layout.html
    assert "VRangeSlider" in page and 'v-model="value_window"' in page
    assert state.legend["classes"] == ["-1", "0", "1"]  # generation: -1 on the terminal units
    assert state.value_window == [0, 2]

    assert slide(state, scene, [0, 1], [1, 1], [1, 2]) == 1  # only the latest window is drawn
    click(server, THROUGH_UNIT_3)  # generation -1 is hidden now
    assert state.pick_element is None
    click(server, THROUGH_AIRWAY_1)
    assert state.pick_element == 1

    send(state, color_by="pressure (mean)", time_index=2)  # a new coloring opens the window again
    span = state.legend["range"]
    assert state.value_window == [span["min"], span["max"]] and state.legend["dynamic"]
    field = scene.fields["pressure (mean)"]
    assert (span["min"], span["max"]) == field_range(field)  # the slider spans all steps
    middle = (span["min"] + span["max"]) / 2
    slide(state, scene, [middle, span["max"]])  # the end of the slider leaves the top open
    high = field_values(field, 2, scene.units)[1]
    np.testing.assert_array_equal(scene._shown, high >= middle)
    airway = scene._painted[0][0]
    assert airway.mapper.lookup_table.scalar_range[0] >= middle  # the colors span the window at most
    assert state.legend["zoomed"]
    send(state, dynamic_range=False)
    assert airway.mapper.lookup_table.scalar_range == field_range(field)
    np.testing.assert_array_equal(scene._shown, high >= middle)  # the window stays


def test_a_value_window_on_a_large_tree_keeps_its_actors_and_draws_fewer_cells():
    server = get_server("test_large_window", client_type="vue3")
    study = tree_study()
    scene = LungScene(entity_mesh(study), study["time"].values, time_quantities(study))
    build_viewer(server, scene, "tree (2 samples)")
    server.state.ready()
    state = server.state
    send(state, color_by="radius")
    actors = list(scene.plotter.renderer.actors.values())
    (tubes, *_), (lines, *_) = scene._painted
    spheres = scene.spheres
    points = [actor.mapper.dataset.n_points for actor in (tubes, lines)]
    radii = scene.overview.radii
    thick = float(radii[scene.overview.is_tube].min())  # the tubes only
    slide(state, scene, [thick, state.legend["range"]["max"]])
    assert all(a is b for a, b in zip(scene.plotter.renderer.actors.values(), actors, strict=True))
    assert [actor.mapper.dataset.n_points for actor in (tubes, lines)] == points  # the points stay
    assert lines.mapper.dataset.n_cells == np.count_nonzero(radii[scene.overview.lines.element[0::2]] >= thick)
    assert not spheres.radii.any()  # radius is not defined on terminal units: drawn with radius 0
    assert tubes.GetVisibility()  # trame-vtk would drop a part without cells
    send(state, show_units=False)
    send(state, show_units=True)
    assert not spheres.radii.any()  # the switch shows the terminal units the window shows, none
    event, at = pointing_at(scene, [0.0, 0.0, -5.0])
    click(server, event, at=at)
    assert state.pick["title"] == "Airway 0 · generation 0"
    send(state, pick=None, pick_element=None)
    event, at = pointing_at(scene, spheres.centres(np.full(spheres.elements.size, spheres.largest))[0])
    assert not scene.units[scene.element_at(event, at) or 0]  # the hidden unit is not picked

    send(state, color_by="generation")  # the window opens again: every cell is drawn
    assert lines.mapper.dataset.n_cells == scene.overview.lines.mesh.n_cells
    assert (spheres.radii > 0).all() and spheres.actor.GetVisibility()


def test_a_large_tree_keeps_its_actors_when_the_coloring_changes():
    assert viewer("test_large_small", started=False)[1].overview is None  # tiny_study is drawn whole
    server = get_server("test_large", client_type="vue3")
    study = tree_study()
    scene = LungScene(entity_mesh(study), study["time"].values, time_quantities(study))
    build_viewer(server, scene, "tree (2 samples)")
    server.state.ready()
    state = server.state
    assert scene.overview is not None
    assert state.legend["note"] == "Airways of radius under 0.06884 are drawn as lines."
    actors = list(scene.plotter.renderer.actors.values())
    assert len(actors) == 4  # tubes, lines, the terminal units' spheres and the lung
    send(state, color_by="pressure (mean)")
    send(state, time_index=2)
    for got, (_, _, element, position) in zip(drawn(scene), scene._painted, strict=True):
        np.testing.assert_allclose(got, end_field_values(scene.fields["pressure (mean)"], 2, element, position))
    send(state, color_by="radius")
    assert state.legend["title"] == "radius"
    assert all(a is b for a, b in zip(scene.plotter.renderer.actors.values(), actors, strict=True))
    event, at = pointing_at(scene, [0.0, 0.0, -5.0])  # binary_tree's trachea: (0,0,0)-(0,0,-10), radius 1
    click(server, event, at=at)
    assert state.pick["title"] == "Airway 0 · generation 0"
    assert scene.element_at(event) == 0  # without where the pointer was: where the event's line of sight runs
    send(state, show_units=False)
    assert not scene.spheres.actor.GetVisibility()


def test_a_click_where_the_browser_drew_nothing_picks_what_is_under_the_pointer():
    # A click where the browser drew nothing comes without an event: the line of sight runs through where
    # the pointer was, from the server's camera. With an event, the event's line of sight picks alike.
    server = get_server("test_large_click", client_type="vue3")
    study = tree_study(unit_length=3.0)
    # binary_tree's units end close together, so their spheres are small: smaller than the joint
    # spheres of the deepest airways, where they hang. Thin airways let them stand out.
    study = study.assign_coords(radius=0.02 * study["radius"])
    scene = LungScene(entity_mesh(study), study["time"].values, time_quantities(study))
    build_viewer(server, scene, "tree (2 samples)")
    server.state.ready()
    state = server.state
    inner, tip = study["endpoints"].values[2047]  # the first terminal unit, on airway 1023
    out = (tip - inner) / np.linalg.norm(tip - inner)
    # The browser's camera, zoomed in on the unit's sphere, which hangs on the airway's tip (inner), from
    # beyond it. The server's camera follows it, set the way trame-vtk sets it (VTK's setters, which
    # leave the clipping range as it was).
    camera = scene.plotter.camera
    camera.SetPosition(*(inner + 2 * out))
    camera.SetFocalPoint(*inner)
    camera.SetViewUp(*np.cross(out, np.eye(3)[np.argmin(np.abs(out))]))
    middle = [400.0, 300.0, *VIEW]  # the middle of the view
    click(server, None, at=middle)
    assert state.pick["title"] == "Terminal unit 2047"
    send(state, pick=None, pick_element=None)
    near, far = ViewPoint.of(camera, *middle).sight()
    click(server, {"mode": "local", "ray": [near.tolist(), far.tolist()]}, at=middle)  # where the browser drew it
    assert state.pick["title"] == "Terminal unit 2047"
    send(state, pick=None, pick_element=None)
    send(state, show_units=False)
    click(server, None, at=middle)  # the hidden unit cannot be picked: the airway behind it, which it hangs on
    assert state.pick["title"] == "Airway 1023 · generation 10"
    send(state, pick=None, pick_element=None)
    click(server, None)  # where the click was is not known
    assert state.pick is None

    server, _, _ = viewer("test_small_click")  # tiny_study: a click on nothing picks nothing, as before
    click(server, None, at=middle)
    assert server.state.pick is None


def test_a_large_tree_is_picked_alike_in_server_rendering():
    # The server-rendered view reports the clicked pixel of the server's image (from the bottom left), and
    # the line of sight comes from the server's camera; it must pick what the browser view picks there.
    server = get_server("test_large_remote", client_type="vue3")
    study = tree_study()
    scene = LungScene(entity_mesh(study), study["time"].values, time_quantities(study))
    build_viewer(server, scene, "tree (2 samples)")
    server.state.ready()
    state, overview = server.state, scene.overview
    renderer, (width, height) = scene.plotter.renderer, scene.plotter.render_window.GetSize()

    def remote(point, offset=(0.0, 0.0)) -> tuple:
        """A click of the server-rendered view near a point, and where it was in the page."""
        renderer.SetWorldPoint(*point, 1.0)
        renderer.WorldToDisplay()
        x, y = np.asarray(renderer.GetDisplayPoint()[:2]) + offset
        return {"mode": "remote", "position": {"x": x, "y": y}, "size": [width, height]}, [x, height - y, width, height]

    event, at = remote([0.0, 0.0, -5.0])
    click(server, event, at=at)
    assert state.pick["title"] == "Airway 0 · generation 0"
    rng = np.random.default_rng(0)
    lines = 0.5 * (overview.lines.mesh.points[0::2] + overview.lines.mesh.points[1::2])
    units = scene.spheres.centres()
    targets = [[0.0, 0.0, -5.0], *lines[rng.choice(len(lines), 20)], *units[rng.choice(len(units), 20)]]
    kinds = set()
    for show_units in (True, False):
        send(state, show_units=show_units)
        for target in targets:  # each drawn within 3 px of the click, so something is picked while it shows
            event, at = remote(target, rng.uniform(-2.0, 2.0, 2))
            element = scene.element_at(event, at)
            assert element == scene.element_at(None, at) == scene.element_at(event)  # the event alone tells it too
            assert element is not None or not show_units
            if element is not None:
                kinds.add("unit" if scene.units[element] else "tube" if overview.is_tube[element] else "line")
                assert show_units or not scene.units[element]  # hidden terminal units are never picked
    assert kinds == {"tube", "line", "unit"}


def test_playback_runs_to_the_last_step_and_stops():
    server, _, _ = viewer("test_play")
    state = server.state

    async def play():
        send(state, time_index=1)
        send(state, play=1)
        for _ in range(40):
            await asyncio.sleep(0.05)
            if not state.play:
                break
        return state.time_index, state.play

    assert asyncio.run(play()) == (2, 0)


def test_mistyped_options_do_not_open_the_starter_scene(monkeypatch, capsys):
    # Under pytest, trame's parser reads its arguments from TRAME_ARGS instead of sys.argv. Should
    # the starter scene open anyway, --server and --timeout 1 make it stop at once.
    monkeypatch.setenv("TRAME_ARGS", "--stdy output/random_field/study.json --server --timeout 1 --port 0")
    with pytest.raises(SystemExit) as stop:
        main()
    assert stop.value.code == 2
    assert "unrecognized arguments: --stdy output/random_field/study.json" in capsys.readouterr().err
