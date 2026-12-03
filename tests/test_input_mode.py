"""The input mode: the inputs that differ between the samples, drawn sample by sample, the bottom
panel that picks a sample, and the popup of one element's input in every sample."""

import asyncio

import numpy as np
import pytest
import xarray as xr
from conftest import with_random_field
from test_app import (
    THROUGH_AIRWAY_1,
    THROUGH_UNIT_3,
    click,
    drawn,
    send,
    slide,
    tiny_study,
    tree_study,
    viewer,
)
from trame.app import get_server

from lungscope.analysis import sampled_inputs, time_quantities
from lungscope.app import build_viewer
from lungscope.views import (
    MEAN,
    STD,
    LungScene,
    entity_mesh,
    sample_chart,
    sample_figure_at,
    sample_panel,
    sample_readout,
)
from lungscope.views.coloring import (
    DIVERGING_COLORMAP,
    UNCERTAINTY_COLORMAP,
    end_field_values,
    field_range,
)

ELASTICITY = [[0.0, 0.0, 0.0, 5000.0, 7000.0], [0.0, 0.0, 0.0, 6000.0, 6500.0]]  # on the two terminal units


def sampled_study() -> xr.Dataset:
    """tiny_study whose terminal units' elasticity differs between its 2 samples, as load_study gives it."""
    study = tiny_study()
    study["elasticity_e"] = (("realization", "entity"), ELASTICITY)
    study["elasticity_e"].attrs["units"] = "Pa"
    return study


def shaped_study() -> xr.Dataset:
    """sampled_study whose airway radius differs between the samples too: 0.9 and 1.1 times tiny_study's."""
    study = sampled_study()
    radius = study["radius"].values
    study = study.drop_vars("radius")
    study["radius"] = (("realization", "entity"), [0.9 * radius, 1.1 * radius])
    study["radius"].attrs["units"] = "mm"
    return study


def input_scene(study: xr.Dataset, overview: bool | None = None) -> LungScene:
    quantities, inputs = time_quantities(study), sampled_inputs(study)
    return LungScene(entity_mesh(study), study["time"].values, quantities, overview=overview, inputs=inputs)


def input_viewer(name: str, study: xr.Dataset | None = None):
    """The viewer page of sampled_study (or ``study``) on its own server, started, and its scene."""
    server = get_server(name, client_type="vue3")
    scene = input_scene(sampled_study() if study is None else study)
    layout = build_viewer(server, scene, "tiny (2 samples)")
    server.state.ready()
    return server, scene, layout


def expected(scene: LungScene, field, step: int) -> list[np.ndarray]:
    return [end_field_values(field, step, element, position) for _, _, element, position in scene._painted]


def table_range(scene: LungScene) -> set:
    """The color ranges of the parts colored point by point."""
    return {actor.mapper.lookup_table.scalar_range for actor, *_ in scene._painted}


def test_a_tree_whose_shape_differs_between_samples_is_drawn_by_its_mean():
    study = shaped_study()
    mesh = entity_mesh(study)
    np.testing.assert_allclose(mesh.cell_data["radius"], [2.0, 1.5, 1.4, 0.0, 0.0])
    v0 = study["v0"].values
    study = study.drop_vars("v0")
    study["v0"] = (("realization", "entity"), [0.5 * v0, 1.5 * v0])
    np.testing.assert_allclose(entity_mesh(study).cell_data["v0"], v0)  # the terminal units stay what they are
    blocks = study["block_id"].values
    study = study.drop_vars("block_id")
    study["block_id"] = (("realization", "entity"), [blocks, blocks[::-1]])
    with pytest.raises(ValueError, match="block_id differs between samples"):
        entity_mesh(study)


def test_inputs_that_differ_between_samples_are_no_color_by_choice():
    scene = input_scene(shaped_study())
    assert list(scene.inputs) == ["elasticity_e", "radius"]
    assert "radius" not in scene.options  # the mean radius the tree is drawn with is in the input mode
    assert "generation" in scene.options and "pressure (mean)" in scene.options
    assert input_scene(tiny_study()).inputs == {}


def test_an_input_is_drawn_sample_by_sample_and_by_its_mean_and_spread():
    scene = input_scene(sampled_study())
    colors = scene._input_colors["elasticity_e"]
    legend = scene.show_input("elasticity_e", 1)
    assert (legend["title"], legend["over_samples"]) == ("elasticity_e [Pa], sample 1", True)
    assert "over_time" not in legend and not scene.changes_over_time
    actors = [actor for actor, *_ in scene._painted]
    for got, want in zip(drawn(scene), expected(scene, colors.samples, 1), strict=True):
        np.testing.assert_allclose(got, want)  # NaN, drawn gray, on the airways
    scene.show_input("elasticity_e", 0)
    assert [actor for actor, *_ in scene._painted] == actors  # another sample: new values, the same actors
    for got, want in zip(drawn(scene), expected(scene, colors.samples, 0), strict=True):
        np.testing.assert_allclose(got, want)

    legend = scene.show_input("elasticity_e", MEAN)
    assert legend["title"] == "elasticity_e [Pa], mean of 2 samples"
    for got, want in zip(drawn(scene), expected(scene, colors.mean, 0), strict=True):
        np.testing.assert_allclose(got, want)
    np.testing.assert_allclose(colors.mean.start[0, 3:], [5500.0, 6750.0])
    legend = scene.show_input("elasticity_e", STD)
    assert legend["title"] == "elasticity_e standard deviation [Pa], 2 samples"
    assert scene._field.cmap == UNCERTAINTY_COLORMAP and scene._field.lo == 0.0


def test_an_inputs_colors_span_all_samples_unless_the_range_is_dynamic():
    scene = input_scene(sampled_study())
    colors = scene._input_colors["elasticity_e"]
    assert scene.dynamic  # a quantity over time starts with the dynamic range
    scene.show_input("elasticity_e", 1)
    assert not scene.dynamic  # an input does not: a color means the same value in every sample
    assert table_range(scene) == {field_range(colors.samples)} == {(5000.0, 7000.0)}
    legend = scene.set_dynamic(True)
    assert table_range(scene) == {field_range(colors.samples, 1)} == {(6000.0, 6500.0)} and legend["zoomed"]
    scene.show_input("elasticity_e", 0)
    assert table_range(scene) == {field_range(colors.samples, 0)}
    scene.show_input("elasticity_e", MEAN)
    assert table_range(scene) == {field_range(colors.mean, 0)}  # its own values
    scene.set_dynamic(False)
    assert table_range(scene) == {field_range(colors.samples)}  # the mean in the colors of the samples
    scene.show("pressure (mean)")
    assert scene.dynamic  # the output mode's setting, as it was


def test_another_sample_keeps_the_value_window_and_another_coloring_opens_it():
    scene = input_scene(sampled_study())
    scene.show_input("elasticity_e", 0)
    whole = scene.legend["range"]
    assert scene.set_window([5500.0, whole["max"]]) is not None
    assert scene._shown.tolist() == [False, False, False, False, True]  # 7000 Pa; 5000 Pa is outside
    scene.show_input("elasticity_e", 1)
    assert scene._shown.tolist() == [False, False, False, True, True]  # sample 1: 6000 and 6500 Pa
    assert not scene.is_window([whole["min"], whole["max"]])
    scene.show_input("elasticity_e", STD)
    assert scene._shown is None and scene.is_window(None)  # the spread is a new coloring: all shown


def test_a_time_step_waits_while_an_input_is_shown():
    scene = input_scene(sampled_study())
    scene.show_input("elasticity_e", 1)
    before = drawn(scene)
    assert scene.paint(2) is None
    for got, want in zip(drawn(scene), before, strict=True):
        np.testing.assert_allclose(got, want)
    scene.show("pressure (mean)")  # back in the output mode: the time step kept
    for got, want in zip(drawn(scene), expected(scene, scene.fields["pressure (mean)"], 2), strict=True):
        np.testing.assert_allclose(got, want)


def test_the_overview_of_a_large_tree_keeps_its_actors_for_inputs():
    study = tree_study()
    units = study["v0"].values > 0
    rng = np.random.default_rng(1)
    study["elasticity_e"] = (("realization", "entity"), np.where(units, rng.uniform(3000, 9000, (2, units.size)), 0.0))
    scene = input_scene(study)
    assert scene.overview is not None
    actors = list(scene.plotter.renderer.actors.values())
    scene.show_input("elasticity_e", 1)
    for got, want in zip(drawn(scene), expected(scene, scene._input_colors["elasticity_e"].samples, 1), strict=True):
        np.testing.assert_allclose(got, want)
    scene.show_input("elasticity_e", STD)
    scene.show("radius")
    assert all(a is b for a, b in zip(scene.plotter.renderer.actors.values(), actors, strict=True))


def panel_input():
    """An input of two samples (ids 3 and 7) on four elements; the second sample varies less."""
    study = xr.Dataset(
        {"e": (("realization", "entity"), [[1.0, 1.0, 1.0, 9.0], [2.0, 4.0, 6.0, 4.0]])},
        coords={"realization": [3, 7], "entity": np.arange(4)},
    )
    study["e"].attrs["units"] = "kPa"
    return sampled_inputs(study)[0]


def test_the_sample_panel_lists_and_charts_every_sample():
    panel = sample_panel(panel_input())
    assert panel["title"] == "e [kPa]"
    rows = panel["rows"]
    assert [row["key"] for row in rows] == [MEAN, STD, 0, 1]
    assert [row["label"] for row in rows] == ["mean", "std", "3", "7"]  # samples by their id
    # over its elements, with the decimals that give the largest value four digits; the std of the
    # field's own values, ddof = 0: sqrt(12)
    assert rows[2] == {
        "key": 0, "label": "3", "lo": "1.000", "hi": "9.000", "mean": "3.000", "std": "3.464", "tip": "Sample 3"
    }
    assert [rows[0][name] for name in ("lo", "hi", "mean")] == ["1.500", "6.500", "3.500"]  # of each element's mean
    assert [rows[1][name] for name in ("lo", "hi")] == ["0.707", "3.536"]  # of each element's std (ddof = 1)

    chart = panel["chart"]
    assert chart["count"] == 2
    first, second = chart["samples"]
    assert (first["x"], first["left"], first["width"], second["x"]) == (25.0, 0.0, 50.0, 75.0)

    def y(value):  # the value axis runs from the lowest value, 1, to the highest, 9, and 6 % of that beyond
        return round(100 * (9.48 - value) / 8.96, 3)

    assert (first["lo"], first["hi"], first["mean"]) == (y(1.0), y(9.0), y(3.0))
    assert (second["lo"], second["hi"], second["mean"]) == (y(2.0), y(6.0), y(4.0))  # a narrower band
    assert chart["band"] == f"25.0,{y(9.0)} 75.0,{y(6.0)} 75.0,{y(2.0)} 25.0,{y(1.0)}"
    # mean ± std stays within the band: 3 - 3.464 is below the first sample's lowest value
    assert chart["spread"].split()[-1] == f"25.0,{y(1.0)}"
    assert chart["line"] == f"25.0,{y(3.0)} 75.0,{y(4.0)}"
    assert [tick["label"] for tick in chart["ticks"]] == ["2.5", "5.0", "7.5"]
    assert chart["ticks"][0]["y"] == y(2.5)
    assert first["tip"] == "Sample 3: 1.000 to 9.000 kPa, mean 3.000, std 3.464"
    assert first["label"] == "3"


def test_the_chart_of_one_elements_input_in_every_sample():
    chart = sample_chart([3, 7, 9], [5000.0, 6000.0, 7000.0], "elasticity_e", "Pa", revision="x")
    figure = sample_figure_at(chart, 1)
    marker = figure["data"][-1]
    assert (marker["x"], marker["y"]) == ([7], [6000.0])
    assert figure["layout"]["shapes"][0]["x0"] == 7
    assert sample_figure_at(chart, MEAN) is chart.figure  # nothing to mark
    readout = sample_readout(chart, 2)
    assert readout["items"][0] == {"label": "sample 9", "value": "7000 Pa"}
    assert readout["items"][2] == {"label": "std", "value": "1000 Pa"}  # the sample standard deviation
    assert readout["items"][3] == {"label": "min–max", "value": "5000 – 7000 Pa"}
    assert [item["label"] for item in sample_readout(chart, STD)["items"]] == ["mean", "std", "min–max"]
    assert sample_chart([0, 1], [np.nan, np.nan], "e", "", revision="x") is None


def test_the_input_mode_shows_the_inputs_and_gives_the_output_mode_back():
    server, scene, layout = input_viewer("test_input_mode")
    state = server.state
    assert (state.has_inputs, state.mode, state.input_by, state.input_pick) == (True, "output", "elasticity_e", 0)
    assert state.input_items == [{"name": "elasticity_e", "where": "terminal units"}]
    page = layout.html
    assert 'v-model="mode"' in page and 'trueValue="output"' in page and 'falseValue="input"' in page
    assert "legend.over_samples" in page  # the dynamic range's tooltip speaks of samples there
    footer = layout.footer.html
    assert "time_index" in footer and "input_panel.rows" in footer  # the time bar, or the samples in its place

    send(state, color_by="pressure (mean)")
    send(state, time_index=2)
    output_legend = state.legend
    assert state.dynamic_range
    send(state, mode="input")
    assert state.legend["title"] == "elasticity_e [Pa], sample 0"
    assert state.dynamic_range is False  # the input mode's own setting: all samples' range
    send(state, input_pick=1)
    assert state.legend["title"] == "elasticity_e [Pa], sample 1"
    send(state, input_pick=7)  # beyond the samples, e.g. from a page of another study: the last
    assert state.legend["title"] == "elasticity_e [Pa], sample 1"
    send(state, dynamic_range=True)
    assert state.legend["zoomed"]  # this sample's values
    window = [6200.0, state.legend["range"]["max"]]
    slide(state, scene, window)
    assert scene._shown.tolist() == [False, False, False, False, True]  # 6500 Pa; 6000 Pa is outside
    send(state, input_pick=0)  # another sample keeps the window
    assert state.value_window == window and scene._shown.tolist() == [False, False, False, False, True]

    async def pick_right_after_a_window():
        send(state, value_window=[6400.0, window[1]])  # sent, not drawn yet: the slider's windows wait a moment
        send(state, input_pick=1)  # the sample picked at once draws the window that waits

    asyncio.run(pick_right_after_a_window())
    assert state.value_window == [6400.0, window[1]]
    assert scene._shown.tolist() == [False, False, False, False, True]  # sample 1: 6500 Pa, not 6000 Pa
    send(state, input_pick=STD)  # the spread is a new coloring: the window opens
    assert state.legend["title"] == "elasticity_e standard deviation [Pa], 2 samples"
    assert state.value_window == [state.legend["range"]["min"], state.legend["range"]["max"]]
    send(state, color_by="generation")  # no coloring of the output mode while the input mode is on
    assert state.legend["title"] == "elasticity_e standard deviation [Pa], 2 samples"

    send(state, color_by="pressure (mean)", mode="output")
    assert state.dynamic_range  # the output mode's setting, as it was
    assert state.legend == output_legend  # the coloring and time step as they were


def test_the_popup_follows_the_mode_and_the_sample():
    server, _, _ = input_viewer("test_input_popup")
    state = server.state
    send(state, mode="input")
    click(server, THROUGH_UNIT_3)
    assert (state.pick["title"], state.pick["subtitle"]) == ("Terminal unit 3", "elasticity_e [Pa] in 2 samples")
    assert state.pick["runs"] is False  # no band toggle and no histogram: an input has no runs over time
    assert state.pick["readout"]["items"][0] == {"label": "sample 0", "value": "5000 Pa"}
    marker = state.pick_chart["data"][-1]
    assert (marker["x"], marker["y"]) == ([0], [5000.0])
    send(state, input_pick=1)
    assert state.pick["readout"]["items"][0] == {"label": "sample 1", "value": "6000 Pa"}
    send(state, input_pick=MEAN)
    assert [item["label"] for item in state.pick["readout"]["items"]] == ["mean", "std", "min–max"]
    click(server, THROUGH_AIRWAY_1)
    assert state.pick["missing"] == "The elasticity_e is not defined for this element."
    send(state, mode="output")
    assert state.pick["subtitle"] == "pressure [Pa] of 2 runs"  # the output mode's popup of the same airway
    assert state.pick["runs"] is True
    assert state.pick["readout"]["time"] == "t = 0.10 s"


def test_the_input_mode_shows_the_field_rebuilt_from_xi_and_says_how():
    study = with_random_field(tiny_study(), [[0.8, -1.1], [-0.4, 1.3]])
    server, scene, _ = input_viewer("test_rebuilt_field", study)
    state = server.state
    assert state.input_items == [
        {"name": "elasticity_e", "where": "terminal units"},
        {"name": "random field log(E/E₀)", "where": "terminal units"},
    ]
    assert state.input_note.startswith("Rebuilt from ξ: E₀ · exp(F·ξ) on the terminal units, with E₀ = 6000 Pa")
    send(state, mode="input", input_by="random field log(E/E₀)")
    assert state.input_note.startswith("F·ξ on the terminal units, with F the Cholesky factor of the prior's")
    assert state.legend["title"] == "random field log(E/E₀), sample 0"
    assert scene._field.cmap == DIVERGING_COLORMAP and scene._field.lo == -scene._field.hi  # centred on 0
    click(server, THROUGH_UNIT_3)
    assert state.pick["subtitle"] == "random field log(E/E₀) in 2 samples"
    click(server, THROUGH_AIRWAY_1)
    assert state.pick["missing"] == "The random field log(E/E₀) is not defined for this element."
    send(state, input_by="elasticity_e")
    assert state.input_note.startswith("Rebuilt from ξ")


def test_the_input_mode_and_the_one_sample_colorings_share_the_picked_sample():
    server, scene, _ = input_viewer("test_shared_pick")
    state = server.state
    send(state, mode="input", input_pick=1)
    assert state.run_pick == 1 and scene.run_pick == 1
    send(state, input_pick=MEAN)  # the mean over the samples leaves the run
    assert state.run_pick == 1
    send(state, mode="output", color_by="pressure (sample)")
    assert state.legend["title"] == "pressure [Pa], sample 1"
    send(state, run_pick=0)
    assert state.input_pick == 0
    send(state, mode="input")
    assert state.legend["title"] == "elasticity_e [Pa], sample 0"


def test_a_study_without_inputs_that_differ_has_no_input_mode():
    server, _, layout = viewer("test_no_input_mode")
    assert server.state.has_inputs is False
    assert "input_panel" not in layout.footer.html
