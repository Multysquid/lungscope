"""Entry points for the local LungScope application.

    lungscope --study output/random_field/study.json   lung viewer for a forward-UQ study
    lungscope --mesh examples/random_field/lung.vtu     lung viewer for a single mesh file
    lungscope                                           the starter scene

    lungscope --study output/random_field_large/study.json --lobes examples/random_field_large
        the lung drawn from lobe masks (lobe_*.nii.gz) instead of the illustrative one; this
        16-generation tree, like any of more than 2,000 elements, is drawn as an overview
    lungscope-fit-lobes examples/random_field_large --mesh examples/random_field_large/lung.vtu
        fit where the lobe masks sit on the mesh and write lobes.json next to them

trame's own options apply as well, e.g. ``--port 8080``, or ``--server`` to open no browser.

The app reads the files through ``data`` and computes the quantities through ``analysis``. It
builds the trame layout and coordinates the selections between the views: the coloring
("Color by"), the time step (time bar and playback), the value window and the dynamic range (the
legend's slider and switch) and the clicked element, whose runs a popup plots. The "One sample"
colorings show one run's values, which a sample picker in the time bar steps through. A click opens the popup with the quantity shown, or the pressure while the coloring does
not change over time; the popup follows the time step and the coloring until it is closed. It
draws a band around the runs, min–max around the mean or quantile ranges around the median (a
toggle in its corner offers each band of ``analysis.BANDS``), and beside the plot a histogram of
the runs' values at the time step.

A study whose inputs differ between the samples (such as a random elasticity field) gets an
Input/Output mode switch in the top left corner. The output mode is the viewer described above.
The input mode shows the model's inputs instead: the side panel lists the inputs that differ
between the samples, the bottom panel (in place of the time bar) picks a sample, or the mean or
the standard deviation over the samples, from a table and a chart of each sample's values, and
the popup plots the clicked element's input in every sample. A random field that can be rebuilt
from the samples' coefficients ξ (see ``analysis.reconstruct_field``) is shown rebuilt, and as the
field log(E/E₀) itself; a line under the list says how and how well it matches the sample files.
"""

import argparse
import asyncio
import math
import os
from pathlib import Path

import numpy as np
from trame.app import asynchronous, get_server
from trame.ui.vuetify3 import SinglePageLayout, SinglePageWithDrawerLayout
from trame.widgets import html
from trame.widgets import vuetify3 as v3

from lungscope.analysis import BANDS, SampledInput, fit_lobes, sampled_inputs, terminal_unit_centres, time_quantities
from lungscope.data import load_lobes, load_mesh, load_study, read_input, save_lobe_transform
from lungscope.views import (
    MEAN,
    STD,
    LungScene,
    add_demo_view,
    add_legend,
    add_run_chart,
    add_sample_picker,
    add_scene_view,
    element_title,
    entity_mesh,
    figure_at,
    histogram_at,
    lobe_surface,
    run_chart,
    run_readout,
    sample_chart,
    sample_figure_at,
    sample_panel,
    sample_readout,
)

TAB_TITLE = "LungScope"  # the browser tab's title; trame's default is "Trame"
INK = "#52514e"
MUTED = "#898781"
DRAWER_WIDTH = 260
POPUP_WIDTH = 480
HISTOGRAM_WIDTH = 240  # beside the plot of the runs, which widens the popup by as much
CHART_HEIGHT = 340
SAMPLE_PANEL_HEIGHT = 210  # the input mode's bottom panel, in place of the time bar
MODE_TIP = "Input/Output mode: the model's inputs, one sample at a time, or its outputs over time"
DEFAULT_SPEED = 5  # time steps per second
MAX_SPEED = 20
FAST = 4  # the fast buttons play this many times faster than the speed slider
MAX_FPS = 20  # playback checks the clock this often; slower drawing skips time steps
PLAY_BUTTONS = (  # play mode, icon, label, mirrored icon
    (-2, "mdi-rewind", "Reverse fast", False),
    (-1, "mdi-play", "Reverse", True),
    (0, "mdi-stop", "Stop", False),
    (1, "mdi-play", "Play", False),
    (2, "mdi-fast-forward", "Play fast", False),
)


def main() -> None:
    """Start the browser application: the lung viewer for --study or --mesh, else the starter scene."""
    server = get_server(client_type="vue3")
    source = server.cli.add_mutually_exclusive_group()
    source.add_argument(
        "--study", metavar="PATH", help="study.json of a forward-UQ study (all completed samples, with time)"
    )
    source.add_argument("--mesh", metavar="PATH", help="a single lung model file (.vtu with line elements)")
    server.cli.add_argument(
        "--lobes",
        metavar="DIR",
        help="folder with lobe masks (lobe_*.nii.gz) and lobes.json, which places them on the mesh; "
        "the lung is drawn from them",
    )
    args, unknown = server.cli.parse_known_args()
    given = args.study if args.study is not None else args.mesh
    if given is None:
        # trame's own options are known to the parser; anything else is a mistake, such as a
        # mistyped --study or a path without it, which must not quietly open the starter scene
        if unknown:
            server.cli.error(f"unrecognized arguments: {' '.join(unknown)}")
        if args.lobes is not None:
            server.cli.error("--lobes needs --study or --mesh")
        build_starter(server)
    else:
        path = Path(given).expanduser().resolve()
        if not path.is_file():
            server.cli.error(f"file not found: {path}")
        lung = None
        if args.lobes is not None:  # before the study, which can take minutes to load
            try:
                lobes = load_lobes(args.lobes)
            except (FileNotFoundError, ValueError) as error:
                server.cli.error(str(error))
            placed = [lobes.mesh_from_index(lobe) for lobe in lobes.lobes]
            lung = lobe_surface([lobe.mask for lobe in lobes.lobes], placed)
        if args.study is not None:
            study = load_study(path)
            quantities, inputs, samples = time_quantities(study), sampled_inputs(study), study["realization"].values
            scene = LungScene(
                entity_mesh(study), study["time"].values, quantities, lung=lung, inputs=inputs, samples=samples
            )
            build_viewer(server, scene, f"{path.parent.name} ({study.sizes['realization']} samples)")
        else:
            build_viewer(server, LungScene(load_mesh(path), lung=lung), path.name)
    server.start()


def fit_lobes_main() -> None:
    """lungscope-fit-lobes: fit where lobe masks sit on a lung model's mesh, write lobes.json.

    For masks that come without the transform to the mesh, e.g. the CT lobes of a PneumoGen tree.
    An existing lobes.json, which may hold a known transform, is only replaced with --force.
    """
    parser = argparse.ArgumentParser(
        prog="lungscope-fit-lobes",
        description="Fit the affine transform that puts a lung model's terminal units into its lobe masks "
        "(lobe_*.nii.gz), and write it to lobes.json in the masks' folder for lungscope --lobes.",
    )
    parser.add_argument("lobes", metavar="DIR", help="folder with the lobe masks")
    parser.add_argument(
        "--mesh", metavar="PATH", required=True, help="the lung model (.vtu with line elements, v0 on terminal units)"
    )
    parser.add_argument("--force", action="store_true", help="replace an existing lobes.json")
    args = parser.parse_args()
    mesh = Path(args.mesh).expanduser().resolve()
    if not mesh.is_file():
        parser.error(f"file not found: {mesh}")
    try:
        lobes = load_lobes(args.lobes, placed=False)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    if lobes.mesh_from_world is not None and not args.force:
        parser.error(f"{lobes.folder} already has a lobes.json; --force replaces it")
    endpoints, arrays = read_input(mesh)
    volume = arrays.get("v0", arrays.get("v_0"))
    units = terminal_unit_centres(endpoints, volume) if volume is not None else []
    if len(units) < 4:
        parser.error(f"{mesh}: too few terminal units (elements with v0 > 0) to fit")
    print(f"Fitting {len(units)} terminal units into {len(lobes.lobes)} lobes ...", flush=True)
    fit = fit_lobes(units, [lobe.mask for lobe in lobes.lobes], [lobe.world_from_index for lobe in lobes.lobes])
    record = {
        "method": "lungscope-fit-lobes: affine transform that puts the terminal units into the lobes "
        "(iterative closest points from 48 axis orders)",
        "note": "fitted, not given: replace mesh_from_world with the transform the masks belong to, if known",
        "mesh": os.path.relpath(mesh, lobes.folder),
        "terminal_units": len(units),
        "inside": round(fit.inside, 4),
        "similarity_inside": round(fit.similarity_inside, 4),
        "units_per_lobe": {lobe.name: count for lobe, count in zip(lobes.lobes, fit.per_lobe, strict=True)},
    }
    path = save_lobe_transform(lobes.folder, fit.mesh_from_world, record)
    print(f"{fit.inside:.1%} of the terminal units are inside a lobe (without stretching: {fit.similarity_inside:.1%}).")
    print(f"Wrote {path}")


def build_starter(server) -> SinglePageLayout:
    """The starter page: a generated VTK scene to check the setup without simulation files."""
    server.state.trame__title = TAB_TITLE
    with SinglePageLayout(server) as layout:
        layout.title.set_text("LungScope")
        _remove_footer(layout)

        with layout.content, html.Main(classes="pa-6"):
            html.H2("Starter scene", classes="text-h6")
            html.P(
                "Rotate or zoom the generated VTK geometry to check your setup.",
                classes="text-body-2 mb-4",
            )
            add_demo_view()
    return layout


def build_viewer(server, scene: LungScene, title: str) -> SinglePageWithDrawerLayout:
    """The lung viewer page for one scene, and the state that links its views.

    State: the coloring (``color_by``), the value window (``value_window``, the legend's slider),
    whether the colors span the values drawn now, e.g. the shown time step's, or the whole range
    (``dynamic_range``, the legend's switch), the time step (``time_index``, with ``play`` and
    ``speed``), the visible parts (``show_units``, ``show_lung``) and the clicked element
    (``pick_element``, None while the popup is closed), with the band its plot draws around the
    runs (``pick_band``, one of ``pick_bands``). Each change redraws the views it concerns. A new
    coloring opens the value window to its whole range.

    The mode (``mode``: "output", or "input" where the scene has inputs that differ between the
    samples) decides what is shown. The input mode shows one input (``input_by``) and of it one
    sample, by its position, or its mean or standard deviation over the samples (``input_pick``:
    a position, MEAN or STD). Another sample keeps the value window, as another time step does;
    the dynamic range has a setting of its own in each mode (see ``LungScene.set_dynamic``). The
    output mode keeps its coloring and time step for the way back; playback stops on the way in.

    The "One sample" colorings of the output mode (``run_names``) show one run, ``run_pick`` (a
    position; ``run_ids`` are the sample ids), which the time bar's sample picker sets. It is the
    input mode's sample too: picking a sample in either mode picks it in the other, while the
    input mode's mean and standard deviation leave it. Another run keeps the value window, and the
    popup draws the run bold.
    """
    state = server.state
    times = scene.times
    last = len(times) - 1
    charted = scene.charted
    inputs = scene.inputs
    state.trame__title = "LungScope"
    state.times = [float(t) for t in times]
    state.time_index = 0
    state.play = 0  # -2 reverse fast, -1 reverse, 0 stopped, 1 play, 2 play fast
    state.speed = DEFAULT_SPEED
    state.color_groups = scene.groups
    state.color_by = scene.color_by
    state.legend = scene.legend
    state.value_window = _whole_range(scene.legend)
    state.dynamic_range = scene.dynamic
    state.has_units = state.show_units = scene.has_units
    state.has_lung = state.show_lung = scene.has_lung
    state.pick_element = None  # the element the popup shows, None while it is closed
    state.pick = None  # the popup's text: title, subtitle, note, readout, missing; runs: an output's runs
    state.pick_chart = {"data": [], "layout": {}}  # its Plotly figure
    state.pick_bands = list(BANDS)  # the bands it offers around the runs: "min–max", "quantiles"
    state.pick_band = state.pick_bands[0]  # the band it draws
    state.pick_histogram = {"data": [], "layout": {}}  # the histogram of the runs at the time step
    state.pick_modes = ["click"] if charted or inputs else []
    state.pick_from = [0, 0]  # where the pointer went down in the 3D view
    state.pick_moved = False  # whether it moved from there before it came up (a drag)
    state.pick_at = None  # where it came up: [x, y, width, height, ratio] in the view (see add_scene_view)
    state.has_inputs = bool(inputs)
    state.mode = "output"
    state.input_items = [  # the side panel's list in the input mode
        {"name": name, "where": _where_defined(sampled, scene.units)} for name, sampled in inputs.items()
    ]
    state.input_by = next(iter(inputs), None)
    state.input_pick = 0  # the first sample
    state.input_panel = sample_panel(inputs[state.input_by]) if inputs else None
    state.input_note = inputs[state.input_by].note if inputs else ""  # under the list: where its values come from
    state.run_names = list(scene.runs)  # the "One sample" colorings, for which the time bar picks the run
    state.run_ids = [int(sample) for sample in scene.samples]
    state.run_pick = scene.run_pick  # their run, by position; the input mode's sample as well
    popup = {"key": None, "chart": None}  # the chart shown: for which element and quantity or input

    @server.trigger("click_element")
    def on_click(event=None, moved=False, at=None, *_) -> None:
        """A click in the 3D view that ended no drag: show the element under it in the popup."""
        if moved:
            return
        element = scene.element_at(event, at)
        if element is not None:
            state.pick_element = element

    def in_input_mode() -> bool:
        return state.mode == "input" and state.input_by in inputs

    def picked(sampled: SampledInput):
        """What of the input the input mode shows: MEAN, STD, or a sample's position within range."""
        pick = state.input_pick
        if pick in (MEAN, STD):
            return pick
        try:
            return min(max(int(pick), 0), len(sampled.realizations) - 1)
        except (TypeError, ValueError):
            return 0

    def update_popup() -> None:
        """Fill the popup for the selected element and the current time step or sample, or close it."""
        element = state.pick_element
        if element is None or not (charted or in_input_mode()):
            popup["key"] = popup["chart"] = None
            state.pick = None
            return
        element = int(element)
        if in_input_mode():
            update_input_popup(element)
            return
        quantity = charted.get(state.color_by) or scene.runs.get(state.color_by) or next(iter(charted.values()))
        band = state.pick_band if state.pick_band in BANDS else state.pick_bands[0]
        if popup["key"] != (element, quantity.name, band):
            popup["key"] = (element, quantity.name, band)
            popup["chart"] = run_chart(
                times,
                quantity.members[:, :, element],
                quantity.member_label,
                quantity.unit,
                revision=f"{element}/{quantity.name}",  # another band keeps the reader's zoom
                band=band,
            )
        chart, step = popup["chart"], int(state.time_index)
        run, name = None, ""  # the run the 3D view shows, drawn bold
        if state.color_by in scene.runs:
            run, name = scene.run_pick, f"sample {int(scene.samples[scene.run_pick])}"
        unit = f" [{quantity.unit}]" if quantity.unit else ""
        state.pick = {
            "title": element_title(scene.mesh, element, bool(scene.units[element])),
            "subtitle": f"{quantity.member_label}{unit} of {len(quantity.members)} runs",
            "note": quantity.member_note,
            "readout": run_readout(chart, step, run, name) if chart else None,
            "missing": "" if chart else f"The {quantity.member_label} is not defined for this element.",
            "runs": True,  # the band toggle and the histogram
        }
        if chart:
            state.pick_chart = figure_at(chart, step, run, name)
            state.pick_histogram = histogram_at(chart, step, run, name)

    def update_input_popup(element: int) -> None:
        """The popup in the input mode: the element's value of the shown input in every sample."""
        sampled = inputs[state.input_by]
        if popup["key"] != (element, "input", sampled.name):
            popup["key"] = (element, "input", sampled.name)
            popup["chart"] = sample_chart(
                sampled.realizations,
                sampled.members[:, element],
                sampled.name,
                sampled.unit,
                revision=f"{element}/input/{sampled.name}",
            )
        chart, pick = popup["chart"], picked(sampled)
        unit = f" [{sampled.unit}]" if sampled.unit else ""
        state.pick = {
            "title": element_title(scene.mesh, element, bool(scene.units[element])),
            "subtitle": f"{sampled.name}{unit} in {len(sampled.realizations)} samples",
            "note": "",
            "readout": sample_readout(chart, pick) if chart else None,
            "missing": "" if chart else f"The {sampled.name} is not defined for this element.",
            "runs": False,
        }
        if chart:
            state.pick_chart = sample_figure_at(chart, pick)

    def show_mode() -> None:
        """Show what the mode shows: the input picked, or the coloring of the output mode.

        A new coloring opens the value window to its whole range; another sample of the same input
        keeps it, also a window that the slider sent just now and that waits to be drawn. The
        legend's switch shows the dynamic range of the mode.
        """
        before = scene.coloring
        if in_input_mode():
            sampled = inputs[state.input_by]
            state.legend = scene.show_input(sampled.name, picked(sampled))
        elif state.color_by in scene.options:
            state.legend = scene.show(state.color_by)
        if scene.coloring != before or scene.coloring[0] == "color_by":  # show() opens the window
            state.value_window = _whole_range(state.legend)
        elif not scene.is_window(state.value_window):
            state.legend = scene.set_window(state.value_window) or state.legend
        state.dynamic_range = scene.dynamic
        scene.update_view()
        update_popup()

    @state.change("pick_element")
    def on_pick_element(**_):
        update_popup()

    @state.change("pick_band")
    def on_pick_band(pick_band, **_):
        if pick_band not in BANDS:  # e.g. from a page of an older app: the default
            state.pick_band = state.pick_bands[0]
        if state.pick_element is not None and not in_input_mode():
            update_popup()

    @state.change("color_by")
    def on_color_by(color_by, **_):
        if color_by in scene.options and not in_input_mode():
            state.legend = scene.show(color_by)
            state.value_window = _whole_range(state.legend)
            scene.update_view()
            update_popup()

    @state.change("mode")
    def on_mode(mode, **_):
        if mode == "input":
            state.play = 0  # the time bar makes way for the samples
        show_mode()

    @state.change("input_by")
    def on_input_by(input_by, **_):
        if input_by in inputs:
            state.input_panel = sample_panel(inputs[input_by])
            state.input_note = inputs[input_by].note
            if in_input_mode():
                show_mode()

    @state.change("input_pick")
    def on_input_pick(input_pick, **_):
        if input_pick not in (MEAN, STD) and scene.runs:  # a sample: the output mode's run too
            try:
                position = int(input_pick)
            except (TypeError, ValueError):
                position = None
            if position is not None and position != state.run_pick:
                state.run_pick = position
        if in_input_mode():
            show_mode()

    @state.change("run_pick")
    def on_run_pick(run_pick, **_):
        """Another run for the "One sample" colorings; it is the input mode's sample, too."""
        try:
            position = int(run_pick)
        except (TypeError, ValueError):
            position = scene.run_pick
        legend = scene.set_run(position)
        if scene.run_pick != run_pick:  # out of range: the nearest run
            state.run_pick = scene.run_pick
        if legend is not None:
            state.legend = legend
            scene.update_view()
        if inputs and state.input_pick != scene.run_pick:
            state.input_pick = scene.run_pick
        if state.pick_element is not None and not in_input_mode():
            update_popup()

    window = {"task": None, "asked": 0}  # the latest window comes in while the one before is drawn

    @state.change("value_window")
    def on_value_window(value_window, **_):
        window["asked"] += 1
        task = window["task"]
        if (task is None or task.done()) and not scene.is_window(value_window):
            window["task"] = asynchronous.create_task(draw_window())

    async def draw_window() -> None:
        """Draw the latest value window, until no newer one came in while the last was drawn.

        The slider sends its window many times a second while it is dragged; on a large tree
        drawing one takes longer than that, so only the latest is drawn.
        """
        drawn = None
        while drawn != window["asked"]:
            await asyncio.sleep(1 / MAX_FPS)  # the windows that wait come in first
            drawn = window["asked"]
            legend = scene.set_window(state.value_window)
            if legend is not None:
                with state:
                    state.legend = legend
                    scene.update_view()

    @state.change("dynamic_range")
    def on_dynamic_range(dynamic_range, **_):
        legend = scene.set_dynamic(dynamic_range)
        if legend is not None:
            state.legend = legend
            scene.update_view()

    @state.change("show_lung")
    def on_show_lung(show_lung, **_):
        scene.set_lung_visible(show_lung)
        scene.update_view()

    @state.change("show_units")
    def on_show_units(show_units, **_):
        scene.set_units_visible(show_units)
        scene.update_view()

    @state.change("time_index")
    def on_time_index(time_index, **_):
        legend = scene.paint(time_index)
        if legend is not None:  # with the dynamic range or a value window, the legend follows the step
            state.legend = legend
        if scene.changes_over_time or scene.sizes_over_time:  # the colors, or the terminal units' sizes
            scene.update_view()
        if state.pick_element is not None and not in_input_mode():
            update_popup()

    playback = {"task": None}

    @state.change("play")
    def on_play(play, **_):
        if not play or last < 1:
            return
        index = int(state.time_index)
        if play > 0 and index >= last:  # play again from the start (reverse: from the end)
            state.time_index = 0
        elif play < 0 and index <= 0:
            state.time_index = last
        task = playback["task"]
        if task is None or task.done():
            playback["task"] = asynchronous.create_task(run_playback())

    async def run_playback() -> None:
        """Step through the times while a play mode is on; stop at the first or last step.

        The step follows the elapsed time, so the speed holds even when drawing a frame takes
        longer than the time between two steps; steps are skipped then.
        """
        loop = asyncio.get_running_loop()
        current, direction = int(state.time_index), 0
        position, before = float(current), loop.time()
        while state.play:
            await asyncio.sleep(1 / MAX_FPS)
            mode, now = int(state.play), loop.time()
            if not mode:
                break
            if int(state.time_index) != current or (mode > 0) != (direction > 0):
                # moved with the slider, or the direction changed: go on from the shown step
                current = int(state.time_index)
                position = float(current)
            direction = 1 if mode > 0 else -1
            rate = max(1.0, float(state.speed)) * (FAST if abs(mode) == 2 else 1)  # steps per second
            position += direction * rate * (now - before)
            before = now
            index = math.floor(position) if direction > 0 else math.ceil(position)
            if index == current:
                continue
            with state:
                if (direction > 0 and index >= last) or (direction < 0 and index <= 0):
                    index = last if direction > 0 else 0
                    state.play = 0
                state.time_index = current = index

    switch = {"color": "primary", "density": "compact", "hide_details": True, "classes": "mr-6 flex-grow-0"}
    state.trame__title = TAB_TITLE
    with SinglePageWithDrawerLayout(server, width=DRAWER_WIDTH) as layout:
        layout.title.set_text(f"LungScope · {title}")
        with layout.toolbar:
            v3.VSpacer()
            v3.VSwitch(v_if="has_units", v_model=("show_units",), label="Terminal units", **switch)
            v3.VSwitch(v_if="has_lung", v_model=("show_lung",), label="Lung", **switch)
        with layout.drawer, html.Div(classes="d-flex flex-column fill-height"):
            _mode_switch()
            with html.Div(v_if="mode !== 'input'", style="flex: 1 1 0; min-height: 0"):
                _color_by_list()
            with html.Div(v_else=True, style="flex: 1 1 0; min-height: 0"):
                _input_list()
        with (
            layout.content,
            v3.VContainer(fluid=True, classes="pa-0 fill-height", style="position: relative"),
        ):
            add_scene_view(scene, on_click)
            add_legend()
            _popup()
        if last >= 1 or inputs:
            layout.footer.clear()
            with layout.footer:
                if last >= 1:
                    with html.Div(v_if="mode !== 'input'", classes="w-100"):
                        _time_bar(len(times))
                if inputs:
                    with html.Div(v_if="mode === 'input'", classes="w-100"):
                        add_sample_picker(SAMPLE_PANEL_HEIGHT)
        else:
            _remove_footer(layout)
    return layout


def _where_defined(sampled: SampledInput, units) -> str:
    """On which elements an input is defined: the airways, the terminal units, or both."""
    defined = np.isfinite(sampled.members).any(axis=0)
    on_units, on_airways = (defined & units).any(), (defined & ~units).any()
    if on_units and on_airways:
        return "airways and terminal units"
    return "terminal units" if on_units else "airways" if on_airways else "no element"


def _remove_footer(layout) -> None:
    """Remove the footer that trame's page layouts bring along.

    It links to trame and Kitware ("© 2025 Kitware Inc.") and shows trame's busy indicator. The
    footer element stays in the page but is empty, hidden and out of the app layout, which would
    otherwise keep its height free at the bottom of the page.
    """
    layout.footer.clear()
    layout.footer.app = None
    layout.footer.hide()


def _whole_range(legend: dict | None) -> list | None:
    """The value window over a legend's whole range (see ``LungScene.set_window``); None without one."""
    span = (legend or {}).get("range")
    return None if span is None else [span["min"], span["max"]]


def _color_by_list() -> None:
    """Side panel: the "Color by" choices as a scrolling list, in groups (see state.color_groups)."""
    with html.Div(classes="d-flex flex-column fill-height"):
        html.Div("Color by", classes="text-subtitle-1 font-weight-medium px-4 pt-3 pb-1")
        with (
            v3.VList(density="compact", nav=True, classes="pt-0", style="overflow-y: auto; flex: 1 1 0"),
            html.Div(v_for="group in color_groups", key="group.title"),
        ):
            v3.VListSubheader("{{ group.title }}")
            v3.VListItem(
                v_for="name in group.items",
                key="name",
                title=("name",),
                active=("color_by === name",),
                click="color_by = name",
                color="primary",
                rounded="lg",
            )
            v3.VListItem(v_if="!group.items.length", title="none yet", disabled=True)


def _mode_switch() -> None:
    """Top of the side panel: the Input/Output mode switch (state ``mode``), for a study with inputs
    that differ between the samples (``has_inputs``). A click on either word picks its mode, too."""
    word = (
        "{{ color: mode === '{mode}' ? '{ink}' : '{muted}', fontWeight: mode === '{mode}' ? 500 : 400, "
        "cursor: 'pointer', userSelect: 'none' }}"
    )
    with html.Div(
        v_if="has_inputs",
        classes="d-flex align-center px-4 pt-3",
        style="gap: 10px",
        raw_attrs=[f'title="{MODE_TIP}"'],
    ):
        html.Span(
            "Input",
            classes="text-body-2",
            style=(word.format(mode="input", ink=INK, muted=MUTED),),
            click="mode = 'input'",
        )
        v3.VSwitch(
            v_model=("mode",),
            true_value="output",
            false_value="input",
            color="primary",
            base_color="primary",
            density="compact",
            hide_details=True,
            inset=True,
            classes="flex-grow-0",
            raw_attrs=['aria-label="Input/Output mode"'],
        )
        html.Span(
            "Output",
            classes="text-body-2",
            style=(word.format(mode="output", ink=INK, muted=MUTED),),
            click="mode = 'output'",
        )


def _input_list() -> None:
    """Side panel in the input mode: the inputs that differ between the samples (state input_items),
    and under them where the shown input's values come from (``input_note``), e.g. rebuilt from ξ."""
    with html.Div(classes="d-flex flex-column fill-height"):
        html.Div("Inputs", classes="text-subtitle-1 font-weight-medium px-4 pt-3 pb-1")
        with v3.VList(density="compact", nav=True, classes="pt-0", style="overflow-y: auto; flex: 1 1 0"):
            v3.VListSubheader("Different in every sample")
            v3.VListItem(
                v_for="item in input_items",
                key="item.name",
                title=("item.name",),
                subtitle=("item.where",),
                active=("input_by === item.name",),
                click="input_by = item.name",
                color="primary",
                rounded="lg",
            )
        html.Div("{{ input_note }}", v_if="input_note", classes="text-caption px-4 pt-2 pb-3", style=f"color: {MUTED}")


def _sample_stepper() -> None:
    """In the time bar, while a "One sample" coloring is shown: which run, ◀ sample 3 ▶ (``run_pick``)."""
    with html.Div(v_if="run_names.includes(color_by)", classes="d-flex align-center"):
        v3.VDivider(vertical=True, classes="mx-3")
        _sample_step(-1, "mdi-chevron-left", "Previous sample", disabled="run_pick <= 0")
        html.Div("sample {{ run_ids[run_pick] }}", classes="text-body-2 text-no-wrap text-center", style="min-width: 76px")
        _sample_step(1, "mdi-chevron-right", "Next sample", disabled="run_pick >= run_ids.length - 1")


def _sample_step(step: int, icon: str, label: str, disabled: str) -> None:
    """A button of the sample picker: ``step`` samples on, within the samples."""
    with v3.VBtn(
        icon=True,
        size="small",
        variant="text",
        disabled=(disabled,),
        click=f"run_pick = Math.min(Math.max(run_pick + ({step}), 0), run_ids.length - 1)",
        raw_attrs=[f'title="{label}"', f'aria-label="{label}"'],
    ):
        v3.VIcon(icon)


def _time_bar(count: int) -> None:
    """Bottom bar: playback buttons, the time step slider, and the playback speed."""
    with html.Div(classes="d-flex align-center w-100 py-1", style="gap: 2px"):
        for mode, icon, label, mirrored in PLAY_BUTTONS:
            with v3.VBtn(
                icon=True,
                size="small",
                variant=(f"play === {mode} ? 'tonal' : 'text'",),
                color=(f"play === {mode} ? 'primary' : undefined",),
                click=f"play = {mode}",
                raw_attrs=[f'title="{label}"', f'aria-label="{label}"'],
            ):
                v3.VIcon(icon, **({"style": "transform: scaleX(-1)"} if mirrored else {}))
        v3.VSlider(
            v_model=("time_index",),
            min=0,
            max=count - 1,
            step=1,
            color="primary",
            density="compact",
            hide_details=True,
            classes="mx-4 flex-grow-1",
        )
        html.Div(
            "t = {{ times[time_index].toFixed(2) }} s · step {{ time_index + 1 }} / " + str(count),
            classes="text-body-2 text-no-wrap",
            style="min-width: 170px",
        )
        _sample_stepper()
        v3.VDivider(vertical=True, classes="mx-3")
        html.Div("Speed", classes="text-body-2 mr-2")
        v3.VSlider(
            v_model=("speed",),
            min=1,
            max=MAX_SPEED,
            step=1,
            color="primary",
            density="compact",
            hide_details=True,
            style="max-width: 140px; min-width: 100px",
        )
        html.Div("{{ speed }} steps/s", classes="text-body-2 text-no-wrap ml-2 mr-2", style="min-width: 72px")


def _popup() -> None:
    """Floating card, top right: every run of the shown quantity at the clicked element.

    It shows state.pick (text) and state.pick_chart (Plotly figure); × closes it. For an output's
    runs (``pick.runs``) a toggle picks the band around them (``pick_band``), and the histogram of
    their values at the time step (``pick_histogram``) stands beside the plot, in a card as much
    wider.
    """
    width = f"pick.runs ? {POPUP_WIDTH + HISTOGRAM_WIDTH} : {POPUP_WIDTH}"  # a JavaScript expression
    style = (
        f"`position: absolute; top: 16px; right: 16px; z-index: 2; width: ${{{width}}}px; "
        "max-width: calc(100% - 32px)`"
    )
    with v3.VCard(v_if="pick", elevation=3, style=(style,)):
        with html.Div(classes="d-flex align-start pl-4 pr-1 pt-2"):
            with html.Div(classes="flex-grow-1 pt-1"):
                html.Div("{{ pick.title }}", classes="text-subtitle-1 font-weight-medium")
                html.Div("{{ pick.subtitle }}", classes="text-body-2", style=f"color: {INK}")
            _band_toggle()
            v3.VBtn(
                icon="mdi-close",
                size="small",
                variant="text",
                click="pick = null; pick_element = null",
                raw_attrs=['title="Close"', 'aria-label="Close"'],
            )
        html.Div("{{ pick.missing }}", v_if="pick.missing", classes="text-body-2 px-4 pt-4 pb-6")
        with html.Div(v_else=True, classes="px-2 pb-3"):
            with html.Div(classes="d-flex"):
                with html.Div(style="flex: 1 1 0; min-width: 0"):
                    add_run_chart("pick_chart", CHART_HEIGHT)
                with html.Div(v_if="pick.runs", style=f"flex: 0 0 {HISTOGRAM_WIDTH}px"):
                    add_run_chart("pick_histogram", CHART_HEIGHT, mode_bar=False)
            with html.Div(v_if="pick.readout", classes="d-flex align-start px-2 pt-1", style="gap: 16px"):
                html.Div(
                    "{{ pick.readout.time }}",
                    v_if="pick.readout.time",
                    classes="text-body-2 font-weight-medium text-no-wrap",
                )
                with html.Div(v_for="item in pick.readout.items", key="item.label"):
                    html.Div("{{ item.value }}", classes="text-body-2 text-no-wrap")
                    html.Div("{{ item.label }}", classes="text-caption", style=f"color: {MUTED}")
            html.Div("{{ pick.note }}", v_if="pick.note", classes="text-caption px-2 pt-2", style=f"color: {MUTED}")


def _band_toggle() -> None:
    """In the popup's top right corner, for an output's runs: the band around them (``pick_band``),
    one button for each band of ``analysis.BANDS`` (``pick_bands``)."""
    with v3.VBtnToggle(
        v_if="pick.runs && !pick.missing",
        v_model=("pick_band",),
        mandatory=True,
        density="compact",
        variant="outlined",
        divided=True,
        color="primary",
        classes="mt-1 mr-1",
        raw_attrs=['title="The band around the runs"'],
    ):
        v3.VBtn("{{ band }}", v_for="band in pick_bands", key="band", value=("band",), size="small", classes="text-none")
