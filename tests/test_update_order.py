"""The browser applies the scene's updates one at a time, in the order the server sent them.

The page part is checked in Python. The script that orders the updates (``update_order.js``)
runs in Node.js where it is installed (a ``node`` on the PATH, or Windows' ``node.exe`` seen
from WSL), with a stand-in for trame-vtk's browser view: like ``vtk-sync-view``, it draws an
update's time step once the update's arrays are there, at once for arrays it has cached and
later for those it fetches.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import binary_tree
from trame.app import get_server
from trame.ui.vuetify3 import SinglePageLayout

from lungscope.views import LungScene, add_scene_view
from lungscope.views.update_order import COMPONENT, MODULE, SERVE

NODE = shutil.which("node") or shutil.which("node.exe")

BROWSER = """
globalThis.window = globalThis;
let provided = null;  // what the view provides as "view" to the components inside it
window.Vue = { inject: (name, fallback) => (name === "view" ? provided : fallback) };
"""

UPDATES = """
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function browserView() {
  // vtk-sync-view's updateViewState: an update draws its step once its arrays are there
  return {
    drawn: null,
    started: [],  // each update as it starts: its step, and the step drawn then
    updateViewState(update) {
      this.started.push([update.step, this.drawn]);
      return new Promise((resolve, reject) => {
        const draw = () => {
          if (update.fails) return reject(new Error("array not found"));
          this.drawn = update.step;
          resolve();
        };
        if (update.endless) return;
        if (update.fetch) setTimeout(draw, update.fetch);
        else queueMicrotask(draw);  // cached arrays
      });
    },
  };
}

async function receive(view, updates) {
  // the updates as fast playback publishes them, then the time to apply them all
  for (const update of updates) {
    view.updateViewState(update).catch(() => {});
    await sleep(5);
  }
  await sleep(400);
  return { drawn: view.drawn, started: view.started.splice(0) };
}

function viewWithComponent() {
  // the view with the component inside it, set up as Vue sets up the page
  const view = browserView();
  const components = {};
  window.lungscope_update_order.install({ component: (name, definition) => (components[name] = definition) });
  provided = view;
  for (const definition of Object.values(components)) definition.setup();
  return { view, components: Object.keys(components) };
}

// step 8 is fetched from the server, step 10 was seen before and is cached
const PLAYBACK = [{ step: 8, fetch: 100 }, { step: 10 }];

(async () => {
  const results = {};
  results.unordered = await receive(browserView(), PLAYBACK);
  const { view, components } = viewWithComponent();
  results.components = components;
  results.ordered = await receive(view, PLAYBACK);
  const wrapped = view.updateViewState;
  window.lungscope_update_order.inOrder(view);
  results.wrappedOnce = view.updateViewState === wrapped;
  results.later = await receive(view, [{ step: 3, fetch: 50 }, { step: 4 }]);

  const failing = browserView();
  window.lungscope_update_order.inOrder(failing);
  results.failed = await receive(failing, [{ step: 8, fetch: 20, fails: true }, { step: 10 }]);
  const endless = browserView();
  window.lungscope_update_order.inOrder(endless, 100);
  results.endless = await receive(endless, [{ step: 8, endless: true }, { step: 10 }]);

  const warnings = [];
  console.warn = (message) => warnings.push(message);
  window.lungscope_update_order.inOrder(null);  // a view that provides nothing under "view"
  results.warnings = warnings;
  console.log(JSON.stringify(results));
})();
"""


@pytest.fixture(scope="module")
def browser() -> dict:
    """What the stand-in view drew and when each update started, for each case of UPDATES."""
    if NODE is None:
        pytest.skip("Node.js is not installed")
    program = BROWSER + (SERVE / "update_order.js").read_text(encoding="utf-8") + UPDATES
    done = subprocess.run([NODE, "-"], input=program, capture_output=True, text=True, timeout=60, check=True)
    return json.loads(done.stdout)


def test_without_order_an_earlier_step_fetched_late_replaces_the_shown_one(browser):
    # the stand-in has the bug: step 10's cached arrays go on at once, step 8's after them
    assert browser["unordered"] == {"drawn": 8, "started": [[8, None], [10, None]]}


def test_each_update_starts_once_the_one_before_it_is_drawn(browser):
    assert browser["components"] == [COMPONENT]  # the element UpdatesInOrder puts into the view
    assert browser["ordered"] == {"drawn": 10, "started": [[8, None], [10, 8]]}
    assert browser["later"] == {"drawn": 4, "started": [[3, 10], [4, 3]]}
    assert browser["wrappedOnce"]  # a view already in order is not wrapped again


def test_a_failed_or_endless_update_does_not_stop_the_next_one(browser):
    assert browser["failed"] == {"drawn": 10, "started": [[8, None], [10, None]]}
    assert browser["endless"] == {"drawn": 10, "started": [[8, None], [10, None]]}  # after 100 ms


def test_a_view_it_cannot_find_is_reported_in_the_console(browser):
    # e.g. after a trame-vtk version that provides its view otherwise
    assert browser["warnings"] == ["LungScope: no trame-vtk view to apply its updates in order"]


def test_the_scene_view_has_the_browser_apply_its_updates_in_order(request):
    server = get_server(request.node.name, client_type="vue3")
    with SinglePageLayout(server) as layout, layout.content:
        add_scene_view(LungScene(binary_tree(2)), lambda *_: None)
    page = layout.html
    view = page[page.index("<vtk-remote-local-view") : page.index("</vtk-remote-local-view>")]
    # inside the view, which hands it on to its vtk-sync-view
    assert f"<{COMPONENT}" in view
    assert set(MODULE["scripts"]) <= set(server.state.trame__scripts)
    assert "lungscope_update_order" in server.state.trame__vue_use
    script = Path(server.serve["__lungscope"]) / "update_order.js"
    assert script == SERVE / "update_order.js" and script.is_file()
