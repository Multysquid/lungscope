"""What an update sends to the browser, and what a page gets when it opens, without a browser.

The page's server sets up its protocols as ``server.start()`` does, without a network (as in
test_rendering); the browser's requests are the protocols' methods, called directly, and what
the server publishes to the browser is recorded.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import pyvista as pv
from trame.app import get_server
from trame.ui.vuetify3 import SinglePageLayout
from trame_pyvista.ui import get_viewer
from trame_server.protocol import CoreServer
from trame_vtk.modules.vtk.protocols import vtkWebPublishImageDelivery
from trame_vtk.modules.vtk.serializers import (
    SynchronizationContext,
    registry,
    serialize,
)
from trame_vtk.modules.vtk.serializers import data as trame_vtk_data
from trame_vtk.modules.vtk.serializers import helpers as trame_vtk_helpers
from trame_vtk.modules.vtk.serializers.utils import reference_id, wrap_id
from vtkmodules.vtkRenderingCore import vtkGlyph3DMapper

from lungscope.analysis import TimeQuantity
from lungscope.views import LungScene, add_scene_view, updates
from lungscope.views.lung_shape import LUNG_OPACITY
from lungscope.views.spheres import COLOR_ARRAY, DIRECTION_ARRAY, RADIUS_ARRAY


def small_tree() -> pv.UnstructuredGrid:
    """A trachea splitting into two airways, each ending in a terminal unit."""
    points = np.array([[0, 0, 0], [0, 0, -10], [5, 0, -15], [-5, 0, -16], [7, 0, -17], [-7, 0, -18]], dtype=float)
    cells = np.array([2, 0, 1, 2, 1, 2, 2, 1, 3, 2, 2, 4, 2, 3, 5])
    tree = pv.UnstructuredGrid(cells, np.full(5, pv.CellType.LINE, dtype=np.uint8), points)
    tree.cell_data["radius"] = [2.0, 1.5, 1.4, 0.0, 0.0]
    tree.cell_data["v0"] = [0.0, 0.0, 0.0, 1000.0, 1000.0]
    return tree


def tree_over_time() -> LungScene:
    """The small tree with a pressure at both ends of every element over three output times."""
    start = np.array([[600.0, 590, 590, 580, 580], [500, 495, 495, 490, 490], [400, 398, 397, 396, 395]])
    return LungScene(small_tree(), [0.1, 0.2, 0.3], [TimeQuantity("pressure (mean)", "pressure [Pa]", start, start - 5)])


@pytest.fixture
def page(monkeypatch, request):
    """A scene in its page, on a server whose protocols are set up as ``server.start()`` does.

    ``published`` holds (topic, data) of everything the server publishes to the browser.
    """
    monkeypatch.setattr(
        vtkWebPublishImageDelivery, "still_render",
        lambda self, options: {"stale": False, "image": b"jpeg", "mtime": 1, "size": [400, 300]},
    )
    scene = tree_over_time()
    published = []
    server = get_server(request.node.name, client_type="vue3")
    with SinglePageLayout(server) as layout, layout.content:
        add_scene_view(scene, lambda *_: None)
    monkeypatch.setattr(CoreServer, "server", server)
    root = CoreServer()  # runs the add_protocol_to_configure functions: trame-vtk's, then add_scene_view's
    for link in [*root.getLinkProtocols(), root]:
        link.init(lambda topic, data=None, *_, **__: published.append((topic, data)), lambda data: data, lambda: None)
    server.state.ready()
    server.controller.on_server_ready(**server.state.to_dict())
    server.state.flush()  # what the server set up at its start has gone out
    published.clear()
    return SimpleNamespace(
        scene=scene, server=server, root=root, published=published,
        key=f"{scene.plotter._id_name}Scene", window=scene.plotter.render_window,
    )


def changes(page) -> list[dict]:
    return [data for topic, data in page.published if topic == updates.DELTA_TOPIC]


def full_scene(page) -> dict:
    """The scene as trame-vtk describes it in full right now."""
    view = next(iter(get_viewer(page.scene.plotter).views))
    return view._helper.scene(page.window, new_state=True)


def actor_ids(scene_state: dict) -> set[str]:
    """Ids of the actors in a scene description (render window -> renderer -> actors)."""
    ids = set()
    for renderer in scene_state.get("dependencies", []):
        for item in renderer.get("dependencies", []):
            if item.get("type", "").endswith("Actor"):
                ids.add(item["id"])
    return ids


def described(scene_state: dict, vtk_object) -> dict | None:
    """The properties a scene description gives ``vtk_object``; None if it does not describe it."""
    wanted = reference_id(vtk_object)
    items = [scene_state]
    while items:
        item = items.pop()
        if item.get("id") == wanted:
            return item["properties"]
        items += item.get("dependencies", [])
    return None


def test_an_update_sends_the_changes_only(page):
    before = page.server.state[page.key]
    page.scene.show("pressure (mean)")
    page.scene.update_view()
    assert len(changes(page)) == 1  # the browser's view gets the changes
    assert page.server.state[page.key] is before  # but no full scene for every page
    assert page.key not in page.server.state._pending_update
    page.scene.paint(2)
    page.scene.update_view()
    assert len(changes(page)) == 2


def test_a_page_that_opens_gets_the_current_scene(page):
    page.scene.show("pressure (mean)")
    page.scene.update_view()
    page.scene.paint(1)
    page.scene.update_view()
    shown = actor_ids(changes(page)[-1])
    opened = page.root.get_server_state()["state"][page.key]  # trame.state.get, when a page opens
    assert actor_ids(opened) == shown == actor_ids(full_scene(page))
    assert opened == full_scene(page)  # the same description trame-vtk sends in full
    # and the pages open already do not get it pushed again
    assert page.key not in page.server.state._pending_update


def test_changes_after_a_page_opened_follow_on_from_its_scene(page):
    page.root.get_server_state()
    page.scene.paint(2)
    page.scene.update_view()
    after = changes(page)[-1]
    assert actor_ids(after) == actor_ids(full_scene(page))


def parts(actor) -> list:
    """An actor and what trame-vtk describes with it: its mapper, the mapper's lookup table, its property."""
    return [actor, actor.GetMapper(), actor.GetMapper().GetLookupTable(), actor.GetProperty()]


def test_a_part_shown_again_is_described_whole(page):
    # trame-vtk describes no mapper or property of a hidden actor, and otherwise only what changed
    # since it last described them; a page that opened while the lung was hidden makes the lung's
    # parts from this description, with vtk.js's defaults for all it is not told
    lung = page.scene.lung_actor
    page.scene.set_lung_visible(False)
    page.scene.update_view()
    page.scene.set_lung_visible(True)
    page.scene.update_view()
    shown = changes(page)[-1]
    assert described(shown, lung.GetProperty()).get("opacity") == LUNG_OPACITY
    full = full_scene(page)
    assert [described(shown, part) for part in parts(lung)] == [described(full, part) for part in parts(lung)]


def test_a_part_hidden_when_a_page_opened_is_described_whole_when_shown(page):
    units = page.scene.spheres.actor
    page.scene.set_units_visible(False)
    page.scene.update_view()
    opened = page.root.get_server_state()["state"][page.key]
    assert described(opened, units) is None  # the page that opens knows nothing of the units
    page.root.life_cycle_update("client_connected")
    page.scene.set_units_visible(True)
    page.scene.update_view()
    shown = changes(page)[-1]
    full = full_scene(page)
    assert [described(shown, part) for part in parts(units)] == [described(full, part) for part in parts(units)]


def item_of(scene_state: dict, vtk_object) -> dict | None:
    """The whole description a scene description gives ``vtk_object``; None if it does not describe it."""
    wanted = reference_id(vtk_object)
    items = [scene_state]
    while items:
        item = items.pop()
        if item.get("id") == wanted:
            return item
        items += item.get("dependencies", [])
    return None


def test_the_terminal_units_go_to_the_browser_as_a_glyph_mapper(page):
    # trame-vtk has no serializer of its own for it: the browser gets one point per unit with its
    # radius, direction and color, and the template sphere that vtk.js draws at each
    spheres = page.scene.spheres
    item = item_of(full_scene(page), spheres.mapper)
    assert item["type"] == "vtkGlyph3DMapper"
    points_id, glyph_id = f"{item['id']}-points", f"{item['id']}-glyph"
    assert item["calls"] == [["setInputData", [wrap_id(points_id), 0]], ["setInputData", [wrap_id(glyph_id), 1]]]
    properties = item["properties"]
    assert (properties["scaleArray"], properties["orientationArray"]) == (RADIUS_ARRAY, DIRECTION_ARRAY)
    assert (properties["scaleMode"], properties["scaleFactor"]) == (vtkGlyph3DMapper.SCALE_BY_MAGNITUDE, 1.0)
    assert properties["orient"] and properties["orientationMode"] == vtkGlyph3DMapper.DIRECTION
    assert properties["colorByArrayName"] == COLOR_ARRAY and properties["scalarVisibility"]
    assert properties["scalarMode"] == 3  # VTK_SCALAR_MODE_USE_POINT_FIELD_DATA
    assert properties["colorMode"] == 0  # VTK_COLOR_MODE_DEFAULT: unsigned chars are drawn as colors
    points, glyph = (next(data for data in item["dependencies"] if data["id"] == i) for i in (points_id, glyph_id))
    fields = {field["name"]: field for field in points["properties"]["fields"]}
    assert set(fields) == {RADIUS_ARRAY, DIRECTION_ARRAY, COLOR_ARRAY}
    assert fields[COLOR_ARRAY]["dataType"] == "Uint8Array" and fields[COLOR_ARRAY]["numberOfComponents"] == 3
    assert points["properties"]["points"]["size"] == 3 * spheres.elements.size
    template = spheres.glyph  # the sphere the browser draws at every unit, with its normals for smooth shading
    assert glyph["properties"]["points"]["size"] == 3 * template.GetNumberOfPoints()
    assert [field["name"] for field in glyph["properties"]["fields"]] == ["Normals"]


def serialize_window(window, new_state=True, context=None):
    context = context or SynchronizationContext()
    context.set_ignore_last_dependencies(new_state)
    try:
        return serialize(None, window, "1", context, 1)
    finally:
        context.set_ignore_last_dependencies(False)


def test_meshes_are_described_as_trame_vtk_describes_them(page, monkeypatch):
    page.scene.show("pressure (mean)")
    monkeypatch.setitem(registry.SERIALIZERS, "vtkPolyData", trame_vtk_data.polydata_serializer)
    theirs = serialize_window(page.window)
    monkeypatch.setitem(registry.SERIALIZERS, "vtkPolyData", updates.polydata_serializer)
    ours = serialize_window(page.window)
    assert ours == theirs


def test_unchanged_cells_are_not_hashed_again(page, monkeypatch):
    page.scene.show("pressure (mean)")
    hashed = []
    hash_data_array = trame_vtk_helpers.hash_data_array
    monkeypatch.setattr(trame_vtk_helpers, "hash_data_array", lambda array: hashed.append(array) or hash_data_array(array))
    monkeypatch.setitem(registry.SERIALIZERS, "vtkPolyData", updates.polydata_serializer)
    context = SynchronizationContext()
    serialize_window(page.window, context=context)
    assert hashed  # the first description hashes the arrays
    hashed.clear()
    serialize_window(page.window, new_state=False, context=context)
    assert hashed == []  # nothing changed: nothing is hashed again
    colors = page.scene.spheres.colors
    page.scene.paint(1)
    serialize_window(page.window, new_state=False, context=context)
    # only each painted part's new values: the terminal units keep their size (no expansion) and their color,
    # the lowest of the step's range at both steps
    np.testing.assert_array_equal(page.scene.spheres.colors, colors)
    assert len(hashed) == len(page.scene._painted)
    hashed.clear()
    page.scene.paint(2)
    serialize_window(page.window, new_state=False, context=context)
    assert not np.array_equal(page.scene.spheres.colors, colors)
    assert len(hashed) == len(page.scene._painted) + 1  # and the units' new colors


def test_trame_vtks_own_serializer_hashes_unchanged_cells_again(page, monkeypatch):
    # why updates registers its own: if this fails, trame-vtk caches the cells itself now
    page.scene.show("pressure (mean)")
    hashed = []
    hash_data_array = trame_vtk_helpers.hash_data_array
    monkeypatch.setattr(trame_vtk_helpers, "hash_data_array", lambda array: hashed.append(array) or hash_data_array(array))
    monkeypatch.setitem(registry.SERIALIZERS, "vtkPolyData", trame_vtk_data.polydata_serializer)
    context = SynchronizationContext()
    serialize_window(page.window, context=context)
    hashed.clear()
    serialize_window(page.window, new_state=False, context=context)
    assert hashed  # the same cells, exported into new arrays, hashed again


def test_cells_edited_in_place_are_exported_again():
    # an edit of the connectivity in place leaves the vtkCellArray's own MTime as it was
    mesh = pv.Sphere(theta_resolution=8, phi_resolution=8)
    polys = mesh.GetPolys()
    before = np.asarray(pv.convert_array(updates._legacy_cells(polys))).copy()
    connectivity = polys.GetConnectivityArray()
    edited = pv.convert_array(connectivity)
    edited[[0, 1]] = edited[[1, 0]]
    connectivity.Modified()
    after = np.asarray(pv.convert_array(updates._legacy_cells(polys)))
    assert not np.array_equal(after, before)
    assert after[1] == before[2] and after[2] == before[1]  # (n, id0, id1, ...): the first two ids swapped


def test_a_page_that_is_still_loading_gets_the_whole_scene_with_each_change(page):
    # a page asks for its state, then loads its scripts; its view subscribes to the changes only
    # when it mounts, right after the page reports client_connected
    page.root.get_server_state()
    before = page.server.state[page.key]
    page.scene.show("pressure (mean)")
    page.scene.update_view()
    assert len(changes(page)) == 1  # the pages open already get the changes
    loading = page.server.state[page.key]
    assert loading is not before  # and the loading page's state holds the scene as it is now
    assert loading == full_scene(page)
    page.server.state.flush()
    page.root.life_cycle_update("client_connected")  # trame.lifecycle.update: the page has mounted
    page.scene.paint(2)
    page.scene.update_view()
    assert len(changes(page)) == 2
    assert page.server.state[page.key] is loading  # from then on, the changes only


def test_a_page_that_never_mounts_stops_counting_as_loading(page, monkeypatch):
    page.root.get_server_state()
    monkeypatch.setattr(updates, "LOADING", 0.0)  # its time is up
    before = page.server.state[page.key]
    page.scene.paint(1)
    page.scene.update_view()
    assert page.server.state[page.key] is before
