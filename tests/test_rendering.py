"""Server images of the scene view in local and in server rendering, without a browser.

The page's server sets up its protocols as ``server.start()`` does, without a network, and the
browser's requests are the protocols' methods and the view's camera trigger, called directly.
Every image the server renders is a call of ``vtkWebPublishImageDelivery.still_render``; the
tests count those calls and answer them without rendering.
"""

import time
from types import SimpleNamespace

import numpy as np
import pytest
import pyvista as pv
from trame.app import get_server
from trame.ui.vuetify3 import SinglePageLayout
from trame_pyvista.ui import get_viewer
from trame_server.protocol import CoreServer
from trame_vtk.modules.vtk.protocols import vtkWebPublishImageDelivery

from lungscope.views import LungScene, add_scene_view

CAMERA = {"position": [30.0, -40.0, 5.0], "focalPoint": [0.0, 0.0, -9.0], "viewUp": [0.0, 0.0, 1.0], "viewAngle": 25.0}


def small_tree() -> pv.UnstructuredGrid:
    """A trachea splitting into two airways, each ending in a terminal unit."""
    points = np.array([[0, 0, 0], [0, 0, -10], [5, 0, -15], [-5, 0, -16], [7, 0, -17], [-7, 0, -18]], dtype=float)
    cells = np.array([2, 0, 1, 2, 1, 2, 2, 1, 3, 2, 2, 4, 2, 3, 5])
    tree = pv.UnstructuredGrid(cells, np.full(5, pv.CellType.LINE, dtype=np.uint8), points)
    tree.cell_data["radius"] = [2.0, 1.5, 1.4, 0.0, 0.0]
    tree.cell_data["v0"] = [0.0, 0.0, 0.0, 1000.0, 1000.0]
    return tree


@pytest.fixture
def images(monkeypatch) -> list[str]:
    """The images the server renders: the view id of each still_render call."""
    rendered = []

    def still_render(self, options):
        rendered.append(str(options["view"]))
        return {"stale": False, "image": b"jpeg", "mtime": len(rendered), "size": options.get("size", [400, 300])}

    monkeypatch.setattr(vtkWebPublishImageDelivery, "still_render", still_render)
    return rendered


def scene_page(server, scene):
    """The scene's view in a page of ``server``; the page."""
    with SinglePageLayout(server) as layout, layout.content:
        add_scene_view(scene, lambda *_: None)
    return layout


@pytest.fixture
def page(monkeypatch, request, images):
    """A scene in its page, on a server whose protocols are set up as ``server.start()`` does.

    Also counts every render of the scene's window (``renders``) and the topics the server
    publishes to the browser (``published``).
    """
    scene = LungScene(small_tree())
    renders, published = [], []
    scene.plotter.render_window.AddObserver("RenderEvent", lambda *_: renders.append(1))
    server = get_server(request.node.name, client_type="vue3")
    layout = scene_page(server, scene)
    monkeypatch.setattr(CoreServer, "server", server)
    root = CoreServer()  # runs the add_protocol_to_configure functions: trame-vtk's, then add_scene_view's
    for link in [*root.getLinkProtocols(), root]:
        link.init(lambda topic, *_, **__: published.append(topic), lambda data: data, lambda: None)
    server.state.ready()
    server.controller.on_server_ready(**server.state.to_dict())
    image = next(link for link in root.getLinkProtocols() if isinstance(link, vtkWebPublishImageDelivery))
    return SimpleNamespace(
        scene=scene,
        server=server,
        layout=layout,
        image=image,
        view=str(server.state[f"{scene.plotter._id_name}Id"]),
        mode=get_viewer(scene.plotter).SERVER_RENDERING,
        renders=renders,
        published=published,
    )


def open_page(page, view=None) -> None:
    """What the hidden remote view asks for when the page opens: register, size, invalidate, render."""
    view = view or page.view
    assert page.image.add_render_observer(view)["success"]
    page.image.set_view_size(view, 400, 300)
    page.image.invalidate_cache(view)  # its UpdateEvent asks for an image too
    page.image.image_push({"view": view})


def move_camera(page) -> None:
    """The browser's camera at the end of a rotation (EndAnimation) or after a camera reset."""
    page.server.controller.trigger_fn(f"{page.scene.plotter._id_name}Camera")(CAMERA)


def stale_again(page) -> None:
    """The second try for an image that was stale, 0.5 s after it."""
    page.image.stale_handler_count[page.view] = 1
    page.image.last_stale_time[page.view] = time.time() - 1.0
    page.image.render_stale_image(page.view)


def send(state, **changes) -> None:
    """Apply a change as it comes from the browser."""
    state.update(changes)
    state.flush()


def test_the_server_renders_no_image_in_local_rendering(page, images):
    # the view's mode is the toggle in the view's menu: the state key the images go by
    assert f":mode=\"{page.mode} ? 'remote' : 'local'\"" in page.layout.html
    assert page.server.state[page.mode] is False
    open_page(page)
    page.published.clear()
    page.scene.update_view()
    assert "trame.vtk.delta" in page.published  # the geometry still goes to the browser
    move_camera(page)
    stale_again(page)
    assert images == []
    assert page.renders == []  # and nothing else renders the window
    np.testing.assert_allclose(page.scene.plotter.camera.position, CAMERA["position"])  # the server camera follows


def test_server_rendering_gets_its_images_as_before(page, images):
    open_page(page)
    send(page.server.state, **{page.mode: True})  # the view's menu switches to server rendering
    assert images == [page.view]  # one image at once
    page.scene.update_view()
    move_camera(page)
    stale_again(page)
    assert page.image.add_render_observer(page.view)["success"]  # the view registers again
    assert images == [page.view] * 5

    send(page.server.state, **{page.mode: False})  # and back to local rendering: no images
    page.scene.update_view()
    move_camera(page)
    assert images == [page.view] * 5


def test_each_view_goes_by_its_own_mode(page, images):
    # a second scene on the same server, added after the server set its protocols up
    other = LungScene(small_tree())
    scene_page(page.server, other)
    viewer = get_viewer(other.plotter)
    view = str(page.server.state[f"{other.plotter._id_name}Id"])
    open_page(page)
    open_page(page, view)
    assert images == []
    send(page.server.state, **{viewer.SERVER_RENDERING: True})
    assert images == [view]
    page.image.image_push({"view": page.view})  # the first view still renders in the browser
    page.image.image_push({"view": view})
    assert images == [view, view]
