"""Server images of the scene view in local and in server rendering, without a browser.

The page's server sets up its protocols as ``server.start()`` does, without a network. The
browser's requests are the protocols' RPCs, called as wslink calls them (the method of the
protocol's class), in the order of trame-vtk 2.11.17's client (``HiddenView``), and the view's
camera trigger. Every image the server renders is a call of
``vtkWebPublishImageDelivery.still_render``; most tests answer those calls without rendering
(``Encoder``), and one lets VTK render and encode them.
"""

import inspect
import time
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest
import pyvista as pv
from trame.app import get_server
from trame.ui.vuetify3 import SinglePageLayout
from trame_pyvista.ui import get_viewer
from trame_server.protocol import CoreServer
from trame_vtk.modules.vtk.protocols import (
    publish_image_delivery,
    vtkWebPublishImageDelivery,
)

from lungscope.views import LungScene, add_scene_view

CAMERA = {"position": [30.0, -40.0, 5.0], "focalPoint": [0.0, 0.0, -9.0], "viewUp": [0.0, 0.0, 1.0], "viewAngle": 25.0}
IMAGES = "viewport.image.push.subscription"  # the topic of the images the server publishes


def small_tree() -> pv.UnstructuredGrid:
    """A trachea splitting into two airways, each ending in a terminal unit."""
    points = np.array([[0, 0, 0], [0, 0, -10], [5, 0, -15], [-5, 0, -16], [7, 0, -17], [-7, 0, -18]], dtype=float)
    cells = np.array([2, 0, 1, 2, 1, 2, 2, 1, 3, 2, 2, 4, 2, 3, 5])
    tree = pv.UnstructuredGrid(cells, np.full(5, pv.CellType.LINE, dtype=np.uint8), points)
    tree.cell_data["radius"] = [2.0, 1.5, 1.4, 0.0, 0.0]
    tree.cell_data["v0"] = [0.0, 0.0, 0.0, 1000.0, 1000.0]
    return tree


def jpeg(width: int, height: int) -> bytes:
    """The start of a JPEG image of that size: the start marker and the frame header with its size."""
    return b"\xff\xd8\xff\xc0\x00\x11\x08" + height.to_bytes(2, "big") + width.to_bytes(2, "big") + bytes(10)


def renderers(window) -> list:
    collection = window.GetRenderers()
    return [collection.GetItemAsObject(k) for k in range(collection.GetNumberOfItems())]


def props(window) -> list:
    """Every prop of the window's renderers."""
    found = []
    for renderer in renderers(window):
        collection = renderer.GetViewProps()
        found += [collection.GetItemAsObject(k) for k in range(collection.GetNumberOfItems())]
    return found


def scene_shown(window) -> bool:
    return any(prop.GetVisibility() for prop in props(window))


class Render(NamedTuple):
    """One still_render call: the view, the size asked for, and whether any prop of its window was shown."""

    view: str
    size: list
    drawn: bool


class Encoder:
    """still_render answered without rendering: each call is a render at the size asked for (``renders``).

    By default its JPEG is ready at once. While ``behind``, as VTK's encoder threads are right after
    every render but a view's first (vtkWebApplication waits for that one), the reply is stale and
    carries the image of the render before if no reply carried that one yet, else none. ``cached``
    answers as vtkWebApplication's cache does a request that did not invalidate it (trame-vtk's
    second try for a stale image): no render, the image of the view's last one, not stale. While
    ``wrong``, every image is a pixel wider than the size asked for.
    """

    def __init__(self):
        self.renders: list[Render] = []
        self.behind = self.cached = self.wrong = False
        self.error = None  # raised by every call while set
        self.last = {}  # view -> the image of its last render
        self.unsent = {}  # view -> the image of its last render, while no reply carried it

    def still_render(self, images, options) -> dict:
        view, size = str(options["view"]), list(options["size"])
        self.renders.append(Render(view, size, scene_shown(images.get_view(view))))
        if self.error is not None:
            raise self.error
        if self.cached:
            stale, image = False, self.last.get(view)
            self.unsent.pop(view, None)
        else:
            stale = self.behind and view in self.last
            drawn = jpeg(size[0] + self.wrong, size[1])
            image = self.unsent.pop(view, None) if stale else drawn
            self.last[view] = drawn
            if stale:
                self.unsent[view] = self.last[view]
        return {"stale": stale, "image": image, "mtime": len(self.renders), "size": size}


@pytest.fixture
def images(monkeypatch) -> Encoder:
    """The images the server renders, answered without rendering (see Encoder)."""
    encoder = Encoder()
    monkeypatch.setattr(vtkWebPublishImageDelivery, "still_render", lambda self, options: encoder.still_render(self, options))
    return encoder


def scene_page(server, scene):
    """The scene's view in a page of ``server``; the page."""
    with SinglePageLayout(server) as layout, layout.content:
        add_scene_view(scene, lambda *_: None)
    return layout


def serve(monkeypatch, name: str) -> SimpleNamespace:
    """A scene in its page, on a server whose protocols are set up as ``server.start()`` does.

    ``rpc`` calls an RPC as wslink does, through the method of the protocol's class, and notes the
    page (``client``) whose request it is where wslink notes it (``server._server``). ``renders``
    counts every render of the scene's window, ``published`` holds what the server publishes
    (topic, data). A stale image is tried again only when a test says so (``stale_again``).
    """
    monkeypatch.setattr(publish_image_delivery, "schedule_callback", lambda *_, **__: None)
    scene = LungScene(small_tree())
    renders, published, methods = [], [], {}
    scene.plotter.render_window.AddObserver("RenderEvent", lambda *_: renders.append(1))
    server = get_server(name, client_type="vue3")
    layout = scene_page(server, scene)
    monkeypatch.setattr(CoreServer, "server", server)
    root = CoreServer()  # runs the add_protocol_to_configure functions: trame-vtk's, then add_scene_view's
    for link in [*root.getLinkProtocols(), root]:
        link.init(lambda topic, data=None, *_, **__: published.append((topic, data)), lambda data: data, lambda: None)
        for _, method in inspect.getmembers(type(link), inspect.isfunction):  # as wslink's WslinkHandler does
            if "_wslinkuris" in method.__dict__:
                methods[method.__dict__["_wslinkuris"][0]["uri"]] = (link, method)
    server.state.ready()
    server.controller.on_server_ready(**server.state.to_dict())
    server._server = SimpleNamespace(last_active_client_id=None)  # wslink's web app, as trame keeps it

    def rpc(uri: str, *args, client=None):
        server._server.last_active_client_id = client  # as wslink notes it right before every RPC
        link, method = methods[uri]
        return method(link, *args)

    return SimpleNamespace(
        scene=scene,
        server=server,
        layout=layout,
        rpc=rpc,
        image=next(link for link in root.getLinkProtocols() if isinstance(link, vtkWebPublishImageDelivery)),
        view=str(server.state[f"{scene.plotter._id_name}Id"]),
        mode=get_viewer(scene.plotter).SERVER_RENDERING,
        renders=renders,
        published=published,
    )


@pytest.fixture
def page(monkeypatch, request, images):
    """A scene in its page (see serve), whose images are answered without rendering."""
    return serve(monkeypatch, request.node.name)


class HiddenView:
    """A page's hidden ``vtk-remote-view``, sending what trame-vtk 2.11.17's client sends (trame-vtk.js).

    Its view stream sends a size only when it changed (``ViewStream.setSize``), and asks for an image
    with its size (``ViewStream.render``).
    """

    pages = 0

    def __init__(self, page, view=None):
        self.page = page
        self.view = view or page.view
        self.size = [-1, -1]
        HiddenView.pages += 1
        self.client = f"page {HiddenView.pages}"  # wslink's id of the page's connection

    def rpc(self, uri: str, *args):
        return self.page.rpc(uri, *args, client=self.client)

    def set_size(self, width, height) -> None:
        if [width, height] != self.size:
            self.size = [width, height]
            self.rpc("viewport.image.push.original.size", self.view, width, height)

    def quality(self, quality, ratio) -> None:
        self.rpc("viewport.image.push.quality", self.view, quality, ratio)

    def render(self) -> None:
        self.rpc("viewport.image.push", {"view": self.view, "size": self.size})

    def mount_steps(self, width, height) -> list:
        """What the view sends from its setup to the image it then waits for, of width x height: one request a step."""
        return [
            lambda: self.rpc("viewport.image.push.observer.add", self.view),  # setup: createViewStream registers the view
            lambda: self.set_size(400, 400),  # and gives its view stream 400 x 400
            lambda: self.quality(5, 0.1),  # setQuality(viewId, 5, 0.1)
            lambda: self.set_size(300, 300),  # the remote view's setViewStream: the size of its canvas view,
            lambda: self.rpc("viewport.image.push.invalidate.cache", self.view),
            self.render,
            lambda: self.set_size(width, height),  # onMounted: setContainer and its resize(): the container's size,
            self.render,  # and an image; measured again (rounded) after a tick, the size is the same
            lambda: self.quality(100, 1),  # endInteraction(): the still quality and ratio,
            self.render,  # and an image; the view waits for one of exactly width x height
        ]

    def mount(self, width, height, meanwhile=None, ask=True) -> None:
        """All of ``mount_steps``. ``meanwhile`` runs once the view has sent its container's size;
        without ``ask``, the view's last request (the image after its still quality) has not arrived yet.
        """
        steps = self.mount_steps(width, height)
        for step in steps[:8]:
            step()
        if meanwhile is not None:
            meanwhile()
        steps[8]()
        if ask:
            steps[9]()

    def resize(self, width, height) -> None:
        """Its container's ResizeObserver, once the view is connected."""
        self.set_size(width, height)
        self.render()

    def show(self, width, height) -> None:
        """Its ``visible`` watch, when server rendering shows it: its size plus 2, then the container's."""
        self.set_size(self.size[0] + 2, self.size[1] + 2)
        self.resize(width, height)


def sent(page, view=None) -> list[dict]:
    """The images the server published for the view, in order."""
    view = view or page.view
    return [data for topic, data in page.published if topic == IMAGES and str(data["id"]) == view]


def fits(reply: dict, size) -> bool:
    """Whether a view that waits for an image of ``size`` takes the published one: both it and the reply have that size."""
    return list(reply["size"]) == list(size) and reply["image"] == jpeg(*size)


def topics(page) -> list[str]:
    return [topic for topic, _ in page.published]


def move_camera(page) -> None:
    """The browser's camera at the end of a rotation (EndAnimation) or after a camera reset."""
    page.server.controller.trigger_fn(f"{page.scene.plotter._id_name}Camera")(CAMERA)


def stale_again(page) -> None:
    """trame-vtk's second try for an image of the view that was stale, 0.5 s after it."""
    page.image.stale_handler_count[page.view] = 1
    page.image.last_stale_time[page.view] = time.time() - 1.0
    page.image.render_stale_image(page.view)


def send(state, **changes) -> None:
    """Apply a change as it comes from the browser."""
    state.update(changes)
    state.flush()


def test_a_page_opening_in_local_rendering_gets_one_empty_image_of_its_size(page, images):
    # the view's mode is the toggle in the view's menu: the state key the images go by
    assert f":mode=\"{page.mode} ? 'remote' : 'local'\"" in page.layout.html
    assert page.server.state[page.mode] is False
    HiddenView(page).mount(749, 672)
    # the start-up requests cost nothing; the still quality's request gets the image the view waits
    # for, with every renderer off
    assert images.renders == [Render(page.view, [749, 672], drawn=False)]
    assert [fits(reply, [749, 672]) for reply in sent(page)] == [True]
    assert page.renders == []  # and nothing else renders the window


def test_updates_and_the_camera_while_a_page_opens_pay_nothing(page, images):
    def meanwhile():  # after the size the view measured, before its still quality
        page.scene.update_view()
        move_camera(page)
        assert images.renders == []

    HiddenView(page).mount(749, 672, meanwhile)
    assert images.renders == [Render(page.view, [749, 672], drawn=False)]
    assert fits(sent(page)[-1], [749, 672])
    np.testing.assert_allclose(page.scene.plotter.camera.position, CAMERA["position"])  # the server camera follows


def test_after_page_open_updates_cameras_and_resizes_render_nothing(page, images):
    view = HiddenView(page)
    view.mount(749, 672)
    assert len(images.renders) == 1  # the image the view waited for
    page.published.clear()
    page.scene.update_view()
    assert "trame.vtk.delta" in topics(page)  # the geometry still goes to the browser
    move_camera(page)
    stale_again(page)
    view.resize(749, 656)  # the container's ResizeObserver, once the view is connected
    page.scene.update_view()
    move_camera(page)
    view.resize(1200, 800)
    assert len(images.renders) == 1
    assert sent(page) == []
    np.testing.assert_allclose(page.scene.plotter.camera.position, CAMERA["position"])


def test_a_second_page_opening_gets_its_image_too(page, images):
    HiddenView(page).mount(749, 672)
    HiddenView(page).mount(600, 400)  # another page, of another size, while the first one is open
    assert images.renders == [Render(page.view, [749, 672], False), Render(page.view, [600, 400], False)]
    assert fits(sent(page)[-1], [600, 400])
    page.scene.update_view()
    assert len(images.renders) == 2


def test_a_stale_reply_leaves_the_image_owed_until_the_second_try(page, images):
    HiddenView(page).mount(749, 672)  # vtkWebApplication waits for a view's first image
    images.behind = True  # from now on a render's JPEG is ready only after its reply
    other = HiddenView(page)
    other.mount(600, 400)  # a second page
    # the reply was stale and carried no image (the first page's went out already): the view waits
    assert images.renders[1:] == [Render(page.view, [600, 400], False)]
    assert len(sent(page)) == 1
    images.cached = True
    stale_again(page)  # trame-vtk's second try for the stale image, 0.5 s later, from the cache
    images.cached = False
    assert images.renders[2:] == [Render(page.view, [600, 400], False)]
    assert fits(sent(page)[-1], [600, 400])  # paid
    stale_again(page)
    page.scene.update_view()
    move_camera(page)
    assert len(images.renders) == 3


def test_an_older_image_sent_late_leaves_the_image_owed_until_the_view_asks_again(page, images):
    view = HiddenView(page)
    view.mount(749, 672)
    images.behind = True
    send(page.server.state, **{page.mode: True})  # server rendering, its images a render late
    view.show(749, 656)
    send(page.server.state, **{page.mode: False})
    other = HiddenView(page)
    other.mount(600, 400)  # a page opens: its reply carries the last image of server rendering
    assert images.renders[3:] == [Render(page.view, [600, 400], False)]
    assert list(sent(page)[-1]["size"]) == [600, 400] and not fits(sent(page)[-1], [600, 400])
    other.render()  # so the view asks again
    assert images.renders[4:] == [Render(page.view, [600, 400], False)]
    assert fits(sent(page)[-1], [600, 400])  # the image of the render before is one of its size: paid
    stale_again(page)
    page.scene.update_view()
    move_camera(page)
    assert len(images.renders) == 5


def test_an_image_of_an_earlier_size_from_the_cache_does_not_pay(page, images):
    # Two pages open at once: trame-vtk tries a stale image of the first page again between the
    # second page's still quality and its image request. vtkWebApplication answers that request
    # (it did not invalidate the cache) with the image of its last render: not stale, but of the
    # first page's size.
    HiddenView(page).mount(749, 672)
    other = HiddenView(page)
    other.mount(600, 400, ask=False)
    images.cached = True
    stale_again(page)
    images.cached = False
    assert images.renders[1:] == [Render(page.view, [600, 400], False)]
    assert not fits(sent(page)[-1], [600, 400])  # still owed
    other.render()  # the second page's image request
    assert images.renders[2:] == [Render(page.view, [600, 400], False)]
    assert fits(sent(page)[-1], [600, 400])


def test_the_scene_is_shown_again_after_a_failed_image(page, images):
    window = page.scene.plotter.render_window
    before = [prop.GetVisibility() for prop in props(window)]
    images.error = RuntimeError("no image")
    with pytest.raises(RuntimeError, match="no image"):
        HiddenView(page).mount(749, 672)
    assert images.renders == [Render(page.view, [749, 672], False)]
    assert [prop.GetVisibility() for prop in props(window)] == before
    assert page.image.tracking_views[page.view]["originalSize"] == [749, 672]  # the browser's size, back


def test_another_pages_size_before_an_image_went_out_does_not_take_it_back(page, images):
    first = HiddenView(page)
    first.mount(1201, 801)  # page A is open
    images.behind = True  # from now on a render's JPEG is ready only after its reply
    second = HiddenView(page)
    second.mount(749, 673)  # page B reloads: the reply to its image is stale and carries none
    assert images.renders[1:] == [Render(page.view, [749, 673], False)]
    assert not fits(sent(page)[-1], [749, 673])
    first.set_size(1180, 790)  # within the 0.5 s, page A's container changes size
    images.cached = True
    stale_again(page)  # trame-vtk's second try for the stale image, from the cache
    images.cached = False
    assert images.renders[2:] == [Render(page.view, [749, 673], False)]  # at page B's size still
    assert fits(sent(page)[-1], [749, 673])  # paid
    first.render()
    page.scene.update_view()
    move_camera(page)
    stale_again(page)
    assert len(images.renders) == 3
    assert page.image.tracking_views[page.view]["originalSize"] == [1180, 790]  # page A's size, kept


def test_another_pages_setup_between_a_still_quality_and_its_request_does_not_take_it_back(page, images):
    HiddenView(page).mount(1201, 801)  # a page is open
    first = HiddenView(page)
    first.mount(749, 672, ask=False)  # page A has sent its still quality; its image request is on its way
    second = HiddenView(page)
    second.set_size(400, 400)  # page B's setup lands in between: its image stream's size
    second.quality(5, 0.1)  # and its setup quality
    first.render()  # page A's image request
    assert images.renders[1:] == [Render(page.view, [749, 672], False)]
    assert fits(sent(page)[-1], [749, 672])
    second.set_size(300, 300)  # page B goes on with its setup
    second.rpc("viewport.image.push.invalidate.cache", page.view)
    second.render()
    second.set_size(600, 400)
    second.render()
    second.quality(100, 1)
    second.render()
    assert images.renders[1:] == [Render(page.view, [749, 672], False), Render(page.view, [600, 400], False)]
    assert fits(sent(page)[-1], [600, 400])


def test_two_pages_whose_requests_run_in_turns_both_get_their_image(page, images):
    # wslink may run two pages' requests in turns (one waits for the other's reply to go out)
    first, second = HiddenView(page), HiddenView(page)
    for one, other in zip(first.mount_steps(749, 672), second.mount_steps(600, 400), strict=True):
        one()
        other()
    assert [render.size for render in images.renders] == [[749, 672], [600, 400]]
    assert [fits(reply, [749, 672]) for reply in sent(page)] == [True, False]
    assert fits(sent(page)[-1], [600, 400])
    page.scene.update_view()
    assert len(images.renders) == 2


def test_an_unrounded_size_is_owed_as_trame_vtk_rounds_it(page, images):
    view = HiddenView(page)
    view.mount(749, 673)
    send(page.server.state, **{page.mode: True})  # server rendering
    view.show(749.4, 672.6)  # its ResizeObserver sends the container's size unrounded
    view.quality(100, 1)  # an interaction's end: its still quality
    view.render()
    assert fits(sent(page)[-1], [749, 673])  # trame-vtk renders int(size * ratio + 0.5): what was owed
    count = len(images.renders)
    send(page.server.state, **{page.mode: False})  # back to local rendering: nothing is left owed
    page.scene.update_view()
    move_camera(page)
    assert len(images.renders) == count


def test_a_size_the_server_cannot_render_is_not_owed(page, images):
    HiddenView(page).mount(10, 10)  # a container of 10 px: still_render does not size the window to it
    page.scene.update_view()
    move_camera(page)
    assert images.renders == []


def test_an_image_that_never_comes_out_whole_is_dropped(page, images):
    images.wrong = True  # every image comes out a pixel too wide: never the size owed
    HiddenView(page).mount(749, 672)
    for _ in range(10):
        page.scene.update_view()
    assert len(images.renders) == 6  # MAX_TRIES pushes, then no more
    images.wrong = False
    page.scene.update_view()
    assert len(images.renders) == 6


def test_switching_to_server_rendering_draws_images_of_the_size_shown(page, images):
    view = HiddenView(page)
    view.mount(749, 672)  # measured while hidden
    send(page.server.state, **{page.mode: True})  # the view's menu switches to server rendering
    view.show(749, 656)  # shown, the view sends its new size and asks for an image
    page.scene.update_view()
    move_camera(page)
    assert images.renders == [
        Render(page.view, [749, 672], False),  # the empty image at page open
        Render(page.view, [749, 672], True),  # the switch: one image at once, of the size known then
        *[Render(page.view, [749, 656], True)] * 3,  # the view's request, the update, the camera
    ]
    assert fits(sent(page)[-1], [749, 656])
    send(page.server.state, **{page.mode: False})  # and back to local rendering: no images
    page.scene.update_view()
    move_camera(page)
    view.resize(749, 672)
    assert len(images.renders) == 5


def test_server_rendering_gets_its_images_as_before(page, images):
    HiddenView(page).mount(749, 672)
    send(page.server.state, **{page.mode: True})
    assert images.renders[1:] == [Render(page.view, [749, 672], True)]  # one image at once
    page.scene.update_view()
    move_camera(page)
    stale_again(page)
    assert page.rpc("viewport.image.push.observer.add", page.view)["success"]  # the view registers again
    assert images.renders[1:] == [Render(page.view, [749, 672], True)] * 5

    send(page.server.state, **{page.mode: False})  # and back to local rendering: no images
    page.scene.update_view()
    move_camera(page)
    assert len(images.renders) == 6


def test_each_view_goes_by_its_own_mode(page, images):
    # a second scene on the same server, added after the server set its protocols up
    other = LungScene(small_tree())
    scene_page(page.server, other)
    viewer = get_viewer(other.plotter)
    view = str(page.server.state[f"{other.plotter._id_name}Id"])
    HiddenView(page).mount(749, 672)
    HiddenView(page, view).mount(600, 400)
    assert images.renders == [Render(page.view, [749, 672], False), Render(view, [600, 400], False)]
    send(page.server.state, **{viewer.SERVER_RENDERING: True})
    assert images.renders[2:] == [Render(view, [600, 400], True)]
    page.rpc("viewport.image.push", {"view": page.view})  # the first view still renders in the browser
    page.rpc("viewport.image.push", {"view": view})
    assert images.renders[2:] == [Render(view, [600, 400], True)] * 2


def decoded(data: bytes, folder) -> np.ndarray:
    """The pixels of a JPEG image: rows, columns, channels."""
    path = folder / "image.jpg"
    path.write_bytes(data)
    image = pv.read(path)
    width, height, _ = image.dimensions
    return np.asarray(image.active_scalars).reshape(height, width, -1)


def test_vtk_renders_the_empty_images_in_the_scenes_background(monkeypatch, request, tmp_path):
    page = serve(monkeypatch, request.node.name)  # still_render as trame-vtk has it: VTK renders and encodes
    window = page.scene.plotter.render_window
    shown = [prop.GetVisibility() for prop in props(window)]
    assert any(shown)
    rendered = []  # for every render of the window: whether any prop was shown
    renderers(window)[0].AddObserver("StartEvent", lambda *_: rendered.append(scene_shown(window)))

    def last_sent(size) -> bool:  # whether the last image went out at that size, the image and the reply alike
        reply = sent(page)[-1]
        return list(reply["size"]) == size and decoded(reply["image"], tmp_path).shape[1::-1] == tuple(size)

    HiddenView(page).mount(749, 672)
    (reply,) = sent(page)
    assert last_sent([749, 672])  # the size the view waits for
    pixels = decoded(reply["image"], tmp_path)
    colors = np.unique(pixels.reshape(-1, pixels.shape[-1])[:, :3], axis=0)
    assert len(colors) == 1  # one color: nothing of the scene,
    np.testing.assert_allclose(colors[0], [0xFC, 0xFC, 0xFB], atol=3)  # its background (scene.BACKGROUND), not black
    # a second page: VTK's encoder is behind now, and its image may go out with trame-vtk's second try
    HiddenView(page).mount(600, 400)
    for _ in range(40):
        if last_sent([600, 400]):
            break
        time.sleep(0.05)
        stale_again(page)
    assert last_sent([600, 400])
    count = len(sent(page))
    page.scene.update_view()
    move_camera(page)
    stale_again(page)
    assert len(sent(page)) == count  # paid: no more images
    assert [prop.GetVisibility() for prop in props(window)] == shown  # each prop as it was
    assert rendered and not any(rendered)  # each empty image: the window rendered with nothing shown
    send(page.server.state, **{page.mode: True})  # in server rendering, the scene is drawn
    assert rendered[-1]
