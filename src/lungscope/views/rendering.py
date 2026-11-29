"""Server images of the scene view: of the scene only in server rendering, empty ones otherwise.

The scene is rendered in the browser (local rendering, the start mode of ``add_scene_view``).
Yet trame-vtk 2.11's ``vtk-remote-local-view`` always mounts a hidden ``vtk-remote-view`` beside
the browser's view, and the server renders a full image of the scene for it whenever it is
asked: when that view registers its image observer at page open
(``viewport.image.push.observer.add``) and runs its start-up requests, on every ``update`` of the
view (each "Color by", time step and switch), on every camera change the browser reports (the
``{namespace}Camera`` trigger at the end of a rotation and on a camera reset), and again for an
image that was stale. Nobody sees these images in local rendering, yet each costs a render on
the server's CPU renderer: 11 of them, about 8 s, while a page with 1 M triangles opened.

All of them go through one method of trame-vtk's image delivery protocol,
``vtkWebPublishImageDelivery.push_render(view_id, ...)``. ``images_only_in_server_rendering``
wraps that method on the server's protocol object, not on the class, so that other views, and
this view in server rendering, get their images as before. The rendering mode is the state key
``SERVER_RENDERING`` of trame-pyvista's viewer: the view's ``mode`` is bound to it
(``trame_pyvista.ui.vuetify3.Viewer.ui``) and the view's menu toggles it; trame-vtk's own
``{namespace}Mode`` key is not bound for this view.

The hidden view cannot do without images altogether, though. When it mounts (trame-vtk 2.11.17's
client, ``trame-vtk.js``), it sends the size of its container
(``viewport.image.push.original.size``), then its still quality and ratio
(``viewport.image.push.quality``, in ``endInteraction()``) and asks for an image
(``viewport.image.push``). It then waits for an image of exactly that size times the ratio,
asking for a new one on every other image, and only once that image came does it count as
connected and follow its container's size. When ``push_render`` did nothing at all in local
rendering, that image never came: switching to server rendering left the view blank, and as its
container then had another size than at page open, every image had the wrong size and the
waiting view asked for the next one at once, so the server rendered in an endless loop.

So in local rendering the view owes the browser an image after a new size, and the server pays
it with nothing drawn:

- Each size the browser sends (``set_view_size``) arms an owed image, anew if one was due, and
  the next quality it sends (``set_view_quality``) makes the image due. At page open the view
  sends its image stream's size 400 x 400, quality 5 at ratio 0.1, its canvas's size 300 x 300
  with an invalidation and an image request, and its container's size with another request: the
  image becomes due only with the still quality of ``endInteraction()``, at the ratio the browser
  checks, and nothing before it pays, nor does an update or camera change meanwhile.
- While an image is due, ``push_render`` is trame-vtk's own, with every renderer of the plotter's
  window switched off (vtkViewport's Draw; vtkRenderer::Render then returns at once): the window
  takes the owed size, and its image goes out at that size, empty or with what the window held.
- The image is paid once one of the owed size went out. VTK encodes the JPEGs in threads, so the
  reply to a render is mostly ``stale``: it carries the image encoded before, often of another
  size, or none. trame-vtk tries a stale image again 0.5 s later, answered from
  vtkWebApplication's cache with the image of the last render, which may be older than the
  window's size. Until an image of the owed size went out, these second tries and the browser's
  new requests pay too. The image's size is read from its JPEG header: the browser compares the
  size of the image with the size the reply reports.
- Otherwise ``push_render`` does nothing in local rendering: no render, readback or JPEG.
  Registering the image observer and asking for an image owe nothing. A new size of the
  connected view (its container's ResizeObserver) arms an image that only a new quality would
  make due, which the browser sends only after an interaction with the hidden view itself: the
  resizes stay free, and the connected view does not wait for an image.

wslink and trame-server call the RPC methods through the protocol's class, so the browser's sizes
and qualities are seen where those methods write them: in the view's record in
``tracking_views``. Switching to server rendering pushes one image at once, after invalidating the
cache, so that the empty image is not sent again; the remote view gets one in whichever order the
browser's requests arrive, and switching back stops the images again.

The camera trigger still moves the server's camera to the browser's (before it asks for the image
that is skipped now), and the geometry goes to the browser as before.
"""

from contextlib import contextmanager, nullcontext

import pyvista as pv
from trame_pyvista.ui import get_viewer
from trame_vtk.modules.vtk.protocols import vtkWebPublishImageDelivery

ARMED, DUE = "armed", "due"  # an owed image: after a size of the browser's, and after a quality following it


def images_only_in_server_rendering(plotter: pv.Plotter, server) -> None:
    """Let the server render images of ``plotter``'s scene only in server rendering (see above).

    In local rendering the hidden server-rendered view gets the empty images it waits for. Call it
    once, after ``plotter_ui`` has put the view on ``server``'s page. The image delivery protocol
    exists once the server starts; until then the function waits for it.
    """
    viewer = get_viewer(plotter)
    mode = viewer.SERVER_RENDERING
    window = plotter.render_window

    def server_rendering() -> bool:
        return bool(server.state[mode])

    def configure(protocol) -> None:
        for link in protocol.getLinkProtocols():
            if isinstance(link, vtkWebPublishImageDelivery):
                # the protocol's own id of the view, the one push_render gets
                _owe_images(link, str(link.get_global_id(window)), window, server_rendering)

    if server.protocol is None:
        server.add_protocol_to_configure(configure)  # called after trame-vtk's own, which plotter_ui added
    else:
        configure(server.protocol)

    @server.state.change(mode)
    def push_one_image(**state) -> None:
        if state.get(mode):
            viewer.update_image()


def _owe_images(images: vtkWebPublishImageDelivery, view_id: str, window, server_rendering) -> None:
    """Make ``images`` render images of ``view_id`` in local rendering only to pay an owed one."""
    push_render = images.push_render  # trame-vtk's, or one that owes images of another view already
    still_render = images.still_render
    fitting = []  # for the push in progress: whether the image of its reply has the size the reply reports

    def push_render_owed(v_id, *args, **kwargs):
        if str(v_id) != view_id:
            return push_render(v_id, *args, **kwargs)
        record = _record(images, v_id)
        local = not server_rendering()
        if local and (record is None or record.owed != DUE):
            return None
        fitting.clear()
        with _pushing(record), (_nothing_drawn(window) if local else nullcontext()):
            pushed = push_render(v_id, *args, **kwargs)
        if record is not None and record.owed == DUE and any(fitting):
            record.owed = None  # paid
        return pushed

    def still_render_seen(options):
        reply = still_render(options)
        if str(options.get("view")) == view_id:
            fitting.append(_fits(reply))
        return reply

    images.push_render = push_render_owed
    images.still_render = still_render_seen
    _record(images, view_id)  # in case a page registered the view already


class _ViewRecord(dict):
    """trame-vtk's record of a registered view, which also keeps the image the view is owed.

    ``set_view_size`` writes the browser's size into it ("originalSize"), ``set_view_quality`` the
    browser's quality ("quality"); while ``pushing``, trame-vtk's own push_render writes defaults.
    """

    def __init__(self, record: dict) -> None:
        super().__init__(record)
        self.owed = None  # ARMED, DUE or None
        self.pushing = False

    def __setitem__(self, key, value) -> None:
        super().__setitem__(key, value)
        if key == "originalSize" and not self.pushing:
            self.owed = ARMED
        elif key == "quality" and self.owed == ARMED:
            self.owed = DUE


def _record(images: vtkWebPublishImageDelivery, view_id: str) -> _ViewRecord | None:
    """The view's record in ``images.tracking_views`` as a ``_ViewRecord``; None if not registered.

    trame-vtk makes the record when the browser registers the view, and pushes an image right
    after it, so that a record is made a ``_ViewRecord`` before any size or quality reaches it.
    """
    record = images.tracking_views.get(view_id)
    if record is not None and not isinstance(record, _ViewRecord):
        record = images.tracking_views[view_id] = _ViewRecord(record)
    return record


@contextmanager
def _pushing(record: _ViewRecord | None):
    """Mark trame-vtk's push_render as running for ``record``'s view inside the block."""
    if record is None:
        yield
        return
    record.pushing = True
    try:
        yield
    finally:
        record.pushing = False


@contextmanager
def _nothing_drawn(window):
    """Switch every renderer of ``window`` off (vtkViewport's Draw) inside the block, then back as it was."""
    collection = window.GetRenderers()
    renderers = [collection.GetItemAsObject(k) for k in range(collection.GetNumberOfItems())]
    draw = [renderer.GetDraw() for renderer in renderers]
    try:
        for renderer in renderers:
            renderer.SetDraw(False)
        yield
    finally:
        for renderer, on in zip(renderers, draw, strict=True):
            renderer.SetDraw(on)


def _fits(reply: dict) -> bool:
    """Whether the image of a still_render ``reply`` has the size the reply reports, as the browser checks.

    An image that is no JPEG counts unless the reply is stale.
    """
    image = reply.get("image")
    if not image:
        return False
    size = _jpeg_size(image)
    if size is None:
        return not reply.get("stale")
    return list(size) == list(reply.get("size", ()))


def _jpeg_size(data) -> tuple[int, int] | None:
    """The width and height of a JPEG image, read from its frame header; None if ``data`` is none."""
    if not isinstance(data, (bytes, bytearray, memoryview)) or data[:2] != b"\xff\xd8":
        return None
    at = 2
    while at + 9 <= len(data) and data[at] == 0xFF:
        marker = data[at + 1]
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):  # a start of frame
            return int.from_bytes(data[at + 7 : at + 9], "big"), int.from_bytes(data[at + 5 : at + 7], "big")
        at += 2 + int.from_bytes(data[at + 2 : at + 4], "big")
    return None
