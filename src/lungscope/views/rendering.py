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

So in local rendering the view owes the browser an image after a still quality, and the server
pays it with an image of just the scene's background:

- A quality a page sends (``set_view_quality``) after a size (``set_view_size``) makes an image of
  that size times the ratio due, and pins that size. All pages share the view's record, and wslink
  may run two pages' requests in turns, so the size a page sent is kept per page (wslink notes the
  page of every request, ``last_active_client_id``, right before it runs it), and another page's
  size or quality before that image went out must not take it back: the images due wait in a
  short queue, oldest first. At page open a view sends its image stream's size
  400 x 400 and quality 5 at ratio 0.1 (``SETUP_QUALITY``, fixed in trame-vtk's ``VtkRemoteView``,
  which owes nothing), its canvas's size 300 x 300 with an invalidation and an image request, its
  container's size with another request, and the still quality of ``endInteraction()`` with a
  last request: that quality makes the one image due that the view then waits for.
- While an image is due, ``push_render`` is trame-vtk's own for the oldest one, at its pinned
  size, with every prop of the plotter's window hidden: the renderers only clear the window to
  the scene's background. The remote view keeps the image it waited for as its background and
  shows it for a moment when server rendering is switched on; with nothing drawn at all, that
  image would be black.
- An image is paid once one of its size went out. VTK encodes the JPEGs in threads, so the reply
  to a render is mostly ``stale``: it carries the image encoded before, often of another size, or
  none. trame-vtk tries a stale image again 0.5 s later, answered from vtkWebApplication's cache
  with the image of the last render, which may be older than the window's size. Until an image of
  the owed size went out, these second tries and the browser's requests pay too; a waiting view
  asks again on every image of another size. The image's size is read from its JPEG header: the
  browser compares the size of the image with the size the reply reports. After ``MAX_TRIES``
  pushes whose reply was not stale the oldest image is dropped, and a size of 10 px or less
  (which ``still_render`` ignores) is not owed, so that no push loops.
- Otherwise ``push_render`` does nothing in local rendering: no render, readback or JPEG.
  Registering the image observer and asking for an image owe nothing, and neither does a new size
  of a connected view (its container's ResizeObserver sends no quality): the resizes stay free.

wslink and trame-server call the RPC methods through the protocol's class, so the browser's sizes
and qualities are seen where those methods write them: in the view's record in
``tracking_views``. Switching to server rendering pushes one image at once, after invalidating the
cache, so that the empty image is not sent again; the remote view gets one in whichever order the
browser's requests arrive, and switching back stops the images again.

The camera trigger still moves the server's camera to the browser's (before it asks for the image
that is skipped now), and the geometry goes to the browser as before.
"""

from contextlib import contextmanager

import pyvista as pv
from trame_pyvista.ui import get_viewer
from trame_vtk.modules.vtk.protocols import vtkWebPublishImageDelivery

SETUP_QUALITY = (5, 0.1)  # trame-vtk 2.11.17's VtkRemoteView sends it right after createViewStream
MAX_OWED = 8  # images due at a time, at most: the oldest is dropped when more pages open at once
MAX_TRIES = 6  # pushes with a reply that was not stale, for the oldest owed image, before it is dropped
MAX_PAGES = 32  # pages whose last size is kept until their next quality
MIN_SIZE = 11  # still_render ignores a size of 10 px or less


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

    def page():
        """The page whose request runs now: wslink notes it in its web app (trame's ``server._server``)."""
        return getattr(getattr(server, "_server", None), "last_active_client_id", None)

    def configure(protocol) -> None:
        for link in protocol.getLinkProtocols():
            if isinstance(link, vtkWebPublishImageDelivery):
                # the protocol's own id of the view, the one push_render gets
                _owe_images(link, str(link.get_global_id(window)), window, server_rendering, page)

    if server.protocol is None:
        server.add_protocol_to_configure(configure)  # called after trame-vtk's own, which plotter_ui added
    else:
        configure(server.protocol)

    @server.state.change(mode)
    def push_one_image(**state) -> None:
        if state.get(mode):
            viewer.update_image()


def _owe_images(images: vtkWebPublishImageDelivery, view_id: str, window, server_rendering, page) -> None:
    """Make ``images`` render images of ``view_id`` in local rendering only to pay the owed ones."""
    push_render = images.push_render  # trame-vtk's, or one that owes images of another view already
    still_render = images.still_render
    sent = []  # for the push in progress: the sizes of the images that went out whole
    stale = []  # for the push in progress: whether each reply was stale (its JPEG still being encoded)

    def push_render_owed(v_id, *args, **kwargs):
        if str(v_id) != view_id:
            return push_render(v_id, *args, **kwargs)
        record = _record(images, v_id, page)
        sent.clear()
        stale.clear()
        if server_rendering():
            with _pushing(record):
                pushed = push_render(v_id, *args, **kwargs)
        elif record is not None and record.owed:
            try:
                with _pushing(record), _pinned(record, record.owed[0]), _scene_hidden(window):
                    pushed = push_render(v_id, *args, **kwargs)
            finally:
                if not any(stale):  # a stale reply cannot carry the owed image yet
                    record.tries += 1
        else:
            return None
        if record is not None:
            record.paid(sent)
        return pushed

    def still_render_seen(options):
        reply = still_render(options)
        if str(options.get("view")) == view_id:
            stale.append(bool(reply.get("stale")))
            if _fits(reply):
                sent.append(list(reply["size"]))
        return reply

    images.push_render = push_render_owed
    images.still_render = still_render_seen
    _record(images, view_id, page)  # in case a page registered the view already


class _ViewRecord(dict):
    """trame-vtk's record of a registered view, which also keeps the images the view owes.

    ``set_view_size`` writes a page's size into it ("originalSize"), ``set_view_quality`` its quality
    and ratio ("quality", then "ratio"); ``page()`` tells which page's request is running. While
    ``pushing``, trame-vtk's own push_render writes into it, and ``_pinned`` gives it the owed size.
    """

    def __init__(self, record: dict, page) -> None:
        super().__init__(record)
        self.page = page
        self.owed: list[list[int]] = []  # sizes of the images due, oldest first
        self.tries = 0  # pushes with a reply that was not stale, for the oldest one so far
        self.sized: dict = {}  # per page: its last size since its last quality, unrounded
        self.pushing = False

    def __setitem__(self, key, value) -> None:
        super().__setitem__(key, value)
        if self.pushing:
            return
        if key == "originalSize":
            self.sized.pop(self.page(), None)  # (re)inserted last: the oldest page is dropped first
            self.sized[self.page()] = list(value)
            if len(self.sized) > MAX_PAGES:
                del self.sized[next(iter(self.sized))]
        elif key == "ratio":
            sized = self.sized.pop(self.page(), None)
            if sized is None or (self.get("quality"), value) == SETUP_QUALITY:
                return
            size = [int(s * value + 0.5) for s in sized]  # as trame-vtk's push_render sizes the image
            if min(size) < MIN_SIZE or size in self.owed:
                return
            self.owed.append(size)
            if len(self.owed) > MAX_OWED:
                self.owed.pop(0)
                self.tries = 0

    def paid(self, sizes: list[list[int]]) -> None:
        """Drop the owed images of a size that went out whole; the oldest one also after MAX_TRIES pushes."""
        oldest = self.owed[0] if self.owed else None
        self.owed = [size for size in self.owed if size not in sizes]
        if self.owed and self.owed[0] == oldest and self.tries >= MAX_TRIES:
            self.owed.pop(0)
        if not self.owed or self.owed[0] != oldest:
            self.tries = 0


def _record(images: vtkWebPublishImageDelivery, view_id: str, page) -> _ViewRecord | None:
    """The view's record in ``images.tracking_views`` as a ``_ViewRecord``; None if not registered.

    trame-vtk makes the record when the browser registers the view, and pushes an image right
    after it, so that a record is made a ``_ViewRecord`` before any size or quality reaches it.
    """
    record = images.tracking_views.get(view_id)
    if record is not None and not isinstance(record, _ViewRecord):
        record = images.tracking_views[view_id] = _ViewRecord(record, page)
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
def _pinned(record: _ViewRecord, size: list[int]):
    """Let trame-vtk's push_render size its image ``size`` inside the block, then the browser's size and ratio back."""
    saved = {key: record[key] for key in ("originalSize", "ratio") if key in record}
    record["originalSize"], record["ratio"] = list(size), 1
    try:
        yield
    finally:
        for key in ("originalSize", "ratio"):
            if key in saved:
                record[key] = saved[key]
            else:
                record.pop(key, None)


@contextmanager
def _scene_hidden(window):
    """Hide every prop of ``window``'s renderers inside the block, then show them again.

    The renderers still clear the window to the scene's background, so an image rendered inside
    the block is of the background color: the remote view shows the image it waited for for a
    moment when server rendering is switched on, and an image of nothing drawn at all is black.
    """
    shown = []
    collection = window.GetRenderers()
    for k in range(collection.GetNumberOfItems()):
        props = collection.GetItemAsObject(k).GetViewProps()
        shown += [p for p in (props.GetItemAsObject(j) for j in range(props.GetNumberOfItems())) if p.GetVisibility()]
    try:
        for prop in shown:
            prop.VisibilityOff()
        yield
    finally:
        for prop in shown:
            prop.VisibilityOn()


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
