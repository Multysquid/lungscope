"""Server images of the scene view only while the server renders it.

The scene is rendered in the browser (local rendering, the start mode of ``add_scene_view``).
Yet trame-vtk 2.11's ``vtk-remote-local-view`` always mounts a hidden ``vtk-remote-view`` beside
the browser's view, and the server renders a full image of the scene for it whenever it is asked:
when that view registers its image observer at page open (``viewport.image.push.observer.add``)
and runs its start-up requests, on every ``update`` of the view (each "Color by", time step and
switch), on every camera change the browser reports (the ``{namespace}Camera`` trigger at the end
of a rotation and on a camera reset), and again for an image that was stale. Nobody sees these
images in local rendering, yet each costs a render on the server's CPU renderer: 11 of them,
about 8 s, while a page with 1 M triangles opened.

All of them go through one method of trame-vtk's image delivery protocol,
``vtkWebPublishImageDelivery.push_render(view_id, ...)``. ``images_only_in_server_rendering``
wraps that method on the server's protocol object, not on the class, so that it does nothing for
this view while the view renders locally; other views, and this view in server rendering, get
their images as before. The rendering mode is the state key ``SERVER_RENDERING`` of
trame-pyvista's viewer: the view's ``mode`` is bound to it (``trame_pyvista.ui.vuetify3.Viewer.ui``)
and the view's menu toggles it; trame-vtk's own ``{namespace}Mode`` key is not bound for this
view. Switching to server rendering pushes one image at once, so the remote view gets one in
whichever order the browser's requests arrive; switching back stops the images again.

The camera trigger still moves the server's camera to the browser's (before it asks for the
image that is skipped now), and the geometry goes to the browser as before.
"""

import pyvista as pv
from trame_pyvista.ui import get_viewer
from trame_vtk.modules.vtk.protocols import vtkWebPublishImageDelivery


def images_only_in_server_rendering(plotter: pv.Plotter, server) -> None:
    """Let the server render images of ``plotter``'s view only in server rendering (see above).

    Call it once, after ``plotter_ui`` has put the view on ``server``'s page. The image delivery
    protocol exists once the server starts; until then the function waits for it.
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
                _skip_images(link, str(link.get_global_id(window)), server_rendering)

    if server.protocol is None:
        server.add_protocol_to_configure(configure)  # called after trame-vtk's own, which plotter_ui added
    else:
        configure(server.protocol)

    @server.state.change(mode)
    def push_one_image(**state) -> None:
        if state.get(mode):
            viewer.update_image()


def _skip_images(images: vtkWebPublishImageDelivery, view_id: str, server_rendering) -> None:
    """Make ``images.push_render`` do nothing for ``view_id`` while ``server_rendering()`` is false."""
    push_render = images.push_render  # trame-vtk's, or one that skips another view already

    def push_render_in_server_rendering(v_id, *args, **kwargs):
        if str(v_id) == view_id and not server_rendering():
            return None
        return push_render(v_id, *args, **kwargs)

    images.push_render = push_render_in_server_rendering
