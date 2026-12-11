"""Scene updates that send the browser only what changed, serialized without repeated work.

The scene renders in the browser: after every change (``LungScene.update_view``), trame-vtk 2.11
serializes the scene and the browser's view applies it. Two parts of that do work nobody uses,
on every "Color by", time step and switch:

- ``VtkRemoteLocalView.update_geometry`` serializes the scene twice. It publishes the changes since
  the last update to the browser's view (topic ``trame.vtk.delta``), and puts a full description
  of the scene into the state key ``{namespace}Scene``, which goes to every browser as well. The
  browser's view reads that key only when it mounts (``vtk-sync-view``: the ``viewState`` prop in
  ``onMounted``; its watcher afterwards only takes a state for a new view id), and applies the
  published changes from then on. ``changes_only`` makes an update publish the changes alone.
  The full description goes into the state when a page asks the server for its state
  (``trame.state.get``, at page open), and with every update while a page is still loading: a
  page asks for its state, then loads its scripts, and only then mounts the view, which
  subscribes to the changes; changes published in between would not reach it. A page has
  mounted when it reports ``client_connected`` (trame-client sends that just before it mounts
  the page, in the same task).
- Serializing a mesh exports its cells (``vtkCellArray.ExportLegacyFormat``) into a new array each
  time, and trame-vtk recognises arrays it hashed already only by object and MTime, so the cells
  of every mesh are hashed again (MD5 over the whole connectivity, the lung surface included),
  although they have not changed. ``changes_only`` also registers trame-vtk's polydata serializer
  in a version that keeps the exported cells while their cell array is unchanged.

The browser gets the same scene descriptions as before; arrays are still sent once, by hash.

``changes_only`` also makes trame-vtk describe an actor whole when it is shown again. trame-vtk
describes no mapper or property of a hidden actor, and otherwise only the properties of an actor
and its parts that changed since it last described them (``cache_properties``, which keeps them
in ``PROP_CACHE``). A page that opened while an actor was hidden was never told them, so when the
actor is shown, the browser makes its mapper, lookup table and property with vtk.js's defaults:
the translucent lung turns opaque and white and hides the airways, until the page is reloaded.
So after each description of the scene, what trame-vtk described of the hidden actors is
forgotten (``remove_from_cache``).

trame-vtk has no serializer for ``vtkGlyph3DMapper``, which draws the terminal units' spheres (see
``spheres``); ``changes_only`` registers one (``glyph_mapper_serializer``), for vtk.js's glyph mapper.
"""

import time

import pyvista as pv
from trame_pyvista.ui import get_viewer
from trame_vtk.modules.vtk.serializers import registry
from trame_vtk.modules.vtk.serializers.cache import cache_properties, remove_from_cache
from trame_vtk.modules.vtk.serializers.helpers import (
    extract_required_fields,
    get_array_description,
)
from trame_vtk.modules.vtk.serializers.registry import class_name
from trame_vtk.modules.vtk.serializers.utils import (
    get_js_array_type,
    reference_id,
    wrap_id,
)
from trame_vtk.widgets.vtk.common import VtkRemoteLocalView
from vtkmodules.vtkCommonCore import vtkCommand, vtkIdTypeArray
from vtkmodules.vtkCommonDataModel import vtkDataObject
from vtkmodules.vtkRenderingCore import vtkGlyph3DMapper

from lungscope.views.spheres import browser_glyph

DELTA_TOPIC = "trame.vtk.delta"  # what the browser's view subscribes to (trame-vtk 2.11)
LOADING = 60.0  # s: how long a page that asked for its state counts as loading at most


def changes_only(plotter: pv.Plotter, server) -> None:
    """Send the browser only the changes of ``plotter``'s scene on each update (see above).

    Call it once, after ``plotter_ui`` has put the view on ``server``'s page.
    """
    views = [view for view in get_viewer(plotter).views if isinstance(view, VtkRemoteLocalView)]
    loading = []  # when each page that asked for its state and has not mounted yet asked
    for view in views:
        _publish_changes_only(view, loading)
    _full_scene_at_page_open(server, views, loading)
    server.add_protocol_to_configure(_register_serializers)  # after trame-vtk's, which set the serializers


def _window_and_key(view: VtkRemoteLocalView):
    """The view's render window and the state key of its full scene (private in trame-vtk 2.11)."""
    return view._VtkRemoteLocalView__view, view._VtkRemoteLocalView__scene_id


def _pages_loading(loading: list[float]) -> bool:
    """Whether a page asked for its state and has not mounted yet (forgotten after LOADING s)."""
    loading[:] = [asked for asked in loading if time.monotonic() - asked < LOADING]
    return bool(loading)


def _publish_changes_only(view: VtkRemoteLocalView, loading: list[float]) -> None:
    """Make ``view.update_geometry`` publish the scene's changes, in full only while pages load."""

    def update_geometry(_reset_camera=False, widgets=None, orientation_axis=0, **_kwargs):
        if view.server.protocol is None:
            return
        window, key = _window_and_key(view)
        widgets = view.get_widgets() if widgets is None else widgets
        changes = view._helper.scene(window, new_state=False, widgets=widgets, orientation_axis=orientation_axis)
        view.server.protocol.publish(DELTA_TOPIC, changes)
        if _pages_loading(loading):  # as trame-vtk does on every update
            view.server.state[key] = view._helper.scene(
                window, new_state=True, widgets=widgets, orientation_axis=orientation_axis
            )
        _forget_hidden_actors(window)

    view.update_geometry = update_geometry  # update() and set_widgets() call it through the instance


def _full_scene_at_page_open(server, views: list[VtkRemoteLocalView], loading: list[float]) -> None:
    """Put each view's full scene into the state that a page gets when it opens; count it loading."""
    get_server_state = server.get_server_state

    def get_server_state_with_scenes():
        if server.protocol is not None:
            loading.append(time.monotonic())
            for view in views:
                window, key = _window_and_key(view)
                # state.initial (below) takes this without pushing it to the pages already open
                server.state[key] = view._helper.scene(window, new_state=True, widgets=view.get_widgets())
                _forget_hidden_actors(window)
        return get_server_state()

    def page_mounted(**_):
        if loading:
            loading.pop(0)

    server.get_server_state = get_server_state_with_scenes
    server.controller.on_client_connected.add(page_mounted)


# ------------------------------------------------------------------ actors shown again


def _forget_hidden_actors(window) -> None:
    """Make trame-vtk forget what it described of ``window``'s hidden actors (see above).

    It describes such an actor and its parts whole once the actor is shown again. Call it after
    a description of the scene: the description that hides an actor needs what trame-vtk knew of
    it, to tell the browser that the actor's visibility changed.
    """
    renderers = window.GetRenderers()
    for i in range(renderers.GetNumberOfItems()):
        props = renderers.GetItemAsObject(i).GetViewProps()
        for j in range(props.GetNumberOfItems()):
            actor = props.GetItemAsObject(j)
            if actor.IsA("vtkActor") and not actor.GetVisibility():
                for part in _described_with(actor):
                    remove_from_cache(reference_id(part))


def _described_with(actor) -> list:
    """The actor and the parts trame-vtk describes with it: mapper, lookup table and property."""
    mapper = actor.GetMapper()
    lookup_table = mapper.GetLookupTable() if mapper is not None else None
    return [part for part in (actor, mapper, lookup_table, actor.GetProperty()) if part is not None]


# ------------------------------------------------------------------ cells exported once

_exported = {}  # reference id of a vtkCellArray -> (its version, the exported vtkIdTypeArray)


def _version(cells) -> tuple[int, int, int]:
    """When ``cells`` last changed: its own MTime and its arrays' (an edit of the connectivity in
    place, followed by ``Modified()`` on that array, leaves the cell array's own MTime as it was)."""
    return cells.GetMTime(), cells.GetOffsetsArray().GetMTime(), cells.GetConnectivityArray().GetMTime()


def _legacy_cells(cells) -> vtkIdTypeArray:
    """``cells`` in the legacy layout (n, id, ..., n, id, ...), exported again only after a change.

    The same array object for unchanged cells lets trame-vtk reuse the hash it made for it.
    """
    key = reference_id(cells)
    record = _exported.get(key)
    version = _version(cells)
    if record is not None and record[0] == version:
        return record[1]
    exported = vtkIdTypeArray()
    cells.ExportLegacyFormat(exported)
    if record is None:
        cells.AddObserver(vtkCommand.DeleteEvent, lambda *_: _exported.pop(key, None))
    _exported[key] = (version, exported)
    return exported


def polydata_serializer(parent, dataset, dataset_id, context, _depth, requested_fields=None):
    """trame-vtk 2.11's ``polydata_serializer``, with the cells exported once (``_legacy_cells``)."""
    if requested_fields is None:
        requested_fields = ["Normals", "TCoords"]
    if not (dataset and dataset.GetPoints()):
        return None
    properties = {}
    convert = {}
    js_point_types = get_js_array_type(dataset.GetPoints().GetData())
    if js_point_types not in ["Float32Array", "Float64Array"]:
        convert["dataType"] = "Float32Array" if "32" in js_point_types else "Float64Array"
    points = get_array_description(dataset.GetPoints().GetData(), context, **convert)
    points["vtkClass"] = "vtkPoints"
    properties["points"] = points
    for key, cells in [
        ("verts", dataset.GetVerts()),
        ("lines", dataset.GetLines()),
        ("polys", dataset.GetPolys()),
        ("strips", dataset.GetStrips()),
    ]:
        if not cells or cells.GetNumberOfCells() == 0:
            continue
        cell_array = _legacy_cells(cells) if hasattr(cells, "ExportLegacyFormat") else cells.GetData()
        properties[key] = get_array_description(cell_array, context)
        properties[key]["vtkClass"] = "vtkCellArray"
    properties["fields"] = []
    extract_required_fields(properties["fields"], parent, dataset, context, requested_fields)
    return {
        "parent": reference_id(parent),
        "id": dataset_id,
        "type": class_name(dataset),
        "properties": properties,
    }


# ------------------------------------------------------------------ spheres drawn by the GPU


def glyph_mapper_serializer(parent, mapper, mapper_id, context, depth):
    """A ``vtkGlyph3DMapper`` for vtk.js's glyph mapper, which draws a glyph at each of its points.

    Its points go with all their point arrays (each glyph's scale, orientation and color), its glyph
    with what a mesh goes with (its normals): the glyph the browser draws (``spheres.browser_glyph``),
    which can be finer than the one the server draws. The colors are RGB per point, which the
    browser draws as they are (the default color mode takes unsigned chars as colors), so no lookup
    table goes along: vtk.js's glyph mapper would draw values that are not defined (NaN) in the
    lowest color.
    """
    calls, dependencies = [], []
    for port, name, fields in ((0, "points", ["*"]), (1, "glyph", None)):
        data_id = f"{mapper_id}-{name}"
        dataset = mapper.GetInputDataObject(0, 0) if port == 0 else browser_glyph(mapper)
        data = polydata_serializer(mapper, dataset, data_id, context, depth + 1, requested_fields=fields)
        if data is None:
            return None
        dependencies.append(data)
        calls.append(["setInputData", [wrap_id(data_id), port]])
    properties = {
        "scalarVisibility": mapper.GetScalarVisibility(),
        "scalarMode": mapper.GetScalarMode(),
        "arrayAccessMode": mapper.GetArrayAccessMode(),
        "colorByArrayName": mapper.GetArrayName(),
        "colorMode": mapper.GetColorMode(),
        "scaling": bool(mapper.GetScaling()),
        "scaleMode": mapper.GetScaleMode(),
        "scaleFactor": mapper.GetScaleFactor(),
        "scaleArray": _array_name(mapper, vtkGlyph3DMapper.SCALE),
        "orient": bool(mapper.GetOrient()),
        "orientationMode": mapper.GetOrientationMode(),
        "orientationArray": _array_name(mapper, vtkGlyph3DMapper.ORIENTATION),
    }
    return {
        "parent": reference_id(parent),
        "id": mapper_id,
        "type": "vtkGlyph3DMapper",
        "properties": cache_properties(mapper_id, context, properties),
        "calls": calls,
        "dependencies": dependencies,
    }


def _array_name(mapper, index: int) -> str | None:
    """The name of the point array a glyph mapper takes as ``index`` (vtkGlyph3DMapper.SCALE, ...)."""
    information = mapper.GetInputArrayInformation(index)
    key = vtkDataObject.FIELD_NAME()
    return information.Get(key) if information.Has(key) else None


def _register_serializers(_protocol) -> None:
    registry.register_instance_serializer("vtkPolyData", polydata_serializer)
    for name in ("vtkGlyph3DMapper", "vtkOpenGLGlyph3DMapper"):
        registry.register_instance_serializer(name, glyph_mapper_serializer)
