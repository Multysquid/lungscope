"""Scene updates that send the browser only what changed, serialized without repeated work.

The scene renders in the browser: after every change (``LungScene.update_view``), trame-vtk 2.11
serializes the scene and the browser's view applies it. Two parts of that do work nobody uses,
on every "Color by", time step and switch:

- ``VtkRemoteLocalView.update_geometry`` serializes the scene twice. It publishes the changes since
  the last update to the browser's view (topic ``trame.vtk.delta``), and puts a full description
  of the scene into the state key ``{namespace}Scene``, which goes to every browser as well. The
  browser's view reads that key only when it mounts, at page open (``vtk-sync-view``: the
  ``viewState`` prop in ``onMounted``; its watcher afterwards only takes a state for a new view
  id), and applies the published changes from then on. ``changes_only`` makes an update publish
  the changes alone, and puts the full description into the state when a page asks the server
  for its state (``trame.state.get``, at page open), so a new page starts from the current scene.
- Serializing a mesh exports its cells (``vtkCellArray.ExportLegacyFormat``) into a new array each
  time, and trame-vtk recognises arrays it hashed already only by object and MTime, so the cells
  of every mesh are hashed again (MD5 over the whole connectivity, the lung surface included),
  although they have not changed. ``changes_only`` also registers trame-vtk's polydata serializer
  in a version that keeps the exported cells while their cell array is unchanged.

The browser gets the same scene descriptions as before; arrays are still sent once, by hash.
"""

import pyvista as pv
from trame_pyvista.ui import get_viewer
from trame_vtk.modules.vtk.serializers import registry
from trame_vtk.modules.vtk.serializers.helpers import (
    extract_required_fields,
    get_array_description,
)
from trame_vtk.modules.vtk.serializers.registry import class_name
from trame_vtk.modules.vtk.serializers.utils import get_js_array_type, reference_id
from trame_vtk.widgets.vtk.common import VtkRemoteLocalView
from vtkmodules.vtkCommonCore import vtkCommand, vtkIdTypeArray

DELTA_TOPIC = "trame.vtk.delta"  # what the browser's view subscribes to (trame-vtk 2.11)


def changes_only(plotter: pv.Plotter, server) -> None:
    """Send the browser only the changes of ``plotter``'s scene on each update (see above).

    Call it once, after ``plotter_ui`` has put the view on ``server``'s page.
    """
    views = [view for view in get_viewer(plotter).views if isinstance(view, VtkRemoteLocalView)]
    for view in views:
        _publish_changes_only(view)
    _full_scene_at_page_open(server, views)
    server.add_protocol_to_configure(_cache_exported_cells)  # after trame-vtk's, which set the serializers


def _window_and_key(view: VtkRemoteLocalView):
    """The view's render window and the state key of its full scene (private in trame-vtk 2.11)."""
    return view._VtkRemoteLocalView__view, view._VtkRemoteLocalView__scene_id


def _publish_changes_only(view: VtkRemoteLocalView) -> None:
    """Make ``view.update_geometry`` publish the scene's changes without the full description."""

    def update_geometry(_reset_camera=False, widgets=None, orientation_axis=0, **_kwargs):
        if view.server.protocol is None:
            return
        window, _ = _window_and_key(view)
        changes = view._helper.scene(
            window,
            new_state=False,
            widgets=view.get_widgets() if widgets is None else widgets,
            orientation_axis=orientation_axis,
        )
        view.server.protocol.publish(DELTA_TOPIC, changes)

    view.update_geometry = update_geometry  # update() and set_widgets() call it through the instance


def _full_scene_at_page_open(server, views: list[VtkRemoteLocalView]) -> None:
    """Put each view's full scene into the state that a page gets when it opens."""
    get_server_state = server.get_server_state

    def get_server_state_with_scenes():
        if server.protocol is not None:
            for view in views:
                window, key = _window_and_key(view)
                # state.initial (below) takes this without pushing it to the pages already open
                server.state[key] = view._helper.scene(window, new_state=True, widgets=view.get_widgets())
        return get_server_state()

    server.get_server_state = get_server_state_with_scenes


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
    _exported[key] = (cells.GetMTime(), exported)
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


def _cache_exported_cells(_protocol) -> None:
    registry.register_instance_serializer("vtkPolyData", polydata_serializer)
