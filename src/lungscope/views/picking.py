"""Which element a click in the 3D view hits.

A tree drawn whole is hit where the line of sight first meets its drawn cells (``ElementPicker``).
The overview of a large tree (see ``overview``) draws most airways as lines one pixel wide, too
thin to be hit by a line of sight. ``TreePicker`` therefore counts how far the shapes are from the
line of sight in pixels of the view: it takes the front-most element drawn under the pointer, else
the nearest one within PICK_PIXELS. The terminal units are spheres in every tree (see ``spheres``),
whose size changes with the time step: both pickers take them as they are drawn (``set_units``).

The browser draws the view in device pixels, devicePixelRatio of them per CSS pixel, and the
pointer is on one of them. GL draws a line as a band one pixel wide between its ends, and a pixel
shows what covers it. A click on the overview is therefore picked at the centre of the device pixel
under the pointer, along the line of sight from the server's camera, which follows the browser's
(``pointer_view``); in server rendering, at the centre of the pixel of the server's image under it
(``remote_view``). Only the geometry handed to a picker can be hit, so the lung surface drawn around
the tree never hides an element.
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np
import pyvista as pv
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonCore import reference, vtkIdList, vtkPoints
from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator

from lungscope.views.geometry import SPHERE_SCALE
from lungscope.views.overview import LINE_WIDTH, Overview

TOLERANCE = 1e-6  # for the line-cell intersection tests
PICK_PIXELS = 4  # CSS pixels: with nothing drawn under the pointer, the nearest element this near is picked
EDGE = 1e-6  # pixels: a position this little before a pixel's edge is on that pixel (CSS pixels x ratio round off)
TUBES, SPHERES, LINES, UNITS = range(4)  # the kinds of shapes TreePicker measures: units are spheres too


@dataclass(frozen=True)
class ViewPoint:
    """A point of a view, and how the view sees the world: where ``TreePicker`` looks.

    The view is ``width`` x ``height`` pixels large, those it is drawn in, and ``x``, ``y`` is the
    point, in these pixels from the view's top left. ``matrix`` takes world coordinates to the
    view's clip coordinates: the camera's composite projection over the view's aspect, depth 0 on
    the near clipping plane and 1 on the far one. ``scale`` is the view's pixels per CSS pixel.
    """

    matrix: np.ndarray
    width: float
    height: float
    x: float
    y: float
    scale: float = 1.0

    @classmethod
    def of(cls, camera, x: float, y: float, width: float, height: float, scale: float = 1.0) -> "ViewPoint":
        """The point (x, y) of a view of ``width`` x ``height`` pixels that ``camera`` looks through."""
        matrix = camera.GetCompositeProjectionTransformMatrix(width / height, 0.0, 1.0)
        values = np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
        return cls(values, float(width), float(height), float(x), float(y), float(scale))

    def moved(self, x: float, y: float) -> "ViewPoint":
        """Another point of the same view."""
        return replace(self, x=float(x), y=float(y))

    def sight(self) -> tuple[np.ndarray, np.ndarray]:
        """The line of sight through the point: its ends on the near and on the far clipping plane.

        They are those of ``display_ray`` on a render window of the view's size; the server's
        render window, whatever its size, plays no part.
        """
        view_x, view_y = 2.0 * self.x / self.width - 1.0, 1.0 - 2.0 * self.y / self.height
        ends = np.linalg.solve(self.matrix, [[view_x, view_x], [view_y, view_y], [0.0, 1.0], [1.0, 1.0]])
        near, far = (ends[:3] / ends[3]).T
        return near, far

    def pixel_sizes(self) -> tuple[float, float]:
        """The size of a pixel in world units at the near and at the far end of the line of sight.

        In a perspective view a pixel grows with the depth from the camera, in parallel projection
        it is the same everywhere.
        """
        here, beside = self.sight(), self.moved(self.x + 1.0, self.y).sight()
        return float(np.linalg.norm(beside[0] - here[0])), float(np.linalg.norm(beside[1] - here[1]))

    def to_screen(self, points) -> np.ndarray:
        """Where points in front of the camera appear in the view, in its pixels from the top left."""
        return self._screen(self._clip(points))

    def segments_on_screen(self, first, last) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Segments from ``first`` to ``last`` as GL draws them in the view: their ends in its pixels
        from the top left, cut off at the clipping planes, and which segments lie between the planes
        at all (only those have ends that mean something)."""
        a, b = self._clip(first), self._clip(last)
        seen = np.ones(len(a), dtype=bool)
        for plane in ((0.0, 0.0, 1.0, 0.0), (0.0, 0.0, -1.0, 1.0)):  # depth >= 0 and depth <= 1, times w
            to_a, to_b = a @ plane, b @ plane
            seen &= (to_a >= 0) | (to_b >= 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                cut = a + (to_a / (to_a - to_b))[:, None] * (b - a)
            a, b = np.where((to_a < 0)[:, None], cut, a), np.where((to_b < 0)[:, None], cut, b)
        return self._screen(a), self._screen(b), seen

    def _clip(self, points) -> np.ndarray:
        points = np.atleast_2d(np.asarray(points, dtype=float))
        return np.c_[points, np.ones(len(points))] @ self.matrix.T

    def _screen(self, clip: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y = clip[:, 0] / clip[:, 3], clip[:, 1] / clip[:, 3]
        return np.column_stack([(x + 1.0) / 2.0 * self.width, (1.0 - y) / 2.0 * self.height])


def pointer_view(camera, x: float, y: float, width: float, height: float, ratio: float = 1.0) -> ViewPoint:
    """Where a pointer was in the browser's view: at the centre of the device pixel it was on.

    ``x``, ``y`` count CSS pixels from the view's top left, which is ``width`` x ``height`` CSS
    pixels large, as the page reports where a pointer is (see ``add_scene_view``), and ``ratio`` is
    the page's devicePixelRatio. The browser view draws into a canvas of floor(size x ratio) device
    pixels, as trame-vtk sizes it, and a pointer is on the device pixel it points into: a mouse at
    whole pixels is at that pixel's top left corner. ``camera`` is the view's camera.
    """
    columns, rows = (float(np.floor(max(size * ratio, 10.0))) for size in (width, height))
    return ViewPoint.of(
        camera, _centre(x * columns / width), _centre(y * rows / height), columns, rows, columns / width
    )


def remote_view(event: dict, plotter: pv.Plotter, width: float | None = None) -> ViewPoint | None:
    """Where a click of the server-rendered view was: at the centre of the pixel of the server's image.

    The view sends the pixel, counted from the bottom left in a canvas of ``size``, for the server's
    render window; ``width`` is the view's width in CSS pixels, if known. None if the event has no
    position.
    """
    position, size = event.get("position") or {}, event.get("size") or (0, 0)
    if "x" not in position or "y" not in position:
        return None
    columns, rows = plotter.render_window.GetSize()
    x = position["x"] * (columns / size[0] if size[0] else 1.0)
    y = rows - position["y"] * (rows / size[1] if size[1] else 1.0)  # from the top
    return ViewPoint.of(plotter.camera, _centre(x), _centre(y), columns, rows, columns / width if width else 1.0)


def _centre(position: float) -> float:
    """The centre of the pixel a position lies in (pixels from the view's edge)."""
    return float(np.floor(position + EDGE)) + 0.5


class ElementPicker:
    """Finds the element under a click; pieces carry ``element_index`` per cell (build_geometry).

    The terminal units are the piece "units": spheres (centres, radii, elements), as they are drawn
    now (``set_units``); a sphere of radius 0 is not drawn.
    """

    def __init__(self, pieces: dict[str, pv.PolyData | None], units=None) -> None:
        self._pieces = {}
        for name, piece in pieces.items():
            if piece is None or piece.n_cells == 0:
                continue
            locator = vtkStaticCellLocator()
            locator.SetDataSet(piece)
            locator.BuildLocator()
            self._pieces[name] = (locator, np.asarray(piece.cell_data["element_index"]))
        self._units = None if units is None else _arrays(*units)

    def set_units(self, centres, radii, elements) -> None:
        """The terminal units' spheres as they are drawn now: centres, radii (0: not drawn), elements."""
        self._units = _arrays(centres, radii, elements)

    def pick(self, near, far, pieces: Iterable[str] | None = None, shown: np.ndarray | None = None) -> int | None:
        """Element of the first cell or sphere on the line from ``near`` to ``far`` (world coordinates).

        Only the named pieces (all by default) can be hit, and only the elements that ``shown``
        marks (per element; all for None); None if the line misses them.
        """
        pieces = None if pieces is None else list(pieces)
        names = list(self._pieces) if pieces is None else [name for name in pieces if name in self._pieces]
        start, stop = [float(v) for v in near], [float(v) for v in far]
        best, first = None, np.inf
        if pieces is None or "units" in pieces:
            best, first = self._first_unit(start, stop, shown)
        for name in names:
            locator, element = self._pieces[name]
            if shown is None:
                t, cell = reference(0.0), reference(-1)
                hit = locator.IntersectWithLine(start, stop, TOLERANCE, t, [0.0] * 3, [0.0] * 3, reference(0), cell)
                if hit and float(t) < first:
                    best, first = int(element[int(cell)]), float(t)
                continue
            # every cell the line passes through, where it meets them: the first one shown counts
            points, cells = vtkPoints(), vtkIdList()
            locator.IntersectWithLine(start, stop, TOLERANCE, points, cells)
            if not cells.GetNumberOfIds():
                continue
            hits = element[[cells.GetId(k) for k in range(cells.GetNumberOfIds())]]
            line = np.subtract(stop, start)
            t = (vtk_to_numpy(points.GetData()) - start) @ line / (line @ line)
            t[~np.asarray(shown)[hits]] = np.inf
            k = int(np.argmin(t))
            if t[k] < first:
                best, first = int(hits[k]), float(t[k])
        return best

    def _first_unit(self, start, stop, shown) -> tuple[int | None, float]:
        """The first terminal unit's sphere on the line and where the line enters it (0 at ``start``,
        1 at ``stop``); (None, inf) if the line meets none of those drawn and shown."""
        if self._units is None:
            return None, np.inf
        start, sight = np.asarray(start), np.subtract(stop, start)
        length = float(np.linalg.norm(sight))
        if not length > 0:
            return None, np.inf
        elements, gap, depth = _unit_gaps(start, sight, length, *self._units)
        hit = (gap == 0) & (depth <= length)
        if shown is not None:
            hit &= np.asarray(shown)[elements]
        if not hit.any():
            return None, np.inf
        k = int(np.argmin(np.where(hit, depth, np.inf)))
        return int(elements[k]), float(depth[k] / length)


class TreePicker:
    """Finds the element under a click on the overview of a large tree, from its shapes, in numpy.

    The shapes are those the overview draws: a capped cylinder for each tube airway, a sphere at
    each of their joints (which belongs to the element that owns the joint), a line segment for
    each other airway, and the terminal units' spheres. ``tubes`` are given as (ends (n, 2, 3),
    radii, elements), ``spheres`` and ``units`` as (centres, radii, elements), ``lines`` as (ends
    (n, 2, 3), elements); None where there are none. Tubes, spheres and lines are the "airways".
    The units change with the time step and are set as they are drawn (``set_units``); a unit of
    radius 0 is not drawn. A pick measures every shape at once, so it takes the same time however
    far the view is zoomed in.
    """

    def __init__(self, tubes=None, spheres=None, lines=None, units=None) -> None:
        self._tubes = None
        if tubes is not None:
            ends, radii, elements = tubes
            self._tubes = (*_segments(ends, elements), np.asarray(radii, dtype=float))
        self._spheres = None if spheres is None else _arrays(*spheres)
        self._lines = None if lines is None else _segments(*lines)
        self._units = None if units is None else _arrays(*units)

    def set_units(self, centres, radii, elements) -> None:
        """The terminal units' spheres as they are drawn now: centres, radii (0: not drawn), elements."""
        self._units = _arrays(centres, radii, elements)

    @classmethod
    def of(cls, overview: Overview) -> "TreePicker":
        """The picker of the shapes an overview draws; its terminal units come with ``set_units``."""
        nodes, radii = overview.nodes, overview.radii
        tubes = np.flatnonzero(overview.is_tube)
        joints = np.flatnonzero(overview.is_tube[nodes.owner])
        owner = nodes.owner[joints]
        lines = overview.lines
        return cls(
            tubes=(nodes.positions[nodes.ends[tubes]], radii[tubes], tubes) if tubes.size else None,
            spheres=(nodes.positions[joints], SPHERE_SCALE * radii[owner], owner) if joints.size else None,
            lines=(np.reshape(lines.mesh.points, (-1, 2, 3)), lines.element[0::2]) if lines else None,
        )

    def pick(
        self,
        view: ViewPoint,
        parts: Iterable[str] | None = None,
        reach: float = PICK_PIXELS,
        shown: np.ndarray | None = None,
    ) -> int | None:
        """The element drawn under the point ``view`` of a view; None if there is none.

        The line of sight runs through the point, between the near and the far clipping plane
        (``ViewPoint.sight``). A shape's distance from it counts in pixels of the view at the
        shape's own depth, and a shape that the line passes through is 0 pixels away. The
        front-most element drawn under the point is taken: a tube or sphere that the line passes
        through, or a line where GL draws one on the pixel whose centre is the point
        (``_drawn_under``). If there is none, the nearest element within ``reach`` CSS pixels is
        taken (the front-most of equally near ones), else None. Only the named parts can be hit
        ("airways", "units"; all by default), and only the elements that ``shown`` marks (per
        element; all for None).
        """
        names = {"airways", "units"} if parts is None else set(parts)
        start, far = view.sight()
        sight = far - start
        length = float(np.linalg.norm(sight))
        if not length > 0:
            return None
        # per kind of shape: the kind, its elements, gaps in world units and depths along the line of sight
        measured = []
        if "airways" in names:
            if self._tubes is not None:
                measured.append((TUBES, *_tube_gaps(start, sight, length, *self._tubes)))
            if self._spheres is not None:
                measured.append((SPHERES, *_sphere_gaps(start, sight, length, *self._spheres)))
            if self._lines is not None:
                measured.append((LINES, *_segment_gaps(start, sight, length, *self._lines)))
        if "units" in names and self._units is not None:
            measured.append((UNITS, *_unit_gaps(start, sight, length, *self._units)))
        if not measured:
            return None
        kind = np.concatenate([np.full(len(shapes[1]), shapes[0]) for shapes in measured])
        index = np.concatenate([np.arange(len(shapes[1])) for shapes in measured])  # within its kind
        elements, gap, depth = (np.concatenate([shapes[k] for shapes in measured]) for k in (1, 2, 3))
        at_near, at_far = view.pixel_sizes()
        size = at_near + (at_far - at_near) * depth / length  # of a pixel at each shape's depth
        with np.errstate(divide="ignore", invalid="ignore"):
            pixels = np.where(gap > 0, gap / size, 0.0)
        pixels[~((depth >= 0) & (depth <= length))] = np.inf  # only shapes between near and far
        if shown is not None:
            pixels[~np.asarray(shown)[elements]] = np.inf  # and only the elements drawn
        under = (kind != LINES) & (pixels == 0)  # tubes and spheres that the line of sight passes through
        under |= self._drawn_under(view, kind, index, pixels)
        if under.any():
            return int(elements[np.argmin(np.where(under, depth, np.inf))])
        pixels /= view.scale  # the reach counts CSS pixels
        nearest = pixels.min()
        if nearest <= reach:
            return int(elements[np.argmin(np.where(pixels == nearest, depth, np.inf))])
        return None

    def _drawn_under(self, view: ViewPoint, kind: np.ndarray, index: np.ndarray, pixels: np.ndarray) -> np.ndarray:
        """Which of the measured shapes are lines that GL draws on the pixel whose centre is the
        view's point, as ``_line_covers`` tells. Only lines this near the line of sight (``pixels``)
        can be."""
        under = np.zeros(len(kind), dtype=bool)
        centre = np.array([view.x, view.y])
        near = np.flatnonzero((kind == LINES) & (pixels < LINE_WIDTH))
        if near.size:
            first, axis = self._lines[0][index[near]], self._lines[1][index[near]]
            a, b, seen = view.segments_on_screen(first, first + axis)
            under[near[seen]] = _line_covers(a[seen], b[seen], centre)
        return under


def _arrays(points, *values) -> tuple:
    return (np.asarray(points, dtype=float), *(np.asarray(v) for v in values))


def _segments(ends, elements) -> tuple:
    """Segments for the distance tests: first end, axis to the last end, its squared length, elements."""
    ends = np.asarray(ends, dtype=float)
    axis = ends[:, 1] - ends[:, 0]
    return ends[:, 0], axis, np.einsum("ij,ij->i", axis, axis), np.asarray(elements)


def _nearest_on_segments(start, sight, first, axis, length2) -> tuple[np.ndarray, np.ndarray]:
    """Closest points of the line of sight start + s sight (0 <= s <= 1) and of the segments.

    The segments run from ``first`` along ``axis`` (squared length ``length2``); per segment, the
    point on the segment and its distance from the point on the line of sight (Ericson, Real-Time
    Collision Detection, 5.1.9).
    """
    offset = start - first
    sight2 = sight @ sight
    f = np.einsum("ij,ij->i", axis, offset)
    c = offset @ sight
    b = axis @ sight
    denom = sight2 * length2 - b * b  # 0 where a segment is parallel to the line of sight
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(denom > 0, np.clip((b * f - c * length2) / denom, 0.0, 1.0), 0.0)
        t = np.where(length2 > 0, (b * s + f) / length2, 0.0)  # a segment of no length: its point
    # where the nearest point of a segment's line is beyond an end, that end is the nearest point
    s = np.where(t < 0, np.clip(-c / sight2, 0.0, 1.0), np.where(t > 1, np.clip((b - c) / sight2, 0.0, 1.0), s))
    s = np.where(length2 > 0, s, np.clip(-c / sight2, 0.0, 1.0))
    on_segment = first + np.clip(t, 0.0, 1.0)[:, None] * axis
    gap = np.linalg.norm(start + s[:, None] * sight - on_segment, axis=1)
    return on_segment, gap


def _segment_gaps(start, sight, length, first, axis, length2, elements) -> tuple:
    """Lines: the distance of each from the line of sight, and the depth of its nearest point."""
    on_segment, gap = _nearest_on_segments(start, sight, first, axis, length2)
    return elements, gap, (on_segment - start) @ (sight / length)


def _point_gaps(start, sight, length, points, elements) -> tuple:
    """Points: the distance of each from the line of sight, and its depth along it."""
    direction = sight / length
    offset = points - start
    depth = offset @ direction
    return elements, np.linalg.norm(offset - depth[:, None] * direction, axis=1), depth


def _sphere_gaps(start, sight, length, centres, radii, elements) -> tuple:
    """Spheres: their distance from the line of sight (0 where it passes through), and the depth
    where it enters them, or of their centre."""
    elements, off, along = _point_gaps(start, sight, length, centres, elements)
    hit = off <= radii
    entry = along - np.sqrt(np.maximum(radii * radii - off * off, 0.0))
    exit_ = 2 * along - entry
    hit &= exit_ >= 0  # not behind the near end
    return elements, np.where(hit, 0.0, np.maximum(off - radii, 0.0)), np.where(hit, np.maximum(entry, 0.0), along)


def _unit_gaps(start, sight, length, centres, radii, elements) -> tuple:
    """Terminal units' spheres, as ``_sphere_gaps``; one of radius 0 is not drawn, and infinitely far."""
    elements, gap, depth = _sphere_gaps(start, sight, length, centres, radii, elements)
    return elements, np.where(radii > 0, gap, np.inf), depth


def _tube_gaps(start, sight, length, first, axis, length2, elements, radii) -> tuple:
    """Capped cylinders: their distance from the line of sight (0 where it passes through), and the
    depth where it enters them, or of the nearest point of their axis. A line of sight that misses
    one counts from its axis less its radius, as if its ends were round; the overview has a larger
    joint sphere at each end of a tube."""
    direction = sight / length
    entry = _cylinder_entries(start, direction, first, axis, length2, radii)
    hit = np.isfinite(entry)
    on_axis, gap = _nearest_on_segments(start, sight, first, axis, length2)
    depth = (on_axis - start) @ direction
    return elements, np.where(hit, 0.0, np.maximum(gap - radii, 0.0)), np.where(hit, entry, depth)


def _cylinder_entries(start, direction, first, axis, length2, radii) -> np.ndarray:
    """Distance along a ray (unit ``direction``) to where it enters each capped cylinder, inf if it
    does not; 0 if it starts inside one. A cylinder is the part of an infinite one between the
    planes through its ends."""
    offset = start - first
    along = axis @ direction  # the ray's direction along each axis (times the axis length)
    start_along = np.einsum("ij,ij->i", axis, offset)
    # the infinite cylinder: k2 t^2 + 2 k1 t + k0 <= 0
    k2 = length2 - along * along
    k1 = length2 * (offset @ direction) - start_along * along
    k0 = length2 * np.einsum("ij,ij->i", offset, offset) - start_along * start_along - radii * radii * length2
    with np.errstate(divide="ignore", invalid="ignore"):
        parallel = k2 <= 1e-12 * length2
        root = np.sqrt(np.maximum(k1 * k1 - k2 * k0, 0.0))
        missed = ~parallel & (k1 * k1 - k2 * k0 < 0)
        inner = np.where(parallel, np.where(k0 <= 0, -np.inf, np.inf), (-k1 - root) / k2)
        outer = np.where(parallel, np.where(k0 <= 0, np.inf, -np.inf), (-k1 + root) / k2)
        inner[missed] = np.inf
        # between the planes through the ends: 0 <= start_along + t along <= length2
        flat = np.abs(along) <= 1e-12 * np.sqrt(length2)
        between = (start_along >= 0) & (start_along <= length2)
        to_first, to_last = -start_along / along, (length2 - start_along) / along
        slab_in = np.where(flat, np.where(between, -np.inf, np.inf), np.minimum(to_first, to_last))
        slab_out = np.where(flat, np.where(between, np.inf, -np.inf), np.maximum(to_first, to_last))
    enter, leave = np.maximum(inner, slab_in), np.minimum(outer, slab_out)
    entered = (enter <= leave) & (leave >= 0) & (length2 > 0)
    return np.where(entered, np.maximum(enter, 0.0), np.inf)


def _line_covers(first: np.ndarray, last: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Whether lines from ``first`` to ``last`` on the screen (pixels) cover the pixel centred at
    ``centre``, as GL draws them on a multisampled canvas (WebGL's default, which the browser view
    keeps): a rectangle LINE_WIDTH wide along the line between its ends, without caps."""
    along, offset = last - first, centre - first
    length2 = np.einsum("ij,ij->i", along, along)
    with np.errstate(divide="ignore", invalid="ignore"):
        position = np.einsum("ij,ij->i", offset, along) / length2  # 0 at the first end, 1 at the last
        across = np.abs(along[:, 0] * offset[:, 1] - along[:, 1] * offset[:, 0]) / np.sqrt(length2)
    return (length2 > 0) & (position >= 0) & (position <= 1) & (across <= LINE_WIDTH / 2)


def display_ray(renderer, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
    """Line of sight through a display point (pixels from the bottom left): near and far end."""
    ends = []
    for depth in (0.0, 1.0):
        renderer.SetDisplayPoint(float(x), float(y), depth)
        renderer.DisplayToWorld()
        point = np.asarray(renderer.GetWorldPoint(), dtype=float)
        ends.append(point[:3] / point[3] if point[3] else point[:3])
    return ends[0], ends[1]


def click_ray(event: dict, plotter: pv.Plotter) -> tuple[np.ndarray, np.ndarray] | None:
    """Line of sight of a click event from the 3D view, or None if it has none.

    The browser view sends ``ray`` (near and far end). The server-rendered view sends the pixel,
    counted from the bottom left in a canvas of ``size``, for the server's render window.
    """
    if event.get("mode") == "remote":
        position, size = event.get("position") or {}, event.get("size") or (0, 0)
        if "x" not in position or "y" not in position:
            return None
        width, height = plotter.render_window.GetSize()
        scale_x = width / size[0] if size[0] else 1.0
        scale_y = height / size[1] if size[1] else 1.0
        return display_ray(plotter.renderer, position["x"] * scale_x, position["y"] * scale_y)
    ray = event.get("ray")
    if not ray or len(ray) != 2:
        return None
    return np.asarray(ray[0], dtype=float), np.asarray(ray[1], dtype=float)
