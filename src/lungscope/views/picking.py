"""Which element a click in the 3D view hits.

A tree drawn whole is hit where the line of sight first meets its drawn cells (``ElementPicker``).
The overview of a large tree (see ``overview``) draws most airways as lines one pixel wide and the
terminal units as dots of two pixels, too thin to be hit by a line of sight. ``TreePicker``
therefore counts how far the shapes are from the line of sight in pixels of the view: it takes the
front-most element drawn under the pointer, else the nearest one within PICK_PIXELS.

The browser view (local rendering) reports the line of sight through the clicked pixel when it
drew something there; for the server-rendered view it is computed here from the server's camera
(``click_ray``), and so it is for a click on nothing, from where the pointer was in the view
(``camera_ray``). Only the geometry handed to a picker can be hit, so the lung surface drawn around
the tree never hides an element.
"""

from collections.abc import Iterable

import numpy as np
import pyvista as pv
from vtkmodules.vtkCommonCore import reference
from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator

from lungscope.views.geometry import SPHERE_SCALE
from lungscope.views.overview import LINE_WIDTH, POINT_SIZE, Overview

TOLERANCE = 1e-6  # for the line-cell intersection tests
PICK_PIXELS = 4  # pixels: with nothing drawn under the pointer, the nearest element this near is picked


class ElementPicker:
    """Finds the element under a click; pieces carry ``element_index`` per cell (build_geometry)."""

    def __init__(self, pieces: dict[str, pv.PolyData | None]) -> None:
        self._pieces = {}
        for name, piece in pieces.items():
            if piece is None or piece.n_cells == 0:
                continue
            locator = vtkStaticCellLocator()
            locator.SetDataSet(piece)
            locator.BuildLocator()
            self._pieces[name] = (locator, np.asarray(piece.cell_data["element_index"]))

    def pick(self, near, far, pieces: Iterable[str] | None = None) -> int | None:
        """Element of the first cell on the line from ``near`` to ``far`` (world coordinates).

        Only the named pieces (all by default) can be hit; None if the line misses them.
        """
        names = list(self._pieces) if pieces is None else [name for name in pieces if name in self._pieces]
        start, stop = [float(v) for v in near], [float(v) for v in far]
        best, first = None, np.inf
        for name in names:
            locator, element = self._pieces[name]
            t, cell = reference(0.0), reference(-1)
            hit = locator.IntersectWithLine(start, stop, TOLERANCE, t, [0.0] * 3, [0.0] * 3, reference(0), cell)
            if hit and float(t) < first:
                best, first = int(element[int(cell)]), float(t)
        return best


class TreePicker:
    """Finds the element under a click on the overview of a large tree, from its shapes, in numpy.

    The shapes are those the overview draws: a capped cylinder for each tube airway, a sphere at
    each of their joints (which belongs to the element that owns the joint), a line segment for
    each other airway and a point for each terminal unit. ``tubes`` are given as (ends (n, 2, 3),
    radii, elements), ``spheres`` as (centres, radii, elements), ``lines`` as (ends (n, 2, 3),
    elements) and ``dots`` as (points, elements); None where there are none. Tubes, spheres and
    lines are the "airways", dots the "units". A pick measures every shape at once, so it takes the
    same time however far the view is zoomed in.
    """

    def __init__(self, tubes=None, spheres=None, lines=None, dots=None) -> None:
        self._tubes = None
        if tubes is not None:
            ends, radii, elements = tubes
            self._tubes = (*_segments(ends, elements), np.asarray(radii, dtype=float))
        self._spheres = None if spheres is None else _arrays(*spheres)
        self._lines = None if lines is None else _segments(*lines)
        self._dots = None if dots is None else _arrays(*dots)

    @classmethod
    def of(cls, overview: Overview) -> "TreePicker":
        """The picker of the shapes an overview draws."""
        nodes, radii = overview.nodes, overview.radii
        tubes = np.flatnonzero(overview.is_tube)
        joints = np.flatnonzero(overview.is_tube[nodes.owner])
        owner = nodes.owner[joints]
        lines, dots = overview.lines, overview.dots
        return cls(
            tubes=(nodes.positions[nodes.ends[tubes]], radii[tubes], tubes) if tubes.size else None,
            spheres=(nodes.positions[joints], SPHERE_SCALE * radii[owner], owner) if joints.size else None,
            lines=(np.reshape(lines.mesh.points, (-1, 2, 3)), lines.element[0::2]) if lines else None,
            dots=(dots.mesh.points, dots.element) if dots else None,
        )

    def pick(
        self, near, far, parts: Iterable[str] | None = None, pixel=(0.0, 0.0), reach: float = PICK_PIXELS
    ) -> int | None:
        """The element under the line of sight from ``near`` to ``far`` (world coordinates).

        ``pixel`` is the size of a pixel of the view in world units at ``near`` and at ``far``
        (``pixel_sizes``); a shape's distance from the line of sight counts in pixels at the
        shape's own depth, and a shape that the line passes through is 0 pixels away. The
        front-most element drawn under the pointer is taken: a tube or joint sphere that the line
        passes through, a line within half its width (LINE_WIDTH), a dot within half its size
        (POINT_SIZE). If there is none, the nearest element within ``reach`` pixels is taken (the
        front-most of equally near ones), else None. Only the named parts can be hit ("airways",
        "units"; all by default), and only between ``near`` and ``far``. With pixels of size 0
        only shapes the line passes through are found.
        """
        names = {"airways", "units"} if parts is None else set(parts)
        start = np.asarray(near, dtype=float)
        sight = np.asarray(far, dtype=float) - start
        length = float(np.linalg.norm(sight))
        if not length > 0:
            return None
        # per kind of shape: elements, gap in world units, depth along the line of sight, and how far
        # its drawing reaches from the line or point it shows, in pixels
        measured = []
        if "airways" in names:
            if self._tubes is not None:
                measured.append((*_tube_gaps(start, sight, length, *self._tubes), 0.0))
            if self._spheres is not None:
                measured.append((*_sphere_gaps(start, sight, length, *self._spheres), 0.0))
            if self._lines is not None:
                measured.append((*_segment_gaps(start, sight, length, *self._lines), LINE_WIDTH / 2))
        if "units" in names and self._dots is not None:
            measured.append((*_point_gaps(start, sight, length, *self._dots), POINT_SIZE / 2))
        if not measured:
            return None
        elements, gap, depth = (np.concatenate([kind[k] for kind in measured]) for k in range(3))
        drawn = np.concatenate([np.full(len(kind[0]), kind[3]) for kind in measured])
        size = pixel[0] + (pixel[1] - pixel[0]) * depth / length  # of a pixel at each shape's depth
        with np.errstate(divide="ignore", invalid="ignore"):
            pixels = np.where(gap > 0, gap / size, 0.0)
        pixels[~((depth >= 0) & (depth <= length))] = np.inf  # only shapes between near and far
        under = pixels <= drawn
        if under.any():
            return int(elements[np.argmin(np.where(under, depth, np.inf))])
        nearest = pixels.min()
        if nearest <= reach:
            return int(elements[np.argmin(np.where(pixels == nearest, depth, np.inf))])
        return None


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
    """Dots: the distance of each from the line of sight, and its depth along it."""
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


def pixel_sizes(camera, near, far, height: float) -> tuple[float, float]:
    """The size of a pixel of a view ``height`` pixels high, in world units, at ``near`` and at ``far``.

    In a perspective view a pixel grows with the depth from the camera (along its viewing
    direction), in parallel projection it is the same everywhere.
    """
    if camera.GetParallelProjection():
        size = 2.0 * camera.GetParallelScale() / height
        return size, size
    per_depth = 2.0 * np.tan(np.radians(camera.GetViewAngle()) / 2.0) / height
    eye, direction = np.asarray(camera.GetPosition()), np.asarray(camera.GetDirectionOfProjection())
    near_depth, far_depth = (max(0.0, float((np.asarray(end, dtype=float) - eye) @ direction)) for end in (near, far))
    return per_depth * near_depth, per_depth * far_depth


def display_ray(renderer, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
    """Line of sight through a display point (pixels from the bottom left): near and far end."""
    ends = []
    for depth in (0.0, 1.0):
        renderer.SetDisplayPoint(float(x), float(y), depth)
        renderer.DisplayToWorld()
        point = np.asarray(renderer.GetWorldPoint(), dtype=float)
        ends.append(point[:3] / point[3] if point[3] else point[:3])
    return ends[0], ends[1]


def camera_ray(camera, x: float, y: float, width: float, height: float) -> tuple[np.ndarray, np.ndarray]:
    """Line of sight from ``camera`` through a point of a view: near and far end.

    ``x`` and ``y`` count pixels from the top left of the view, which is ``width`` x ``height``
    pixels large, as the page reports where a pointer is (CSS pixels, see ``add_scene_view``).
    The ends lie on the camera's clipping planes, as those of ``display_ray`` do on a render
    window of the view's size; the server's render window, whatever its size, plays no part.
    """
    matrix = camera.GetCompositeProjectionTransformMatrix(width / height, 0.0, 1.0)
    to_world = np.linalg.inv([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
    view_x, view_y = 2.0 * x / width - 1.0, 1.0 - 2.0 * y / height
    ends = to_world @ np.array([[view_x, view_x], [view_y, view_y], [0.0, 1.0], [1.0, 1.0]])
    near, far = (ends[:3] / ends[3]).T
    return near, far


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
