"""The overview of a large airway tree: tubes for the thickest airways, lines and dots for the rest.

Drawn whole (``build_geometry``), the 16-generation lung of 90,737 elements takes 29 M points and
49 M triangles: the first view takes minutes, and so does every new coloring. A tree with more than
OVERVIEW_ABOVE elements (``is_large``) is therefore drawn as an overview (``build_overview``):
- tubes: the OVERVIEW_TUBES thickest airways (among equally thick ones, those fewer hops from the
  inlet), drawn as ``build_geometry`` draws airways, with a coarser sphere (OVERVIEW_SPHERE) at
  every node one of them owns; in the 16-generation lung, the airways from 0.30 mm radius up;
- lines: every other airway as a line between its two ends, LINE_WIDTH pixels wide;
- dots: every terminal unit as a dot of POINT_SIZE pixels at the centre of its volume.
Each part keeps, for every one of its points, the element and the position along it (0 at its first
end, 1 at its last), so a quantity over time is drawn as on the whole tree: from the value at an
airway's first end to the value at its last, and a terminal unit in the value at its entrance. A
line's points are its airway's own two ends, at positions exactly 0 and 1, so that the browser
interpolates from the one value to the other exactly.
"""

from dataclasses import dataclass

import numpy as np
import pyvista as pv

from lungscope.views.coloring import element_positions
from lungscope.views.geometry import (
    SPHERE_SCALE,
    TUBE_SIDES,
    Nodes,
    _cylinders,
    _spheres,
    mesh_nodes,
    surface,
    tube_radii,
    unit_centres,
    unit_mask,
)
from lungscope.views.lung_shape import Tree, analyse_tree

OVERVIEW_ABOVE = 2_000  # trees with more elements are drawn as an overview
OVERVIEW_TUBES = 1_024  # airways drawn as tubes
OVERVIEW_SPHERE = (16, 12)  # joint spheres of the tubes: points around and from pole to pole
LINE_WIDTH = 1  # pixels: the other airways
POINT_SIZE = 5  # pixels: the terminal units, square dots that stay visible on a large screen


@dataclass
class OverviewPart:
    """One part of the overview: what is drawn, and the element and position of each of its points."""

    mesh: pv.PolyData  # every cell carries element_index, the element it shows
    element: np.ndarray  # per point: the element it belongs to
    position: np.ndarray  # per point: 0 at the element's first end, 1 at its last


@dataclass
class Overview:
    """The overview of a large tree; a part is None where the tree has nothing to draw in it."""

    tubes: OverviewPart | None  # cylinders of the tube airways, spheres at their nodes; with normals
    lines: OverviewPart | None  # one LINE cell per other airway, between its own two points
    dots: OverviewPart | None  # one VERTEX cell per terminal unit, at the centre of its volume
    is_tube: np.ndarray  # per element: whether it is one of the tubes
    nodes: Nodes  # the mesh's nodes (mesh_nodes with tube_radii)
    radii: np.ndarray  # per element: tube_radii


def is_large(mesh: pv.UnstructuredGrid) -> bool:
    """Whether a mesh is drawn as an overview: more than OVERVIEW_ABOVE elements, all of them lines.

    Only meshes of 2-point LINE cells; a mesh of poly-lines is drawn whole.
    """
    return mesh.n_cells > OVERVIEW_ABOVE and _two_point_lines(mesh)


def _two_point_lines(mesh: pv.UnstructuredGrid) -> bool:
    return mesh.n_cells > 0 and bool(np.all(mesh.celltypes == pv.CellType.LINE))


def hops_from(nodes: Nodes, start: int) -> np.ndarray:
    """Hops from node ``start`` to every element: 0 for the elements at it, 1 for the next, ...

    A breadth-first search over the elements' ends (``nodes.ends``), one ring of nodes at a time.
    Elements that cannot be reached from ``start`` get -1.
    """
    ends = nodes.ends.ravel()  # entry 2 e + k: the node at end k of element e
    order = np.argsort(ends, kind="stable")  # the entries, grouped by node
    first = np.searchsorted(ends[order], np.arange(len(nodes.positions) + 1))  # each node's group
    element, far = order // 2, ends[order ^ 1]  # per entry: its element, the node at its other end
    hops = np.full(len(nodes.ends), -1)
    reached = np.zeros(len(nodes.positions), dtype=bool)
    reached[start] = True
    ring, level = np.array([start]), 0
    while ring.size:
        count = first[ring + 1] - first[ring]
        entries = np.repeat(first[ring] - np.cumsum(count) + count, count) + np.arange(count.sum())
        entries = entries[hops[element[entries]] < 0]  # the elements not reached before
        hops[element[entries]] = level
        ring = np.unique(far[entries])
        ring = ring[~reached[ring]]
        reached[ring] = True
        level += 1
    return hops


def tube_order(airways: np.ndarray, radii: np.ndarray, hops: np.ndarray | None = None) -> np.ndarray:
    """The airways in the order they become tubes: the thickest first.

    Among equally thick airways (all of them in a mesh without radii), the fewer ``hops`` from the
    inlet (per element, see ``hops_from``) the earlier; airways the inlet does not reach come last.
    Without ``hops``, and between airways that are equal in both, the element order decides.
    """
    if hops is None:
        return airways[np.argsort(-radii[airways], kind="stable")]
    away = np.where(hops[airways] >= 0, hops[airways], np.iinfo(np.int64).max)
    return airways[np.lexsort((away, -radii[airways]))]  # the last key sorts first


def build_overview(
    mesh: pv.UnstructuredGrid, tree: Tree | None = None, max_tubes: int = OVERVIEW_TUBES
) -> Overview:
    """The overview of a mesh of 2-point LINE cells: max_tubes airways as tubes, lines, dots.

    ``tree`` is the mesh's ``analyse_tree`` if it is at hand; without it, the mesh is analysed. The
    tubes are the thickest airways, those nearest the tree's inlet first among equally thick ones
    (``tube_order``); for a mesh that is not a tree, the element order decides between them. A
    joint sphere belongs to the thickest element at its node, as in ``build_geometry``; only the
    nodes that tubes own get one.
    """
    if not _two_point_lines(mesh):
        raise ValueError("an overview is drawn of meshes of LINE cells only")
    if tree is None:
        tree = analyse_tree(mesh)
    mesh = mesh.copy()
    mesh.cell_data["element_index"] = np.arange(mesh.n_cells)
    radii = tube_radii(mesh)
    is_unit = unit_mask(mesh)
    nodes = mesh_nodes(mesh, radii)
    hops = hops_from(nodes, tree.inlet_node) if tree is not None else None
    is_tube = np.zeros(mesh.n_cells, dtype=bool)
    is_tube[tube_order(np.flatnonzero(~is_unit), radii, hops)[:max_tubes]] = True
    ends = np.asarray(mesh.points, dtype=float)[np.asarray(mesh.cell_connectivity).reshape(-1, 2)]
    return Overview(
        tubes=_tubes(mesh, radii, nodes, is_tube),
        lines=_lines(ends, np.flatnonzero(~is_tube & ~is_unit)),
        dots=_dots(nodes, np.flatnonzero(is_unit)),
        is_tube=is_tube,
        nodes=nodes,
        radii=radii,
    )


def overview_note(overview: Overview) -> str | None:
    """For the legend: what the overview draws as lines and as dots; None if it draws neither.

    Every airway thinner than the thinnest tube is drawn as a line, so the note names that radius,
    rounded down to 4 significant digits (a few lines can be as thick as the thinnest tube, where
    equally thick airways meet the cut). Where no line is thinner than the tubes (all airways
    equally thick, as in a mesh without radii), it counts the tubes instead.
    """
    ending = ", terminal units as dots." if overview.dots is not None else "."
    if overview.lines is None:
        return "Terminal units are drawn as dots." if overview.dots is not None else None
    tubes = overview.radii[overview.is_tube]
    if not tubes.size:
        return f"All airways are drawn as lines{ending}"
    cut = tubes.min()
    if overview.radii[overview.lines.element].min() < cut:
        scale = 10.0 ** (3 - np.floor(np.log10(cut)))  # 4 significant digits
        return f"Airways of radius under {np.floor(cut * scale) / scale:.4g} are drawn as lines{ending}"
    return f"Airways other than the {tubes.size:,} tubes are drawn as lines{ending}"


def _tubes(mesh: pv.UnstructuredGrid, radii: np.ndarray, nodes: Nodes, is_tube: np.ndarray) -> OverviewPart | None:
    """The tube airways' cylinders, and a sphere at every node one of them owns; with point normals.

    The normals are those of smooth shading (``add_mesh(..., smooth_shading=True)`` takes them over),
    computed once, here.
    """
    airways = np.flatnonzero(is_tube)
    if airways.size == 0:
        return None
    pieces = [_cylinders(mesh.extract_cells(airways), radii, TUBE_SIDES)]
    joints = is_tube[nodes.owner]
    if joints.any():
        owner = nodes.owner[joints]
        pieces.append(_spheres(nodes.positions[joints], SPHERE_SCALE * radii[owner], owner, OVERVIEW_SPHERE))
    tubes = surface(pv.merge(pieces, merge_points=False)).compute_normals(cell_normals=False)
    return OverviewPart(tubes, *element_positions(tubes, mesh))


def _lines(ends: np.ndarray, airways: np.ndarray) -> OverviewPart | None:
    """One line per airway between its own two points: its first and its last end (``ends``)."""
    if airways.size == 0:
        return None
    count = airways.size
    cells = np.column_stack([np.full(count, 2), np.arange(2 * count).reshape(-1, 2)]).ravel()
    lines = pv.PolyData(ends[airways].reshape(-1, 3), lines=cells)
    lines.cell_data["element_index"] = airways
    return OverviewPart(lines, np.repeat(airways, 2), np.tile([0.0, 1.0], count))


def _dots(nodes: Nodes, units: np.ndarray) -> OverviewPart | None:
    """One dot per terminal unit, at the centre of its volume (``unit_centres``)."""
    if units.size == 0:
        return None
    cells = np.column_stack([np.ones_like(units), np.arange(units.size)]).ravel()
    dots = pv.PolyData(unit_centres(nodes, units), verts=cells)
    dots.cell_data["element_index"] = units
    return OverviewPart(dots, units.copy(), np.zeros(units.size))
