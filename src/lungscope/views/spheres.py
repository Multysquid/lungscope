"""Terminal units as spheres whose size follows their expansion V/V₀.

Each terminal unit is drawn as a sphere that hangs on the tip of its airway: it touches the tip and
lies along the unit's element, toward the unit's free (alveolar) end (``unit_anchors``), as a sphere
of the unit's reference volume does in a PneumoGen tree. Its radius follows the unit's expansion at
the shown time step (``SphereSizes``), so the spheres grow and shrink as the lung breathes.

The GPU draws every sphere from one template (``vtkGlyph3DMapper``): the browser gets one point per
unit with its tip, direction, radius and color, and a new time step sends it only the new radii and
colors. The colors are mapped here, through the coloring's lookup table (``sphere_colors``), and
reach the browser as RGB, which it draws as they are (see ``updates.glyph_mapper_serializer``).

Many units are drawn with coarser templates, and the server's is coarser than the browser's: the
browser's GPU draws 30,000 round spheres in a few milliseconds, but the server draws them only in
server rendering, on the CPU (llvmpipe), where they took about a second per frame. The mapper
draws the server's template and carries the browser's (``browser_glyph``).
"""

from dataclasses import dataclass

import numpy as np
import pyvista as pv
import vtkmodules.vtkRenderingOpenGL2  # noqa: F401  (vtkGlyph3DMapper() makes the OpenGL mapper only once this is loaded)
from scipy.spatial import KDTree
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonCore import VTK_COLOR_MODE_MAP_SCALARS, VTK_RGB
from vtkmodules.vtkRenderingCore import vtkGlyph3DMapper

from lungscope.analysis import TimeQuantity
from lungscope.views.coloring import RANGE_QUANTILES, SOLID_COLOR
from lungscope.views.geometry import Nodes, unit_centres

RADIUS_ARRAY = "sphere_radius"  # the point arrays of the spheres: radius,
DIRECTION_ARRAY = "sphere_direction"  # unit vector from the airway tip toward the unit's free end,
COLOR_ARRAY = "sphere_color"  # and RGB color
LARGEST = 0.45  # the largest radius, relative to the median distance between neighbouring units' free ends
SMALLEST = 0.3  # the smallest radius, relative to the largest
SIZE_QUANTILES = RANGE_QUANTILES  # the expansion the sizes span: these quantiles of all runs at all time steps
RESOLUTION = (24, 16)  # the template sphere: points around and from pole to pole
MANY_UNITS = 2_000  # more terminal units than this are drawn with coarser templates, drawn as often as there are units:
COARSE_RESOLUTION = (12, 8)  # the browser's (round on a GPU),
SERVER_RESOLUTION = (6, 4)  # and the server's, for server rendering on the CPU (24 triangles instead of 144)
BROWSER_GLYPH = "browser_glyph"  # the attribute of a glyph mapper that holds the browser's template


def unit_anchors(nodes: Nodes, units: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where each terminal unit's sphere hangs: the tip of its airway, and the direction to its free end.

    The tip is the unit's inner end, the one that is not free (a free end belongs to this element
    alone), as in ``unit_centres``; where neither or both ends are free, its first end. The
    directions are unit vectors; a unit of no length points along x.
    """
    degree = np.bincount(nodes.ends.ravel(), minlength=len(nodes.positions))
    first, last = nodes.ends[units].T
    flipped = (degree[first] == 1) & (degree[last] != 1)  # only the first end is free
    tips = nodes.positions[np.where(flipped, last, first)]
    along = nodes.positions[np.where(flipped, first, last)] - tips
    length = np.linalg.norm(along, axis=1)
    directions = np.tile([1.0, 0.0, 0.0], (len(units), 1))
    some = length > 0
    directions[some] = along[some] / length[some, None]
    return tips, directions


def largest_radius(nodes: Nodes, units: np.ndarray) -> float:
    """The radius of the largest spheres: LARGEST times the median distance from a unit's free end
    (``unit_centres``) to the nearest other one, so that neighbours touch only at their largest.

    Without a neighbour at a distance (a single unit, or all at one place), LARGEST times the
    median length of the units, or 1 where they have none.
    """
    centres = unit_centres(nodes, units)
    if len(units) > 1:
        distance, _ = KDTree(centres).query(centres, k=2)
        apart = distance[:, 1][distance[:, 1] > 0]
        if apart.size:
            return LARGEST * float(np.median(apart))
    ends = nodes.positions[nodes.ends[units]]
    lengths = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    lengths = lengths[lengths > 0]
    return LARGEST * (float(np.median(lengths)) if lengths.size else 1.0)


@dataclass(frozen=True, eq=False)
class SphereSizes:
    """How large each terminal unit's sphere is drawn: from SMALLEST to 1 times ``largest``.

    The radius grows linearly with the unit's expansion V/V₀ from ``lo`` to ``hi``: the values between
    the quantiles SIZE_QUANTILES of every run at every time step, the same for every step and sample,
    so that a sphere grows and shrinks as its unit breathes and a size means the same expansion
    everywhere. Values beyond them take the end sizes, and a unit without expansion (NaN) the
    smallest. Without an expansion (``quantity`` None) every sphere has the middle size.
    """

    largest: float
    units: np.ndarray  # the terminal units, by element
    quantity: TimeQuantity | None = None  # the mean expansion, with every run's as members
    lo: float = np.nan
    hi: float = np.nan

    @classmethod
    def of(cls, largest: float, units: np.ndarray, quantity: TimeQuantity | None) -> "SphereSizes":
        """The sizes of ``units`` from ``quantity`` (its start, and its members where it has them)."""
        units = np.asarray(units)
        if quantity is None:
            return cls(largest, units)
        values = quantity.start[:, units] if quantity.members is None else quantity.members[:, :, units]
        finite = values[np.isfinite(values)]
        if not finite.size:
            return cls(largest, units)
        lo, hi = np.quantile(finite, SIZE_QUANTILES)
        return cls(largest, units, quantity, float(lo), float(hi))

    @property
    def follow_expansion(self) -> bool:
        """Whether the sizes follow the expansion (else every sphere has the middle size)."""
        return self.quantity is not None

    def expansion(self, step: int, run: int | None = None) -> np.ndarray:
        """Each unit's expansion at time step ``step``: the mean, or that of the run at position ``run``."""
        quantity = self.quantity
        if run is None or quantity.members is None or not 0 <= run < len(quantity.members):
            return quantity.start[step, self.units]
        return quantity.members[run, step, self.units]

    def radii(self, step: int, run: int | None = None) -> np.ndarray:
        """Each unit's radius at time step ``step``: from the mean expansion, or from that of the run
        at position ``run`` (None: the mean)."""
        if self.quantity is None:
            return np.full(len(self.units), self.largest * (1.0 + SMALLEST) / 2)
        values = np.asarray(self.expansion(step, run), dtype=float)
        if self.hi > self.lo:
            with np.errstate(invalid="ignore"):
                share = np.clip((values - self.lo) / (self.hi - self.lo), 0.0, 1.0)
        else:
            share = np.full(values.shape, 0.5)
        share = np.where(np.isfinite(values), share, 0.0)
        return self.largest * (SMALLEST + (1.0 - SMALLEST) * share)


def sphere_colors(table: pv.LookupTable | None, values: np.ndarray | None, count: int) -> np.ndarray:
    """RGB per sphere, (count, 3) unsigned chars: ``values`` through ``table``, NaN in its NaN color;
    SOLID_COLOR without a table."""
    if table is None or values is None:
        return np.tile(np.asarray(pv.Color(SOLID_COLOR).int_rgb, dtype=np.uint8), (count, 1))
    table.Build()  # brings the table's special colors, such as the NaN color, up to date for mapping
    values = numpy_to_vtk(np.ascontiguousarray(values, dtype=float), deep=True)
    return vtk_to_numpy(table.MapScalars(values, VTK_COLOR_MODE_MAP_SCALARS, -1, VTK_RGB)).reshape(-1, 3).copy()


def browser_glyph(mapper: vtkGlyph3DMapper) -> pv.PolyData:
    """The template the browser draws for a glyph mapper: the one the mapper carries for it, else the
    one the mapper draws on the server."""
    glyph = getattr(mapper, BROWSER_GLYPH, None)
    return mapper.GetInputDataObject(1, 0) if glyph is None else glyph


def _template(theta: int, phi: int) -> pv.PolyData:
    """A sphere of radius 1 that touches the origin and lies along x, ``theta`` points around and
    ``phi`` from pole to pole: scaled by a radius and turned to a unit's direction, it touches the
    unit's tip. Its poles lie on x, so that a coarse one touches the tip too; its normals make it
    look smooth."""
    return pv.Sphere(
        radius=1.0, center=(1.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0), theta_resolution=theta, phi_resolution=phi
    )


class UnitSpheres:
    """The terminal units' spheres, drawn by the GPU from one template sphere (see above).

    ``points`` holds one point per unit, at its airway's tip, with the point arrays RADIUS_ARRAY,
    DIRECTION_ARRAY and COLOR_ARRAY; ``actor`` draws them. ``glyph`` is the template the browser
    draws; with more than MANY_UNITS units the server draws a coarser one. ``resize`` and ``paint``
    set new radii and colors, each as a new array: the browser caches arrays by a hash of their
    content, and the server answers from the array object the hash was made for, so an array must
    not change after it was sent.
    """

    def __init__(self, nodes: Nodes, units: np.ndarray, largest: float) -> None:
        self.elements = np.asarray(units)
        self.tips, self.directions = unit_anchors(nodes, self.elements)
        self.largest = float(largest)
        count = len(self.elements)
        self.points = pv.PolyData(self.tips)
        self.points.point_data[DIRECTION_ARRAY] = self.directions
        self.radii = np.full(count, self.largest)
        self.points.point_data[RADIUS_ARRAY] = self.radii
        self.colors = sphere_colors(None, None, count)
        self.points.point_data[COLOR_ARRAY] = self.colors
        many = count > MANY_UNITS
        self.glyph = _template(*(COARSE_RESOLUTION if many else RESOLUTION))  # the browser's template
        mapper = vtkGlyph3DMapper()
        mapper.SetInputData(self.points)
        mapper.SetSourceData(_template(*SERVER_RESOLUTION) if many else self.glyph)
        setattr(mapper, BROWSER_GLYPH, self.glyph)
        mapper.SetScaleArray(RADIUS_ARRAY)
        mapper.SetScaleModeToScaleByMagnitude()
        mapper.SetScaleFactor(1.0)
        mapper.SetOrientationArray(DIRECTION_ARRAY)
        mapper.SetOrientationModeToDirection()
        mapper.OrientOn()
        mapper.SetScalarModeToUsePointFieldData()
        mapper.SelectColorArray(COLOR_ARRAY)
        mapper.SetColorModeToDefault()  # unsigned chars are colors
        mapper.ScalarVisibilityOn()
        self.mapper = mapper
        self.actor = pv.Actor(mapper=mapper)

    def resize(self, radii: np.ndarray) -> bool:
        """Draw the spheres with these radii (0 hides one); returns whether they changed."""
        radii = np.asarray(radii, dtype=float)
        if np.array_equal(radii, self.radii):
            return False
        self.radii = radii.copy()
        self.points.point_data[RADIUS_ARRAY] = self.radii
        return True

    def paint(self, colors: np.ndarray) -> bool:
        """Draw the spheres in these colors (RGB per sphere, see ``sphere_colors``); returns whether they changed."""
        colors = np.asarray(colors, dtype=np.uint8)
        if np.array_equal(colors, self.colors):
            return False
        self.colors = colors.copy()
        self.points.point_data[COLOR_ARRAY] = self.colors
        return True

    def centres(self, radii: np.ndarray | None = None) -> np.ndarray:
        """The spheres' centres, at the drawn radii or at ``radii``: a radius from the tip."""
        radii = self.radii if radii is None else np.asarray(radii, dtype=float)
        return self.tips + radii[:, None] * self.directions

    def bounds(self) -> tuple[float, ...]:
        """The bounds (x_min, x_max, y_min, y_max, z_min, z_max) of the spheres at their largest."""
        centres = self.centres(np.full(len(self.elements), self.largest))
        low, high = centres.min(axis=0) - self.largest, centres.max(axis=0) + self.largest
        return tuple(np.column_stack([low, high]).ravel())
