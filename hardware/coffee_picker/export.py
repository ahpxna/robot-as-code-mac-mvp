"""Export coffee-picker CAD into fabrication geometry, drawings, and purchasing lists."""

from __future__ import annotations

import csv
import math
import re
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cadquery as cq
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Rectangle
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Cylinder, GeomAbs_Plane
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_HLRToShape, HLRBRep_Algo
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

from .common import DENSITY, Part

POSE = {
    "lift": (0.0, 0.0, 900.0),
    "side": (0.0, 0.0, 900.0),
    "reach": (0.0, 0.0, 900.0),
    "roll": (0.0, 0.0, 900.0),
}

PROCESS_COLORS = {
    "tube": (0.40, 0.47, 0.55),
    "laser": (0.80, 0.37, 0.24),
    "sheet": (0.30, 0.62, 0.76),
    "profile": (0.70, 0.72, 0.76),
    "machined": (0.35, 0.65, 0.43),
    "print": (0.72, 0.45, 0.75),
    "bought": (0.85, 0.70, 0.30),
}

SCALES = (1, 2, 5, 10, 20)
A4_LANDSCAPE = (297.0, 210.0)
A3_LANDSCAPE = (420.0, 297.0)
GEOMETRY_TOL = 1e-5
HOLE_TOL = 1e-3


@dataclass(frozen=True)
class Hole:
    """Represent a cylindrical bore independently of CAD metadata."""

    axis: str
    diameter: float
    centre: tuple[float, float, float]


@dataclass(frozen=True)
class Plate:
    """Hold the actual planar outline and its manufacturing orientation."""

    part: Part
    face: cq.Face
    thickness: float
    normal: np.ndarray
    origin: np.ndarray
    x_axis: np.ndarray
    y_axis: np.ndarray


@dataclass(frozen=True)
class Projection:
    """Keep visible and hidden geometry separate for workshop drawings."""

    name: str
    direction: tuple[float, float, float]
    x_axis: tuple[float, float, float]
    y_axis: tuple[float, float, float]


VIEWS = (
    Projection("FRONT", (0, -1, 0), (1, 0, 0), (0, 0, 1)),
    Projection("TOP", (0, 0, 1), (1, 0, 0), (0, 1, 0)),
    Projection("RIGHT", (1, 0, 0), (0, 1, 0), (0, 0, 1)),
)


def _shape(part: Part) -> cq.Shape:
    """Require a real solid so exporters cannot silently use a compound envelope."""

    solids = part.solid.solids().vals()
    if len(solids) != 1:
        raise ValueError(f"{part.id}: expected exactly one solid, found {len(solids)}")
    solid = solids[0]
    if not solid.isValid() or solid.Volume() <= GEOMETRY_TOL:
        raise ValueError(f"{part.id}: invalid or empty solid")
    return solid


def _safe_name(value: str) -> str:
    """Keep workshop filenames portable across operating systems."""

    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "unnamed"


def _vector(value: cq.Vector) -> np.ndarray:
    return np.array((value.x, value.y, value.z), dtype=float)


def _unit(value: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(value))
    if length <= GEOMETRY_TOL:
        raise ValueError("Cannot normalize a zero-length direction")
    return value / length


def _bounds(shape: cq.Shape) -> tuple[np.ndarray, np.ndarray]:
    bb = shape.BoundingBox()
    return (
        np.array((bb.xmin, bb.ymin, bb.zmin)),
        np.array((bb.xmax, bb.ymax, bb.zmax)),
    )


def _quantity(part: Part) -> int:
    """Each Part is one physical piece; repeated IDs are counted in the BOM."""

    return 1


def _finish(part: Part) -> str:
    if part.material == "steel":
        return "Powder coat"
    if part.material == "aluminium":
        return "Anodised or bare"
    if part.process == "print":
        return "As printed"
    return "As supplied" if part.process == "bought" else "Deburr"


def _export_step(shape: cq.Shape | cq.Assembly, path: Path) -> None:
    """Export native B-rep geometry rather than a triangulated approximation."""

    cq.exporters.export(shape, str(path), exportType="STEP")


def _fuse(shapes: list[cq.Shape]) -> cq.Shape:
    """Unite weldment members while preserving disconnected members if necessary."""

    if not shapes:
        raise ValueError("Cannot export an empty weldment")
    result = shapes[0].wrapped
    for shape in shapes[1:]:
        operation = BRepAlgoAPI_Fuse(result, shape.wrapped)
        operation.Build()
        if not operation.IsDone():
            raise ValueError("Weldment boolean union failed")
        result = operation.Shape()
    return cq.Shape(result)


def _assembly(parts: list[Part]) -> cq.Assembly:
    """Lift moving groups to the specified neutral assembly pose."""

    assembly = cq.Assembly(name="coffee_picker")
    for part in parts:
        offset = POSE.get(part.group, (0.0, 0.0, 0.0))
        color = PROCESS_COLORS[part.process]
        assembly.add(
            _shape(part),
            name=part.id,
            loc=cq.Location(cq.Vector(*offset)),
            color=cq.Color(*color),
        )
    return assembly


def _export_steps(parts: list[Part], out: Path) -> dict[str, list[Part]]:
    """Write every physical piece and every named welded fabrication."""

    folder = out / "step"
    folder.mkdir(parents=True, exist_ok=True)

    weldments: dict[str, list[Part]] = defaultdict(list)
    for part in parts:
        _export_step(_shape(part), folder / f"{_safe_name(part.id)}.step")
        if part.weldment:
            weldments[part.weldment].append(part)

    for name, members in sorted(weldments.items()):
        merged = _fuse([_shape(member) for member in members])
        _export_step(merged, folder / f"{_safe_name(name)}.step")

    _export_step(_assembly(parts), folder / "assembly.step")
    return dict(weldments)


def _surface(face: cq.Face) -> BRepAdaptor_Surface:
    return BRepAdaptor_Surface(face.wrapped)


def _plane_normal(face: cq.Face) -> np.ndarray:
    adaptor = _surface(face)
    if adaptor.GetType() != GeomAbs_Plane:
        raise ValueError("Face is not planar")
    return _unit(_vector(cq.Vector(adaptor.Plane().Axis().Direction().XYZ())))


def _parallel(a: np.ndarray, b: np.ndarray, tol: float = 1e-5) -> bool:
    return abs(float(np.dot(_unit(a), _unit(b)))) >= 1.0 - tol


def _plate(part: Part) -> Plate | None:
    """Accept only constant-thickness plates with planar opposing faces."""

    if part.process not in ("laser", "sheet"):
        return None

    shape = _shape(part)
    planar = [face for face in shape.Faces() if _surface(face).GetType() == GeomAbs_Plane]
    if len(planar) < 2:
        return None

    face = max(planar, key=lambda item: item.Area())
    normal = _plane_normal(face)
    origin = _vector(face.Center())

    candidates = []
    for other in planar:
        if other is face or not _parallel(normal, _plane_normal(other)):
            continue
        separation = abs(float(np.dot(_vector(other.Center()) - origin, normal)))
        if separation > GEOMETRY_TOL:
            candidates.append((separation, other))

    if not candidates:
        return None

    thickness = min(value for value, _ in candidates)
    if part.thickness is not None and abs(thickness - part.thickness) > 0.05:
        return None

    vertices = np.array([_vector(vertex.Center()) for vertex in shape.Vertices()])
    distances = (vertices - origin) @ normal
    if abs(float(np.ptp(distances)) - thickness) > 0.05:
        return None

    levels = np.minimum(abs(distances), abs(distances + thickness))
    levels = np.minimum(levels, abs(distances - thickness))
    if np.any(levels > 0.05):
        return None

    for surface_face in shape.Faces():
        kind = _surface(surface_face).GetType()
        if kind == GeomAbs_Plane:
            side_normal = _plane_normal(surface_face)
            if not _parallel(side_normal, normal):
                if abs(float(np.dot(side_normal, normal))) > 1e-4:
                    return None
        elif kind == GeomAbs_Cylinder:
            direction = _vector(cq.Vector(_surface(surface_face).Cylinder().Axis().Direction().XYZ()))
            if not _parallel(direction, normal):
                return None
        else:
            return None

    reference = np.eye(3)[int(np.argmin(np.abs(normal)))]
    x_axis = _unit(np.cross(reference, normal))
    y_axis = _unit(np.cross(normal, x_axis))

    return Plate(part, face, thickness, normal, origin, x_axis, y_axis)


def _flatten(plate: Plate) -> cq.Shape:
    """Transform the manufacturing face into the global XY plane at true size."""

    matrix = np.column_stack((plate.x_axis, plate.y_axis, plate.normal))
    origin = plate.origin
    transform = gp_Trsf()
    transform.SetValues(
        float(matrix[0, 0]), float(matrix[1, 0]), float(matrix[2, 0]), -float(np.dot(plate.x_axis, origin)),
        float(matrix[0, 1]), float(matrix[1, 1]), float(matrix[2, 1]), -float(np.dot(plate.y_axis, origin)),
        float(matrix[0, 2]), float(matrix[1, 2]), float(matrix[2, 2]), -float(np.dot(plate.normal, origin)),
    )
    return plate.face.transformShape(cq.Matrix(transform))


def _edge_points(edge: cq.Edge, deflection: float = 0.05) -> np.ndarray:
    """Discretize curved OCC edges without replacing straight edges unnecessarily."""

    adaptor = BRepAdaptor_Curve(edge.wrapped)
    sampler = GCPnts_QuasiUniformDeflection(adaptor, deflection)
    if sampler.IsDone() and sampler.NbPoints() >= 2:
        return np.array([
            (sampler.Value(i).X(), sampler.Value(i).Y(), sampler.Value(i).Z())
            for i in range(1, sampler.NbPoints() + 1)
        ])
    return np.array([_vector(edge.startPoint()), _vector(edge.endPoint())])


def _plate_signature(plate: Plate) -> tuple:
    """Compare mirrored flat patterns using geometry rather than part identifiers."""

    face = _flatten(plate)
    area = round(face.Area(), 3)
    edges = tuple(sorted(round(edge.Length(), 3) for edge in face.Edges()))

    holes = []
    centroid = _vector(face.Center())
    for wire in face.innerWires():
        centre = _vector(wire.Center())
        holes.append((round(centre[0] - centroid[0], 2), round(centre[1] - centroid[1], 2)))
    holes.sort()

    return area, edges, tuple(holes)


def _congruent(left: Plate, right: Plate) -> bool:
    """Allow reflection when checking whether handed plates share a cutting file."""

    if abs(left.thickness - right.thickness) > 0.05:
        return False

    a = _plate_signature(left)
    b = _plate_signature(right)
    if a[:2] != b[:2]:
        return False

    if len(a[2]) != len(b[2]):
        return False

    points_a = np.array(a[2]).reshape(-1, 2)
    points_b = np.array(b[2]).reshape(-1, 2)
    if not len(points_a):
        return True

    for flip_x in (-1, 1):
        for flip_y in (-1, 1):
            transformed = points_b * (flip_x, flip_y)
            transformed = transformed[np.lexsort((transformed[:, 1], transformed[:, 0]))]
            target = points_a[np.lexsort((points_a[:, 1], points_a[:, 0]))]
            if np.allclose(target, transformed, atol=0.03):
                return True
    return False


def _export_dxf_face(plate: Plate, path: Path) -> None:
    """Use CadQuery's DXF exporter on the flattened planar boundary."""

    flat = _flatten(plate)
    edges = cq.Workplane("XY").newObject(list(flat.Edges()))
    cq.exporters.export(edges, str(path), exportType="DXF")


def _export_dxfs(parts: list[Part], out: Path) -> None:
    """Report unsuitable sheet geometry rather than issuing misleading cut files."""

    folder = out / "dxf"
    folder.mkdir(parents=True, exist_ok=True)
    plates: dict[str, Plate] = {}

    for part in parts:
        if part.process not in ("laser", "sheet"):
            continue
        plate = _plate(part)
        if plate is None:
            warnings.warn(f"{part.id}: not a flat constant-thickness plate; DXF skipped", stacklevel=2)
            continue
        plates[part.id] = plate

    exported: set[str] = set()
    for part in parts:
        if part.id not in plates or part.id in exported:
            continue

        plate = plates[part.id]
        quantity = 1
        stem = part.id
        match = re.fullmatch(r"(.+)_([LR])", part.id)

        if match:
            opposite = "R" if match.group(2) == "L" else "L"
            partner_id = f"{match.group(1)}_{opposite}"
            partner = plates.get(partner_id)
            if partner is not None and partner.part.material == part.material:
                if _congruent(plate, partner):
                    quantity = 2
                    stem = match.group(1)
                    exported.add(partner_id)

        exported.add(part.id)
        thickness = f"{plate.thickness:g}"
        filename = f"{stem}_{part.material}_{thickness}mm_x{quantity}.dxf"
        _export_dxf_face(plate, folder / _safe_name(filename))


def _cylinder_holes(shape: cq.Shape) -> list[Hole]:
    """Identify concave axial bores from cylindrical surface geometry."""

    holes: list[Hole] = []
    axes = np.eye(3)
    labels = "xyz"

    for face in shape.Faces():
        adaptor = _surface(face)
        if adaptor.GetType() != GeomAbs_Cylinder:
            continue

        cylinder = adaptor.Cylinder()
        direction = _unit(_vector(cq.Vector(cylinder.Axis().Direction().XYZ())))
        index = int(np.argmax(np.abs(direction)))
        if not _parallel(direction, axes[index]):
            continue

        radius = float(cylinder.Radius())
        if radius <= GEOMETRY_TOL:
            continue

        try:
            normal = _vector(face.normalAt())
            point = _vector(face.Center())
            axis_point = np.array((
                cylinder.Axis().Location().X(),
                cylinder.Axis().Location().Y(),
                cylinder.Axis().Location().Z(),
            ))
            radial = point - axis_point
            radial -= np.dot(radial, direction) * direction
            if np.linalg.norm(radial) <= GEOMETRY_TOL:
                continue
            if np.dot(normal, radial) >= -HOLE_TOL:
                continue
        except (ValueError, RuntimeError):
            continue

        centre = np.array((
            cylinder.Axis().Location().X(),
            cylinder.Axis().Location().Y(),
            cylinder.Axis().Location().Z(),
        ))
        bounds_min, bounds_max = _bounds(shape)
        centre[index] = (bounds_min[index] + bounds_max[index]) / 2

        hole = Hole(labels[index], radius * 2, tuple(float(value) for value in centre))
        if not any(
            old.axis == hole.axis
            and abs(old.diameter - hole.diameter) < HOLE_TOL
            and np.linalg.norm(np.array(old.centre) - centre) < HOLE_TOL
            for old in holes
        ):
            holes.append(hole)

    return sorted(holes, key=lambda hole: (hole.axis, hole.diameter, hole.centre))


def _project(point: np.ndarray, view: Projection) -> np.ndarray:
    return np.array((np.dot(point, view.x_axis), np.dot(point, view.y_axis)))


def _hlr_edges(shape: cq.Shape, view: Projection) -> tuple[list[cq.Edge], list[cq.Edge]]:
    """Run OCC hidden-line removal for the selected orthographic view."""

    direction = gp_Dir(*view.direction)
    x_axis = gp_Dir(*view.x_axis)
    projector = HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), direction, x_axis))

    algorithm = HLRBRep_Algo()
    algorithm.Add(shape.wrapped)
    algorithm.Projector(projector)
    algorithm.Update()
    algorithm.Hide()

    result = HLRBRep_HLRToShape(algorithm)

    def collect(compound) -> list[cq.Edge]:
        if compound.IsNull():
            return []
        found = []
        explorer = TopExp_Explorer(compound, TopAbs_EDGE)
        while explorer.More():
            found.append(cq.Edge(explorer.Current()))
            explorer.Next()
        return found

    visible = collect(result.VCompound()) + collect(result.Rg1LineVCompound())
    hidden = collect(result.HCompound()) + collect(result.Rg1LineHCompound())
    return visible, hidden


def _draw_projection(ax, shape: cq.Shape, view: Projection) -> tuple[np.ndarray, np.ndarray]:
    """Draw projected visible contours solid and hidden contours dashed."""

    visible, hidden = _hlr_edges(shape, view)
    points_all = []

    for edges, linestyle, width in ((hidden, (0, (3, 2)), 0.35), (visible, "-", 0.7)):
        for edge in edges:
            points = _edge_points(edge)
            projected = np.array([_project(point, view) for point in points])
            if len(projected) < 2:
                continue
            ax.plot(projected[:, 0], projected[:, 1], color="black", lw=width, ls=linestyle)
            points_all.extend(projected)

    bounds_min, bounds_max = _bounds(shape)
    corners = np.array([
        (x, y, z)
        for x in (bounds_min[0], bounds_max[0])
        for y in (bounds_min[1], bounds_max[1])
        for z in (bounds_min[2], bounds_max[2])
    ])
    projected_corners = np.array([_project(point, view) for point in corners])
    return projected_corners.min(axis=0), projected_corners.max(axis=0)


def _dimension(ax, start: float, end: float, position: float, horizontal: bool) -> None:
    """Place dimension arrows outside the projected object envelope."""

    if abs(end - start) <= GEOMETRY_TOL:
        return

    if horizontal:
        p1, p2 = (start, position), (end, position)
        ax.plot([start, start], [position - 3, position + 3], color="black", lw=0.35)
        ax.plot([end, end], [position - 3, position + 3], color="black", lw=0.35)
        text_position = ((start + end) / 2, position + 4)
    else:
        p1, p2 = (position, start), (position, end)
        ax.plot([position - 3, position + 3], [start, start], color="black", lw=0.35)
        ax.plot([position - 3, position + 3], [end, end], color="black", lw=0.35)
        text_position = (position - 4, (start + end) / 2)

    arrow = FancyArrowPatch(p1, p2, arrowstyle="<->", mutation_scale=6, lw=0.5, color="black")
    ax.add_patch(arrow)
    ax.text(
        *text_position,
        f"{abs(end - start):.1f}",
        fontsize=5,
        ha="center",
        va="bottom",
        rotation=0 if horizontal else 90,
    )


def _draw_view(ax, shape: cq.Shape, view: Projection, scale: int) -> None:
    minimum, maximum = _draw_projection(ax, shape, view)
    _dimension(ax, minimum[0], maximum[0], minimum[1] - 10, True)
    _dimension(ax, minimum[1], maximum[1], minimum[0] - 10, False)

    centre = (minimum + maximum) / 2
    ax.set_xlim(centre[0] - 110 * scale / 2, centre[0] + 110 * scale / 2)
    ax.set_ylim(centre[1] - 105 * scale / 2, centre[1] + 105 * scale / 2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"{view.name}  1:{scale}", fontsize=7, loc="left")


def _choose_scale(shape: cq.Shape, page: tuple[float, float]) -> int:
    """Select the largest permitted drawing scale that fits three views."""

    minimum, maximum = _bounds(shape)
    dimensions = maximum - minimum
    projected = (
        (dimensions[0], dimensions[2]),
        (dimensions[0], dimensions[1]),
        (dimensions[1], dimensions[2]),
    )
    usable_width = (page[0] - 28) / 3 - 24
    usable_height = page[1] * 0.48 - 24

    for scale in SCALES:
        if all(width / scale <= usable_width and height / scale <= usable_height
               for width, height in projected):
            return scale
    return SCALES[-1]


def _hole_table(holes: list[Hole], shape: cq.Shape, view: Projection) -> list[list[str]]:
    """Locate bores relative to the lower-left projected bounding corner."""

    minimum, maximum = _bounds(shape)
    corners = np.array([
        _project(np.array((x, y, z)), view)
        for x in (minimum[0], maximum[0])
        for y in (minimum[1], maximum[1])
        for z in (minimum[2], maximum[2])
    ])
    lower_left = corners.min(axis=0)

    rows = []
    for hole in holes:
        if abs(np.dot(np.eye(3)["xyz".index(hole.axis)], view.direction)) < 0.99:
            continue
        position = _project(np.array(hole.centre), view) - lower_left
        rows.append([
            f"Ø{hole.diameter:.2f}",
            f"{position[0]:.2f}",
            f"{position[1]:.2f}",
            view.name,
        ])
    return rows


def _title_block(ax, identifier: str, name: str, material: str, size: str,
                 quantity: int, mass: float, scale: int, finish: str) -> None:
    """Place fabrication identity and general tolerances on every sheet."""

    ax.axis("off")
    rows = [
        ("ID", identifier),
        ("NAME", name),
        ("MATERIAL", material),
        ("THICKNESS / LENGTH", size),
        ("QUANTITY", str(quantity)),
        ("MASS", f"{mass:.3f} kg"),
        ("SCALE", f"1:{scale}"),
        ("TOLERANCE", "ISO 2768-m"),
        ("FINISH", finish),
    ]
    table = ax.table(
        cellText=[[label, value] for label, value in rows],
        colWidths=[0.35, 0.65],
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(6)
    table.scale(1, 1.2)


def _drawing(shape: cq.Shape, path: Path, identifier: str, name: str,
             material: str, size: str, quantity: int, mass: float,
             finish: str, page: tuple[float, float]) -> None:
    """Generate an orthographic manufacturing sheet with a bore schedule."""

    scale = _choose_scale(shape, page)
    fig = plt.figure(figsize=(page[0] / 25.4, page[1] / 25.4))
    grid = fig.add_gridspec(
        2, 3,
        height_ratios=[1.5, 1],
        left=0.035,
        right=0.98,
        top=0.94,
        bottom=0.05,
        hspace=0.25,
        wspace=0.2,
    )

    for index, view in enumerate(VIEWS):
        ax = fig.add_subplot(grid[0, index])
        _draw_view(ax, shape, view, scale)

    holes = _cylinder_holes(shape)
    hole_rows = []
    for view in VIEWS:
        hole_rows.extend(_hole_table(holes, shape, view))

    ax_holes = fig.add_subplot(grid[1, :2])
    ax_holes.axis("off")
    ax_holes.set_title("HOLE SCHEDULE — mm FROM VIEW LOWER LEFT", fontsize=7, loc="left")

    if hole_rows:
        table = ax_holes.table(
            cellText=hole_rows,
            colLabels=["DIAMETER", "X", "Y", "VIEW"],
            loc="upper center",
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(5)
        table.scale(1, 1.05)
    else:
        ax_holes.text(0.02, 0.8, "No axial cylindrical bores", fontsize=7)

    ax_title = fig.add_subplot(grid[1, 2])
    _title_block(ax_title, identifier, name, material, size, quantity, mass, scale, finish)

    with PdfPages(path) as pdf:
        pdf.savefig(fig)
    plt.close(fig)


def _export_drawings(parts: list[Part], weldments: dict[str, list[Part]], out: Path) -> None:
    """Exclude purchased envelopes and issue larger sheets for weldments."""

    folder = out / "drawings"
    folder.mkdir(parents=True, exist_ok=True)

    for part in parts:
        if part.process == "bought":
            continue
        size = (
            f"{part.thickness:g} mm"
            if part.thickness is not None
            else f"{part.length:g} mm" if part.length is not None else "As modelled"
        )
        _drawing(
            _shape(part),
            folder / f"{_safe_name(part.id)}.pdf",
            part.id,
            part.name,
            part.material,
            size,
            _quantity(part),
            part.kg,
            _finish(part),
            A4_LANDSCAPE,
        )

    for name, members in sorted(weldments.items()):
        shape = _fuse([_shape(part) for part in members])
        mass = sum(part.kg for part in members)
        materials = ", ".join(sorted({part.material for part in members}))
        _drawing(
            shape,
            folder / f"{_safe_name(name)}.pdf",
            name,
            f"Weldment {name}",
            materials,
            "Welded assembly",
            1,
            mass,
            "Finish after welding",
            A3_LANDSCAPE,
        )


def _stock_section(part: Part) -> tuple[str, float]:
    """Infer the stock cross-section from the two shortest bounding dimensions."""

    minimum, maximum = _bounds(_shape(part))
    dimensions = np.sort(maximum - minimum)
    length = part.length if part.length is not None else float(dimensions[-1])
    section = f"{dimensions[0]:.1f} x {dimensions[1]:.1f} mm"
    return section, length


def _write_csv(path: Path, headers: list[str], rows: list[list[object]]) -> None:
    """Write predictable UTF-8 workshop lists without locale-dependent formatting."""

    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def _export_lists(parts: list[Part], out: Path) -> None:
    """Keep stock cutting requirements separate from the complete parts BOM."""

    cut_rows = []
    bom_rows = []

    for part in parts:
        quantity = _quantity(part)
        mass = part.kg
        bom_rows.append([
            part.id,
            part.name,
            part.process,
            part.material,
            quantity,
            f"{mass:.6f}",
            f"{mass * quantity:.6f}",
            part.note,
        ])

        if part.process in ("tube", "profile"):
            section, length = _stock_section(part)
            cut_rows.append([
                part.id,
                section,
                f"{length:.2f}",
                quantity,
                f"{mass * quantity:.6f}",
            ])

    _write_csv(
        out / "cut_list.csv",
        ["id", "section", "length_mm", "qty", "kg"],
        cut_rows,
    )
    _write_csv(
        out / "bom.csv",
        ["id", "name", "process", "material", "qty", "kg_each", "kg_total", "note"],
        bom_rows,
    )


def export_all(parts: list[Part], out: Path) -> None:
    """Produce the complete workshop handoff from validated CAD parts."""

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    identifiers = [part.id for part in parts]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Part IDs must be unique")

    for part in parts:
        _shape(part)

    weldments = _export_steps(parts, out)
    _export_dxfs(parts, out)
    _export_drawings(parts, weldments, out)
    _export_lists(parts, out)
