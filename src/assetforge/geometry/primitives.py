"""Parametric primitive generators with analytic world-scale UVs, seams, and sharp edges.

All primitives are constructed right-handed, Y-up, meters, CCW outward winding,
resting centered at origin (unless `base_at_zero=True`).
"""

from __future__ import annotations

import math

import numpy as np

from assetforge.core.types import mat4_translate
from assetforge.geometry.editable_mesh import EditableMesh, edge_key


def segments_from_chord_error(radius: float, chord_error: float = 0.004, min_seg: int = 8, max_seg: int = 128) -> int:
    """Compute segment count n >= pi / arccos(1 - e / r) so curves stay consistent across scales."""
    r = max(float(radius), 1e-4)
    e = min(max(float(chord_error), 1e-5), r * 0.5)
    cos_val = max(-1.0, min(1.0, 1.0 - e / r))
    denom = max(math.acos(cos_val), 1e-4)
    n = int(math.ceil(math.pi / denom))
    return max(min_seg, min(max_seg, n))


def make_box(
    size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    *,
    base_at_zero: bool = False,
) -> EditableMesh:
    """Axis-aligned box with 6 clean UV charts (world-scale meters) and sharp edges."""
    sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    positions = np.array(
        [
            [-hx, -hy, hz],  # 0 front-bl
            [hx, -hy, hz],  # 1 front-br
            [hx, hy, hz],  # 2 front-tr
            [-hx, hy, hz],  # 3 front-tl
            [-hx, -hy, -hz],  # 4 back-bl
            [hx, -hy, -hz],  # 5 back-br
            [hx, hy, -hz],  # 6 back-tr
            [-hx, hy, -hz],  # 7 back-tl
        ],
        dtype=np.float32,
    )
    # CCW outward faces
    faces = [
        [0, 1, 2, 3],  # +Z front
        [5, 4, 7, 6],  # -Z back
        [1, 5, 6, 2],  # +X right
        [4, 0, 3, 7],  # -X left
        [3, 2, 6, 7],  # +Y top
        [4, 5, 1, 0],  # -Y bottom
    ]
    corner_uvs = [
        [(0.0, 0.0), (sx, 0.0), (sx, sy), (0.0, sy)],
        [(0.0, 0.0), (sx, 0.0), (sx, sy), (0.0, sy)],
        [(0.0, 0.0), (sz, 0.0), (sz, sy), (0.0, sy)],
        [(0.0, 0.0), (sz, 0.0), (sz, sy), (0.0, sy)],
        [(0.0, 0.0), (sx, 0.0), (sx, sz), (0.0, sz)],
        [(0.0, 0.0), (sx, 0.0), (sx, sz), (0.0, sz)],
    ]
    all_edges: set[tuple[int, int]] = set()
    for ring in faces:
        for i in range(len(ring)):
            all_edges.add(edge_key(ring[i], ring[(i + 1) % len(ring)]))

    mesh = EditableMesh(
        positions=positions,
        faces=faces,
        corner_uvs=corner_uvs,
        sharp_edges=set(all_edges),
        seam_edges=set(all_edges),
        face_attrs={"chart_id": np.arange(6, dtype=np.int32)},
    )
    if base_at_zero:
        mesh.apply_transform(mat4_translate(0.0, hy, 0.0))
    return mesh


def make_beveled_box(
    size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    bevel: float = 0.02,
    segments: int = 2,
    *,
    base_at_zero: bool = False,
) -> EditableMesh:
    """Create a box with real beveled edges using the Tier-1 bevel_edges operator.

    Re-projects onto 6 clean box-UV charts (instead of 26 fragmented chamfer/corner islands)
    for dramatically higher atlas texel density and zero micro-seam bleeding.
    """
    from assetforge.geometry.topology_ops import bevel_edges
    from assetforge.geometry.uv_ops import box_project_uvs

    box = make_box(size=size, base_at_zero=base_at_zero)
    max_b = min(size) * 0.42
    b = max(0.0, min(float(bevel), max_b))
    if b < 1e-5:
        return box
    m = bevel_edges(box, width=b, segments=max(1, int(segments)), angle_min_deg=45.0)
    return box_project_uvs(m, tile_size_m=1.0)


def make_plane_grid(
    size: tuple[float, float] = (1.0, 1.0),
    subdivs: tuple[int, int] = (4, 4),
) -> EditableMesh:
    """Subdivided horizontal XZ plane facing +Y."""
    sx, sz = float(size[0]), float(size[1])
    nx, nz = max(1, int(subdivs[0])), max(1, int(subdivs[1]))
    xs = np.linspace(-sx * 0.5, sx * 0.5, nx + 1, dtype=np.float32)
    zs = np.linspace(-sz * 0.5, sz * 0.5, nz + 1, dtype=np.float32)
    verts = []
    for j in range(nz + 1):
        for i in range(nx + 1):
            verts.append([xs[i], 0.0, zs[j]])
    faces = []
    uvs = []
    stride = nx + 1
    for j in range(nz):
        for i in range(nx):
            v0 = j * stride + i
            v1 = v0 + 1
            v2 = v0 + stride + 1
            v3 = v0 + stride
            # CCW facing +Y when viewed from above (+Y): (x0,z0)->(x0,z1)->(x1,z1)->(x1,z0)
            faces.append([v0, v3, v2, v1])
            u0, u1 = (i / nx) * sx, ((i + 1) / nx) * sx
            w0, w1 = (j / nz) * sz, ((j + 1) / nz) * sz
            uvs.append([(u0, w0), (u0, w1), (u1, w1), (u1, w0)])
    return EditableMesh(
        positions=np.asarray(verts, dtype=np.float32),
        faces=faces,
        corner_uvs=uvs,
        face_attrs={"chart_id": np.zeros(len(faces), dtype=np.int32)},
    )


def make_lathe(
    profile: list[tuple[float, float]],
    segments: int | None = None,
    *,
    chord_error: float = 0.004,
    cap_top: bool = True,
    cap_bottom: bool = True,
    base_at_zero: bool = False,
) -> EditableMesh:
    """Revolve a 2D (radius, y) profile around the +Y axis with analytic cylindrical UVs.

    Profile points should progress bottom-to-top (increasing y).
    """
    if len(profile) < 2:
        raise ValueError("Lathe profile requires at least 2 (radius, y) points")
    max_r = max(abs(float(r)) for r, _ in profile)
    segs = int(segments) if segments is not None else segments_from_chord_error(max_r, chord_error, min_seg=12, max_seg=96)
    segs = max(6, segs)

    # Compute cumulative arc-length along profile for distortion-free V coordinate
    arc_v = [0.0]
    for i in range(1, len(profile)):
        dr = float(profile[i][0] - profile[i - 1][0])
        dy = float(profile[i][1] - profile[i - 1][1])
        arc_v.append(arc_v[-1] + math.hypot(dr, dy))
    circumf = 2.0 * math.pi * max(max_r, 1e-3)

    positions: list[list[float]] = []
    ring_indices: list[list[int]] = []
    for r_raw, y_raw in profile:
        r = max(0.0, float(r_raw))
        y = float(y_raw)
        ring: list[int] = []
        for s in range(segs):
            # Angle increasing CCW viewed from +Y -> (cos(a), y, -sin(a)) gives outward normal when marching upward
            a = 2.0 * math.pi * (s / segs)
            ring.append(len(positions))
            positions.append([r * math.cos(a), y, -r * math.sin(a)])
        ring_indices.append(ring)

    faces: list[list[int]] = []
    uvs: list[list[tuple[float, float]]] = []
    chart_ids: list[int] = []
    seam_edges: set[tuple[int, int]] = set()
    sharp_edges: set[tuple[int, int]] = set()

    for pi in range(len(profile) - 1):
        r0 = ring_indices[pi]
        r1 = ring_indices[pi + 1]
        v0 = arc_v[pi]
        v1 = arc_v[pi + 1]
        if profile[pi][0] < 1e-5 and profile[pi + 1][0] < 1e-5:
            continue
        for s in range(segs):
            sn = (s + 1) % segs
            u0 = (s / segs) * circumf
            u1 = ((s + 1) / segs) * circumf
            faces.append([r0[s], r0[sn], r1[sn], r1[s]])
            uvs.append([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
            chart_ids.append(0)
            if s == 0:
                seam_edges.add(edge_key(r0[s], r1[s]))

    # Bottom cap (facing -Y)
    if cap_bottom and profile[0][0] > 1e-5:
        r_bot = float(profile[0][0])
        y_bot = float(profile[0][1])
        c_idx = len(positions)
        positions.append([0.0, y_bot, 0.0])
        ring = ring_indices[0]
        for s in range(segs):
            sn = (s + 1) % segs
            a0 = 2.0 * math.pi * (s / segs)
            a1 = 2.0 * math.pi * ((s + 1) / segs)
            # Facing -Y: reversed around ring
            faces.append([ring[sn], ring[s], c_idx])
            uvs.append(
                [
                    (r_bot * math.cos(a1) + r_bot, r_bot * math.sin(a1) + r_bot),
                    (r_bot * math.cos(a0) + r_bot, r_bot * math.sin(a0) + r_bot),
                    (r_bot, r_bot),
                ]
            )
            chart_ids.append(1)
            ek = edge_key(ring[s], ring[sn])
            sharp_edges.add(ek)
            seam_edges.add(ek)

    # Top cap (facing +Y)
    if cap_top and profile[-1][0] > 1e-5:
        r_top = float(profile[-1][0])
        y_top = float(profile[-1][1])
        c_idx = len(positions)
        positions.append([0.0, y_top, 0.0])
        ring = ring_indices[-1]
        for s in range(segs):
            sn = (s + 1) % segs
            a0 = 2.0 * math.pi * (s / segs)
            a1 = 2.0 * math.pi * ((s + 1) / segs)
            faces.append([ring[s], ring[sn], c_idx])
            uvs.append(
                [
                    (r_top * math.cos(a0) + r_top, -r_top * math.sin(a0) + r_top),
                    (r_top * math.cos(a1) + r_top, -r_top * math.sin(a1) + r_top),
                    (r_top, r_top),
                ]
            )
            chart_ids.append(2)
            ek = edge_key(ring[s], ring[sn])
            sharp_edges.add(ek)
            seam_edges.add(ek)

    mesh = EditableMesh(
        positions=np.asarray(positions, dtype=np.float32),
        faces=faces,
        corner_uvs=uvs,
        sharp_edges=sharp_edges,
        seam_edges=seam_edges,
        face_attrs={"chart_id": np.asarray(chart_ids, dtype=np.int32)},
    )
    mesh.ensure_outward_winding()
    if base_at_zero:
        b = mesh.bounds()
        mesh.apply_transform(mat4_translate(0.0, -float(b.min_pt[1]), 0.0))
    return mesh


def make_cylinder(
    radius: float = 0.5,
    height: float = 1.0,
    segments: int | None = None,
    *,
    radius_top: float | None = None,
    chord_error: float = 0.004,
    cap_top: bool = True,
    cap_bottom: bool = True,
    base_at_zero: bool = False,
) -> EditableMesh:
    rt = float(radius if radius_top is None else radius_top)
    rb = float(radius)
    hh = float(height) * 0.5
    profile = [(rb, -hh), (rt, hh)]
    return make_lathe(
        profile,
        segments=segments,
        chord_error=chord_error,
        cap_top=cap_top,
        cap_bottom=cap_bottom,
        base_at_zero=base_at_zero,
    )


def make_cone(
    radius: float = 0.5,
    height: float = 1.0,
    segments: int | None = None,
    *,
    chord_error: float = 0.004,
    base_at_zero: bool = False,
) -> EditableMesh:
    return make_cylinder(
        radius=radius,
        radius_top=0.002,
        height=height,
        segments=segments,
        chord_error=chord_error,
        cap_top=True,
        cap_bottom=True,
        base_at_zero=base_at_zero,
    )


def make_sphere(
    radius: float = 0.5,
    segments: int | None = None,
    rings: int | None = None,
    *,
    chord_error: float = 0.006,
    base_at_zero: bool = False,
) -> EditableMesh:
    segs = int(segments) if segments is not None else segments_from_chord_error(radius, chord_error, min_seg=12, max_seg=64)
    rgs = int(rings) if rings is not None else max(8, segs // 2)
    profile = []
    for i in range(rgs + 1):
        theta = -math.pi * 0.5 + math.pi * (i / rgs)
        # Keep tiny non-zero poles so quads stay well-behaved
        r = max(radius * math.cos(theta), 1e-4)
        y = radius * math.sin(theta)
        profile.append((r, y))
    return make_lathe(profile, segments=segs, cap_top=True, cap_bottom=True, base_at_zero=base_at_zero)


def make_torus(
    major_radius: float = 0.5,
    minor_radius: float = 0.08,
    major_segments: int | None = None,
    minor_segments: int | None = None,
    *,
    chord_error: float = 0.004,
) -> EditableMesh:
    """Horizontal torus lying in the XZ plane around the +Y axis."""
    R = max(float(major_radius), 1e-3)
    r = max(float(minor_radius), 1e-4)
    maj = int(major_segments) if major_segments is not None else segments_from_chord_error(R + r, chord_error, min_seg=16, max_seg=96)
    min_s = int(minor_segments) if minor_segments is not None else segments_from_chord_error(r, chord_error, min_seg=8, max_seg=36)

    positions = []
    for i in range(maj):
        u = 2.0 * math.pi * (i / maj)
        cu, su = math.cos(u), math.sin(u)
        for j in range(min_s):
            v = 2.0 * math.pi * (j / min_s)
            cv, sv = math.cos(v), math.sin(v)
            rad = R + r * cv
            positions.append([rad * cu, r * sv, -rad * su])

    circ_maj = 2.0 * math.pi * R
    circ_min = 2.0 * math.pi * r
    faces = []
    uvs = []
    seams: set[tuple[int, int]] = set()
    for i in range(maj):
        inext = (i + 1) % maj
        u0, u1 = (i / maj) * circ_maj, ((i + 1) / maj) * circ_maj
        for j in range(min_s):
            jnext = (j + 1) % min_s
            v0, v1 = (j / min_s) * circ_min, ((j + 1) / min_s) * circ_min
            a = i * min_s + j
            b = inext * min_s + j
            c = inext * min_s + jnext
            d = i * min_s + jnext
            faces.append([a, b, c, d])
            uvs.append([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
            if i == 0:
                seams.add(edge_key(a, d))
            if j == 0:
                seams.add(edge_key(a, b))

    mesh = EditableMesh(
        positions=np.asarray(positions, dtype=np.float32),
        faces=faces,
        corner_uvs=uvs,
        seam_edges=seams,
        face_attrs={"chart_id": np.zeros(len(faces), dtype=np.int32)},
    )
    mesh.ensure_outward_winding()
    return mesh


def make_extrude_polygon_2d(
    polygon_xy: list[tuple[float, float]],
    depth: float = 0.2,
    *,
    centered: bool = True,
) -> EditableMesh:
    """Extrude a CCW 2D polygon (in XY plane) along Z by `depth`."""
    if len(polygon_xy) < 3:
        raise ValueError("polygon_xy needs >= 3 points")
    n = len(polygon_xy)
    z0 = -depth * 0.5 if centered else 0.0
    z1 = depth * 0.5 if centered else depth

    # Check 2D signed area to enforce CCW
    area = 0.0
    for i in range(n):
        x0, y0 = polygon_xy[i]
        x1, y1 = polygon_xy[(i + 1) % n]
        area += x0 * y1 - x1 * y0
    pts = list(polygon_xy) if area >= 0 else list(reversed(polygon_xy))

    positions = []
    for x, y in pts:
        positions.append([float(x), float(y), z0])
    for x, y in pts:
        positions.append([float(x), float(y), z1])

    faces: list[list[int]] = []
    uvs: list[list[tuple[float, float]]] = []
    chart_ids: list[int] = []
    sharp: set[tuple[int, int]] = set()
    seams: set[tuple[int, int]] = set()

    # Front (+Z)
    front_ring = [n + i for i in range(n)]
    faces.append(front_ring)
    uvs.append([(float(x), float(y)) for x, y in pts])
    chart_ids.append(0)

    # Back (-Z)
    back_ring = list(reversed(range(n)))
    faces.append(back_ring)
    uvs.append([(float(pts[i][0]), float(pts[i][1])) for i in back_ring])
    chart_ids.append(1)

    # Side walls
    arc = 0.0
    for i in range(n):
        j = (i + 1) % n
        seg_len = math.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1])
        a, b, c, d = i, j, n + j, n + i
        faces.append([a, b, c, d])
        uvs.append([(arc, 0.0), (arc + seg_len, 0.0), (arc + seg_len, depth), (arc, depth)])
        chart_ids.append(2)
        sharp.add(edge_key(a, b))
        sharp.add(edge_key(c, d))
        seams.add(edge_key(a, b))
        seams.add(edge_key(c, d))
        arc += seg_len

    mesh = EditableMesh(
        positions=np.asarray(positions, dtype=np.float32),
        faces=faces,
        corner_uvs=uvs,
        sharp_edges=sharp,
        seam_edges=seams,
        face_attrs={"chart_id": np.asarray(chart_ids, dtype=np.int32)},
    )
    mesh.ensure_outward_winding()
    return mesh
