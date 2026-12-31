"""Parametric 3D curves (Bezier, Catmull-Rom, B-Spline) and Parallel-Transport Tube Sweeps.

Uses Bishop / parallel-transport frames rather than Frenet frames so swept handles,
pipes, and curved rails never twist or flip at inflection points.
"""

from __future__ import annotations

import math

import numpy as np

from assetforge.core.types import CurveData, Profile2D
from assetforge.geometry.editable_mesh import EditableMesh, edge_key


def eval_cubic_bezier(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, samples: int = 16
) -> np.ndarray:
    """Evaluate cubic Bezier curve via de Casteljau subdivision."""
    ts = np.linspace(0.0, 1.0, max(2, int(samples)), dtype=np.float64)
    pts = np.zeros((len(ts), 3), dtype=np.float32)
    p0, p1, p2, p3 = (np.asarray(p, dtype=np.float64) for p in (p0, p1, p2, p3))
    for i, t in enumerate(ts):
        q0 = (1.0 - t) * p0 + t * p1
        q1 = (1.0 - t) * p1 + t * p2
        q2 = (1.0 - t) * p2 + t * p3
        r0 = (1.0 - t) * q0 + t * q1
        r1 = (1.0 - t) * q1 + t * q2
        pts[i] = ((1.0 - t) * r0 + t * r1).astype(np.float32)
    return pts


def eval_catmull_rom(control_points: np.ndarray, samples_per_seg: int = 8, alpha: float = 0.5) -> np.ndarray:
    """Centripetal Catmull-Rom spline passing strictly through control points."""
    cp = np.asarray(control_points, dtype=np.float64)
    if len(cp) < 2:
        raise ValueError("Catmull-Rom needs at least 2 control points")
    if len(cp) == 2:
        t = np.linspace(0.0, 1.0, max(2, samples_per_seg))[:, None]
        return ((1.0 - t) * cp[0] + t * cp[1]).astype(np.float32)

    # Duplicate/reflect endpoint tangents
    first = 2.0 * cp[0] - cp[1]
    last = 2.0 * cp[-1] - cp[-2]
    ext = np.vstack([first, cp, last])

    out: list[np.ndarray] = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]

        def tj(ti: float, a: np.ndarray, b: np.ndarray) -> float:
            d = float(np.linalg.norm(b - a))
            return ti + max(d, 1e-6) ** alpha

        t0 = 0.0
        t1 = tj(t0, p0, p1)
        t2 = tj(t1, p1, p2)
        t3 = tj(t2, p2, p3)
        n_s = max(2, int(samples_per_seg))
        ts = np.linspace(t1, t2, n_s if i == len(ext) - 3 else n_s - 1, endpoint=(i == len(ext) - 3))
        for t in ts:
            a1 = ((t1 - t) / (t1 - t0)) * p0 + ((t - t0) / (t1 - t0)) * p1
            a2 = ((t2 - t) / (t2 - t1)) * p1 + ((t - t1) / (t2 - t1)) * p2
            a3 = ((t3 - t) / (t3 - t2)) * p2 + ((t - t2) / (t3 - t2)) * p3
            b1 = ((t2 - t) / (t2 - t0)) * a1 + ((t - t0) / (t2 - t0)) * a2
            b2 = ((t3 - t) / (t3 - t1)) * a2 + ((t - t1) / (t3 - t1)) * a3
            c = ((t2 - t) / (t2 - t1)) * b1 + ((t - t1) / (t2 - t1)) * b2
            out.append(c)
    return np.asarray(out, dtype=np.float32)


def _cox_de_boor(i: int, p: int, u: float, knots: list[float]) -> float:
    if p == 0:
        return 1.0 if (knots[i] <= u < knots[i + 1]) else 0.0
    d1 = knots[i + p] - knots[i]
    d2 = knots[i + p + 1] - knots[i + 1]
    c1 = ((u - knots[i]) / d1) * _cox_de_boor(i, p - 1, u, knots) if d1 > 1e-12 else 0.0
    c2 = ((knots[i + p + 1] - u) / d2) * _cox_de_boor(i + 1, p - 1, u, knots) if d2 > 1e-12 else 0.0
    return c1 + c2


def eval_bspline(control_points: np.ndarray, degree: int = 3, samples: int = 24) -> np.ndarray:
    """Clamped uniform B-spline evaluated with Cox-de Boor recursion."""
    cp = np.asarray(control_points, dtype=np.float64)
    n = len(cp) - 1
    p = min(max(1, degree), n)
    m = n + p + 1
    knots = [0.0] * (p + 1)
    interior = m - 2 * p - 1
    for i in range(1, interior + 1):
        knots.append(i / (interior + 1))
    knots.extend([1.0] * (p + 1))

    out = np.zeros((max(2, samples), 3), dtype=np.float32)
    for s, u in enumerate(np.linspace(0.0, 1.0, max(2, samples))):
        if u >= 1.0:
            out[s] = cp[-1].astype(np.float32)
            continue
        pt = np.zeros(3, dtype=np.float64)
        for i in range(n + 1):
            pt += _cox_de_boor(i, p, float(u), knots) * cp[i]
        out[s] = pt.astype(np.float32)
    return out


def parallel_transport_frames(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Bishop parallel-transport frames (tangents, normals, binormals) along a polyline."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    tangents = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        if i == 0:
            t = pts[1] - pts[0]
        elif i == n - 1:
            t = pts[-1] - pts[-2]
        else:
            t = pts[i + 1] - pts[i - 1]
        ln = np.linalg.norm(t)
        tangents[i] = t / ln if ln > 1e-12 else np.array([0.0, 1.0, 0.0])

    normals = np.zeros((n, 3), dtype=np.float64)
    binormals = np.zeros((n, 3), dtype=np.float64)
    ref = np.array([0.0, 0.0, 1.0]) if abs(tangents[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n0 = np.cross(tangents[0], ref)
    n0 /= max(np.linalg.norm(n0), 1e-12)
    normals[0] = n0
    binormals[0] = np.cross(tangents[0], n0)

    for i in range(1, n):
        t_prev = tangents[i - 1]
        t_curr = tangents[i]
        axis = np.cross(t_prev, t_curr)
        sin_a = float(np.linalg.norm(axis))
        cos_a = float(np.clip(np.dot(t_prev, t_curr), -1.0, 1.0))
        if sin_a < 1e-8:
            ni = normals[i - 1].copy()
        else:
            u = axis / sin_a
            v = normals[i - 1]
            # Rodrigues rotation
            ni = v * cos_a + np.cross(u, v) * sin_a + u * np.dot(u, v) * (1.0 - cos_a)
        # Re-orthogonalize against tangent
        ni -= t_curr * np.dot(ni, t_curr)
        ni /= max(np.linalg.norm(ni), 1e-12)
        normals[i] = ni
        binormals[i] = np.cross(t_curr, ni)

    return tangents.astype(np.float32), normals.astype(np.float32), binormals.astype(np.float32)


def make_curve_data(
    points: np.ndarray | list[list[float]],
    *,
    curve_type: str = "catmull_rom",
    samples: int = 16,
    radii: list[float] | np.ndarray | None = None,
    radius_start: float | None = None,
    radius_end: float | None = None,
    taper_power: float = 1.0,
    closed: bool = False,
) -> CurveData:
    """Create a first-class CurveData block from control points with optional tapered radii."""
    pts = np.asarray(points, dtype=np.float32)
    ctype = str(curve_type).lower()
    if ctype == "bezier" and len(pts) >= 4:
        path = eval_cubic_bezier(pts[0], pts[1], pts[2], pts[3], samples=samples)
    elif ctype == "bspline":
        path = eval_bspline(pts, samples=samples)
    elif ctype == "polyline":
        path = pts.copy()
    else:
        path = eval_catmull_rom(pts, samples_per_seg=max(3, samples // max(1, len(pts) - 1)))

    n = len(path)
    rad_arr: np.ndarray | None = None
    if radii is not None:
        r_in = np.asarray(radii, dtype=np.float32)
        if len(r_in) == n:
            rad_arr = r_in
        else:
            rad_arr = np.interp(
                np.linspace(0.0, 1.0, n),
                np.linspace(0.0, 1.0, len(r_in)),
                r_in,
            ).astype(np.float32)
    elif radius_start is not None or radius_end is not None:
        rs = float(radius_start if radius_start is not None else radius_end)
        re = float(radius_end if radius_end is not None else radius_start)
        t = np.linspace(0.0, 1.0, n, dtype=np.float32)
        rad_arr = (rs + (re - rs) * np.power(t, np.float32(max(0.1, taper_power)))).astype(np.float32)

    tangents, _, _ = parallel_transport_frames(path)
    return CurveData(points=path, radii=rad_arr, tangents=tangents, closed=closed)


def make_profile_2d(
    shape: str = "circle",
    *,
    radius: float = 0.05,
    width: float = 0.1,
    height: float = 0.1,
    segments: int = 12,
    flutes: int = 6,
    flute_depth: float = 0.18,
    points: list[list[float]] | None = None,
    closed: bool = True,
) -> Profile2D:
    """Create a 2D cross-section Profile2D (circle, rect, i_beam, gothic_rib, fluted_trunk, custom)."""
    if points is not None and len(points) >= 3:
        return Profile2D(points=np.asarray(points, dtype=np.float32), closed=closed)

    s = str(shape).lower()
    if s == "rect" or s == "rectangle":
        hw, hh = float(width) * 0.5, float(height) * 0.5
        pts = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float32)
        return Profile2D(points=pts, closed=True)
    if s == "i_beam":
        hw, hh = float(width) * 0.5, float(height) * 0.5
        ft = hh * 0.28
        wt = hw * 0.28
        pts = np.array(
            [
                [-hw, -hh], [hw, -hh], [hw, -hh + ft], [wt, -hh + ft],
                [wt, hh - ft], [hw, hh - ft], [hw, hh], [-hw, hh],
                [-hw, hh - ft], [-wt, hh - ft], [-wt, -hh + ft], [-hw, -hh + ft],
            ],
            dtype=np.float32,
        )
        return Profile2D(points=pts, closed=True)
    if s == "fluted_trunk":
        n = max(12, int(segments))
        f_cnt = max(3, int(flutes))
        ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        r = float(radius) * (1.0 + float(flute_depth) * np.cos(ang * f_cnt))
        pts = np.stack([r * np.cos(ang), r * np.sin(ang)], axis=1).astype(np.float32)
        return Profile2D(points=pts, closed=True)

    # Default circle
    n = max(6, int(segments))
    ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    pts = np.stack([float(radius) * np.cos(ang), float(radius) * np.sin(ang)], axis=1).astype(np.float32)
    return Profile2D(points=pts, closed=True)


def sweep_profile_along_curve(
    curve: CurveData,
    profile: Profile2D,
    *,
    scale_start: float = 1.0,
    scale_end: float = 1.0,
    taper_power: float = 1.0,
    twist_deg: float = 0.0,
    cap_ends: bool = True,
) -> EditableMesh:
    """Sweep an arbitrary 2D Profile2D along a 3D CurveData using Bishop parallel-transport frames.

    Supports continuous radius/scale tapering (via `curve.radii` or `scale_start`..`scale_end`),
    axial twist, and UV `V` strictly aligned to curve arc length (ideal for bark/wood grain!).
    """
    pts = np.asarray(curve.points, dtype=np.float64)
    if len(pts) < 2:
        raise ValueError("sweep_profile_along_curve requires at least 2 curve points")
    prof = np.asarray(profile.points, dtype=np.float64)
    m = len(prof)
    if m < 3:
        raise ValueError("Profile2D requires at least 3 points")

    _, normals, binormals = parallel_transport_frames(pts)
    n_path = len(pts)

    # Compute arc-length V coordinates
    arc = [0.0]
    for i in range(1, n_path):
        arc.append(arc[-1] + float(np.linalg.norm(pts[i] - pts[i - 1])))
    total_len = max(arc[-1], 1e-6)

    # Compute per-ring scale factor
    if curve.radii is not None and len(curve.radii) == n_path:
        # Normalize against mean profile radius so curve.radii sets physical radius directly
        prof_r = max(float(np.mean(np.linalg.norm(prof, axis=1))), 1e-5)
        scales = [max(float(curve.radii[i]) / prof_r, 1e-4) for i in range(n_path)]
    else:
        scales = []
        for i in range(n_path):
            t = arc[i] / total_len
            sc = float(scale_start) + (float(scale_end) - float(scale_start)) * (t ** max(0.1, float(taper_power)))
            scales.append(max(sc, 1e-4))

    # Perimeter U along profile
    mean_scale = sum(scales) / len(scales)
    u_coords = [0.0]
    for j in range(1, m + 1):
        u_coords.append(u_coords[-1] + float(np.linalg.norm(prof[j % m] - prof[j - 1])) * mean_scale)

    positions: list[list[float]] = []
    rings: list[list[int]] = []
    twist_rad = math.radians(float(twist_deg))

    for i in range(n_path):
        sc = scales[i]
        t = arc[i] / total_len
        ang = twist_rad * t
        ca, sa = math.cos(ang), math.sin(ang)
        nrm = normals[i].astype(np.float64)
        bnm = binormals[i].astype(np.float64)
        r_nrm = nrm * ca + bnm * sa
        r_bnm = -nrm * sa + bnm * ca
        ring: list[int] = []
        for j in range(m):
            px, py = prof[j, 0] * sc, prof[j, 1] * sc
            p = pts[i] + r_nrm * px + r_bnm * py
            ring.append(len(positions))
            positions.append(p.tolist())
        rings.append(ring)

    faces: list[list[int]] = []
    uvs: list[list[tuple[float, float]]] = []
    chart_ids: list[int] = []
    seams: set[tuple[int, int]] = set()
    sharp: set[tuple[int, int]] = set()

    u_steps = m if profile.closed else (m - 1)
    seg_pairs = [(i, i + 1) for i in range(n_path - 1)]
    if curve.closed:
        seg_pairs.append((n_path - 1, 0))

    for i0, i1 in seg_pairs:
        r0, r1 = rings[i0], rings[i1]
        v0 = arc[i0]
        v1 = arc[i1] if i1 > i0 else (arc[-1] + float(np.linalg.norm(pts[0] - pts[-1])))
        for j in range(u_steps):
            jn = (j + 1) % m
            faces.append([r0[j], r0[jn], r1[jn], r1[j]])
            uvs.append([(u_coords[j], v0), (u_coords[j + 1], v0), (u_coords[j + 1], v1), (u_coords[j], v1)])
            chart_ids.append(0)
            if j == 0 and profile.closed:
                seams.add(edge_key(r0[j], r1[j]))

    if cap_ends and profile.closed and not curve.closed:
        c0 = len(positions)
        positions.append(pts[0].tolist())
        r0 = rings[0]
        s0 = scales[0]
        for j in range(m):
            jn = (j + 1) % m
            faces.append([r0[jn], r0[j], c0])
            uvs.append([(prof[jn, 0] * s0, prof[jn, 1] * s0), (prof[j, 0] * s0, prof[j, 1] * s0), (0.0, 0.0)])
            chart_ids.append(1)
            sharp.add(edge_key(r0[j], r0[jn]))
            seams.add(edge_key(r0[j], r0[jn]))

        c1 = len(positions)
        positions.append(pts[-1].tolist())
        r1 = rings[-1]
        s1 = scales[-1]
        for j in range(m):
            jn = (j + 1) % m
            faces.append([r1[j], r1[jn], c1])
            uvs.append([(prof[j, 0] * s1, prof[j, 1] * s1), (prof[jn, 0] * s1, prof[jn, 1] * s1), (0.0, 0.0)])
            chart_ids.append(2)
            sharp.add(edge_key(r1[j], r1[jn]))
            seams.add(edge_key(r1[j], r1[jn]))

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


def sweep_circle(
    path: np.ndarray,
    radius: float | list[float] = 0.02,
    radial_segments: int = 12,
    *,
    radius_start: float | None = None,
    radius_end: float | None = None,
    taper_power: float = 1.0,
    cap_ends: bool = True,
) -> EditableMesh:
    """Sweep a circular cross-section along a 3D polyline using parallel-transport frames."""
    pts = np.asarray(path, dtype=np.float64)
    if len(pts) < 2:
        raise ValueError("sweep_circle requires at least 2 path points")
    _, normals, binormals = parallel_transport_frames(pts)
    n_path = len(pts)
    n_rad = max(6, int(radial_segments))

    if radius_start is not None or radius_end is not None:
        rs = float(radius_start if radius_start is not None else radius)
        re = float(radius_end if radius_end is not None else radius)
        radii = [
            max(1e-4, rs + (re - rs) * ((i / float(max(1, n_path - 1))) ** max(0.1, float(taper_power))))
            for i in range(n_path)
        ]
    elif isinstance(radius, (int, float)):
        radii = [float(radius)] * n_path
    else:
        r_arr = np.asarray(radius, dtype=np.float64)
        radii = np.interp(
            np.linspace(0.0, 1.0, n_path),
            np.linspace(0.0, 1.0, len(r_arr)),
            r_arr,
        ).tolist()

    arc = [0.0]
    for i in range(1, n_path):
        arc.append(arc[-1] + float(np.linalg.norm(pts[i] - pts[i - 1])))
    mean_r = max(sum(radii) / len(radii), 1e-3)
    circumf = 2.0 * math.pi * mean_r

    positions: list[list[float]] = []
    rings: list[list[int]] = []
    for i in range(n_path):
        r = max(radii[i], 1e-4)
        nrm = normals[i].astype(np.float64)
        bnm = binormals[i].astype(np.float64)
        ring: list[int] = []
        for s in range(n_rad):
            a = 2.0 * math.pi * (s / n_rad)
            p = pts[i] + (math.cos(a) * nrm + math.sin(a) * bnm) * r
            ring.append(len(positions))
            positions.append(p.tolist())
        rings.append(ring)

    faces: list[list[int]] = []
    uvs: list[list[tuple[float, float]]] = []
    chart_ids: list[int] = []
    seams: set[tuple[int, int]] = set()
    sharp: set[tuple[int, int]] = set()

    for i in range(n_path - 1):
        r0 = rings[i]
        r1 = rings[i + 1]
        v0, v1 = arc[i], arc[i + 1]
        for s in range(n_rad):
            sn = (s + 1) % n_rad
            u0 = (s / n_rad) * circumf
            u1 = ((s + 1) / n_rad) * circumf
            faces.append([r0[s], r0[sn], r1[sn], r1[s]])
            uvs.append([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
            chart_ids.append(0)
            if s == 0:
                seams.add(edge_key(r0[s], r1[s]))

    if cap_ends:
        c0 = len(positions)
        positions.append(pts[0].tolist())
        ring0 = rings[0]
        r0_val = radii[0]
        for s in range(n_rad):
            sn = (s + 1) % n_rad
            a0 = 2.0 * math.pi * (s / n_rad)
            a1 = 2.0 * math.pi * ((s + 1) / n_rad)
            faces.append([ring0[sn], ring0[s], c0])
            uvs.append(
                [
                    (r0_val * math.cos(a1) + r0_val, r0_val * math.sin(a1) + r0_val),
                    (r0_val * math.cos(a0) + r0_val, r0_val * math.sin(a0) + r0_val),
                    (r0_val, r0_val),
                ]
            )
            chart_ids.append(1)
            ek = edge_key(ring0[s], ring0[sn])
            sharp.add(ek)
            seams.add(ek)

        c1 = len(positions)
        positions.append(pts[-1].tolist())
        ring1 = rings[-1]
        r1_val = radii[-1]
        for s in range(n_rad):
            sn = (s + 1) % n_rad
            a0 = 2.0 * math.pi * (s / n_rad)
            a1 = 2.0 * math.pi * ((s + 1) / n_rad)
            faces.append([ring1[s], ring1[sn], c1])
            uvs.append(
                [
                    (r1_val * math.cos(a0) + r1_val, r1_val * math.sin(a0) + r1_val),
                    (r1_val * math.cos(a1) + r1_val, r1_val * math.sin(a1) + r1_val),
                    (r1_val, r1_val),
                ]
            )
            chart_ids.append(2)
            ek = edge_key(ring1[s], ring1[sn])
            sharp.add(ek)
            seams.add(ek)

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
