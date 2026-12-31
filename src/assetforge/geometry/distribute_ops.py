"""Distribution, array, Bridson Poisson-disk sampling, surface scatter/snap, and structural beams."""

from __future__ import annotations

import math

import numpy as np

from assetforge.baking.bvh import build_bvh, raycast_closest_hit_cpu
from assetforge.core.fields import Field, FieldContext
from assetforge.core.rng import PCG32
from assetforge.core.types import (
    Mat4,
    PointCloud,
    mat4_from_basis,
    mat4_rotate_y,
    mat4_translate,
    quat_from_axis_angle,
    quat_from_two_vectors,
    quat_mul,
)
from assetforge.geometry.editable_mesh import EditableMesh
from assetforge.geometry.primitives import make_beveled_box


def array_linear(
    mesh: EditableMesh,
    count: int,
    step: tuple[float, float, float],
    *,
    centered: bool = False,
) -> EditableMesh:
    n = max(1, int(count))
    dx, dy, dz = float(step[0]), float(step[1]), float(step[2])
    ox = -dx * (n - 1) * 0.5 if centered else 0.0
    oy = -dy * (n - 1) * 0.5 if centered else 0.0
    oz = -dz * (n - 1) * 0.5 if centered else 0.0
    items = [mesh.transformed(mat4_translate(ox + i * dx, oy + i * dy, oz + i * dz)) for i in range(n)]
    return EditableMesh.merge(items)


def array_radial(
    mesh: EditableMesh,
    count: int,
    radius: float = 0.5,
    start_angle_deg: float = 0.0,
) -> EditableMesh:
    n = max(1, int(count))
    items = []
    for i in range(n):
        ang = math.radians(start_angle_deg) + 2.0 * math.pi * (i / n)
        mat = mat4_rotate_y(ang) @ mat4_translate(float(radius), 0.0, 0.0)
        items.append(mesh.transformed(mat))
    return EditableMesh.merge(items)


def bridson_poisson_disk_2d(
    width: float,
    height: float,
    min_dist: float,
    rng: PCG32,
    *,
    k: int = 24,
) -> list[tuple[float, float]]:
    """Linear-time Bridson's Poisson-disk sampling guaranteeing minimum spacing `min_dist`."""
    w = max(float(width), 1e-4)
    h = max(float(height), 1e-4)
    r = max(float(min_dist), 1e-4)
    cell_size = r / math.sqrt(2.0)
    gw = max(1, int(math.ceil(w / cell_size)))
    gh = max(1, int(math.ceil(h / cell_size)))
    grid = [-1] * (gw * gh)
    samples: list[tuple[float, float]] = []
    active: list[int] = []

    def grid_idx(x: float, y: float) -> tuple[int, int]:
        return (min(gw - 1, max(0, int(x / cell_size))), min(gh - 1, max(0, int(y / cell_size))))

    p0 = (rng.uniform(0.0, w), rng.uniform(0.0, h))
    samples.append(p0)
    active.append(0)
    gx, gy = grid_idx(*p0)
    grid[gy * gw + gx] = 0

    r2 = r * r
    while active:
        ai = rng.randint(0, len(active) - 1)
        base = samples[active[ai]]
        found = False
        for _ in range(k):
            ang = rng.uniform(0.0, 2.0 * math.pi)
            rad = rng.uniform(r, 2.0 * r)
            nx = base[0] + math.cos(ang) * rad
            ny = base[1] + math.sin(ang) * rad
            if not (0.0 <= nx <= w and 0.0 <= ny <= h):
                continue
            cx, cy = grid_idx(nx, ny)
            ok = True
            for oy in range(max(0, cy - 2), min(gh, cy + 3)):
                for ox in range(max(0, cx - 2), min(gw, cx + 3)):
                    si = grid[oy * gw + ox]
                    if si >= 0:
                        sx, sy = samples[si]
                        dx, dy = nx - sx, ny - sy
                        if dx * dx + dy * dy < r2:
                            ok = False
                            break
                if not ok:
                    break
            if ok:
                new_i = len(samples)
                samples.append((nx, ny))
                active.append(new_i)
                grid[cy * gw + cx] = new_i
                found = True
                break
        if not found:
            active.pop(ai)
    return samples


def poisson_disk_points_2d(
    width: float,
    depth: float,
    min_dist: float,
    rng: PCG32,
    *,
    y: float = 0.0,
    centered: bool = True,
    scale_min: float = 1.0,
    scale_max: float = 1.0,
    random_yaw: bool = True,
    max_points: int | None = None,
) -> PointCloud:
    """Create a 3D XZ PointCloud using Bridson's Poisson-disk sampling."""
    pts2 = bridson_poisson_disk_2d(width, depth, min_dist, rng)
    if max_points is not None and len(pts2) > int(max_points):
        pts2 = pts2[: int(max_points)]
    n = len(pts2)
    if n == 0:
        return PointCloud(positions=np.zeros((0, 3), dtype=np.float32))
    ox = -width * 0.5 if centered else 0.0
    oz = -depth * 0.5 if centered else 0.0
    pos = np.array([[ox + p[0], y, oz + p[1]] for p in pts2], dtype=np.float32)
    nrm = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (n, 1))
    rots = np.zeros((n, 4), dtype=np.float32)
    scales = np.zeros((n, 3), dtype=np.float32)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    for i in range(n):
        yaw = rng.uniform(0.0, 2.0 * math.pi) if random_yaw else 0.0
        rots[i] = quat_from_axis_angle(up, yaw)
        s = rng.uniform(scale_min, scale_max)
        scales[i] = [s, s, s]
    return PointCloud(positions=pos, normals=nrm, rotations=rots, scales=scales)


def scatter_on_faces(
    mesh: EditableMesh,
    count: int,
    rng: PCG32,
    *,
    density_field: Field | None = None,
    min_spacing: float = 0.0,
    slope_max_deg: float = 90.0,
    align_normal: bool = True,
    normal_blend: float = 1.0,
    scale_min: float = 0.85,
    scale_max: float = 1.15,
    random_yaw: bool = True,
    y_min: float | None = None,
    y_max: float | None = None,
    seed: int = 42,
) -> PointCloud:
    """Area-weighted barycentric face scatter modulated by Field, slope, altitude, and spacing."""
    tri_list: list[tuple[int, int, int]] = []
    for f in mesh.faces:
        if len(f) < 3:
            continue
        for k in range(1, len(f) - 1):
            tri_list.append((f[0], f[k], f[k + 1]))
    if not tri_list or count <= 0:
        return PointCloud(positions=np.zeros((0, 3), dtype=np.float32))

    tris = np.asarray(tri_list, dtype=np.int32)
    p0 = mesh.positions[tris[:, 0]]
    p1 = mesh.positions[tris[:, 1]]
    p2 = mesh.positions[tris[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    fnrms = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-8)

    # Filter triangles by slope & optional density field at centroids
    min_ny = math.cos(math.radians(float(np.clip(slope_max_deg, 0.0, 180.0))))
    weights = np.where(fnrms[:, 1] >= min_ny, areas, 0.0).astype(np.float64)

    centroids = (p0 + p1 + p2) * (1.0 / 3.0)
    if y_min is not None:
        weights = np.where(centroids[:, 1] >= float(y_min), weights, 0.0)
    if y_max is not None:
        weights = np.where(centroids[:, 1] <= float(y_max), weights, 0.0)
    if density_field is not None:
        ctx = FieldContext(positions=centroids.astype(np.float32), normals=fnrms.astype(np.float32), seed=seed)
        dens = np.clip(density_field.evaluate(ctx).astype(np.float64), 0.0, None)
        weights *= dens

    total_w = float(np.sum(weights))
    if total_w <= 1e-12:
        return PointCloud(positions=np.zeros((0, 3), dtype=np.float32))

    cdf = np.cumsum(weights) / total_w
    target = int(count)
    max_attempts = max(target * 12, target + 64)
    spacing = max(0.0, float(min_spacing))
    spacing2 = spacing * spacing
    cell_size = max(spacing, 1e-3)
    spatial_hash: dict[tuple[int, int, int], list[int]] = {}

    out_pos: list[np.ndarray] = []
    out_nrm: list[np.ndarray] = []
    out_rot: list[np.ndarray] = []
    out_scl: list[np.ndarray] = []
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    for _ in range(max_attempts):
        if len(out_pos) >= target:
            break
        u_sel = rng.uniform(0.0, 1.0)
        ti = int(np.searchsorted(cdf, u_sel, side="right"))
        if ti >= len(tris):
            ti = len(tris) - 1
        r1 = math.sqrt(rng.uniform(0.0, 1.0))
        r2 = rng.uniform(0.0, 1.0)
        a = 1.0 - r1
        b = r1 * (1.0 - r2)
        c = r1 * r2
        pt = (a * p0[ti] + b * p1[ti] + c * p2[ti]).astype(np.float32)
        if y_min is not None and pt[1] < float(y_min):
            continue
        if y_max is not None and pt[1] > float(y_max):
            continue

        if spacing > 0.0:
            ck = (int(math.floor(pt[0] / cell_size)), int(math.floor(pt[1] / cell_size)), int(math.floor(pt[2] / cell_size)))
            too_close = False
            for dz in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        for existing_idx in spatial_hash.get((ck[0] + dx, ck[1] + dy, ck[2] + dz), ()):
                            diff = pt - out_pos[existing_idx]
                            if float(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]) < spacing2:
                                too_close = True
                                break
                        if too_close:
                            break
                    if too_close:
                        break
                if too_close:
                    break
            if too_close:
                continue
            spatial_hash.setdefault(ck, []).append(len(out_pos))

        n = fnrms[ti].astype(np.float32)
        if align_normal:
            blended = up * np.float32(1.0 - normal_blend) + n * np.float32(normal_blend)
            bl = float(np.linalg.norm(blended))
            blended = blended / bl if bl > 1e-6 else up
            q_align = quat_from_two_vectors(up, blended)
        else:
            q_align = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        if random_yaw:
            q_yaw = quat_from_axis_angle(up, rng.uniform(0.0, 2.0 * math.pi))
            q = quat_mul(q_align, q_yaw)
        else:
            q = q_align
        s = rng.uniform(scale_min, scale_max)
        out_pos.append(pt)
        out_nrm.append(n)
        out_rot.append(q)
        out_scl.append(np.array([s, s, s], dtype=np.float32))

    if not out_pos:
        return PointCloud(positions=np.zeros((0, 3), dtype=np.float32))
    return PointCloud(
        positions=np.stack(out_pos, axis=0).astype(np.float32),
        normals=np.stack(out_nrm, axis=0).astype(np.float32),
        rotations=np.stack(out_rot, axis=0).astype(np.float32),
        scales=np.stack(out_scl, axis=0).astype(np.float32),
    )


def snap_to_surface(
    points: PointCloud,
    surface_mesh: EditableMesh,
    *,
    ray_axis: tuple[float, float, float] = (0.0, -1.0, 0.0),
    align_normal: bool = True,
    normal_blend: float = 0.7,
    offset: float = 0.0,
    drop_missed: bool = True,
) -> PointCloud:
    """BVH raycast-snap every point in a PointCloud accurately onto a target surface mesh."""
    if points.count == 0 or surface_mesh.num_faces == 0:
        return points

    # Triangulate target mesh and build BVH
    tri_list: list[tuple[int, int, int]] = []
    for f in surface_mesh.faces:
        if len(f) < 3:
            continue
        for k in range(1, len(f) - 1):
            tri_list.append((f[0], f[k], f[k + 1]))
    if not tri_list:
        return points
    tris = np.asarray(tri_list, dtype=np.int32)
    bvh = build_bvh(surface_mesh.positions, tris, max_leaf=4)

    rdir = np.asarray(ray_axis, dtype=np.float32)
    rlen = float(np.linalg.norm(rdir))
    rdir = rdir / rlen if rlen > 1e-8 else np.array([0.0, -1.0, 0.0], dtype=np.float32)

    b = surface_mesh.bounds()
    lift = float(np.linalg.norm(b.size)) + 5.0
    origins = points.positions - rdir[None, :] * np.float32(lift)
    dirs = np.tile(rdir, (points.count, 1))
    hit_mask, _hit_t, hit_pos, hit_nrm = raycast_closest_hit_cpu(
        bvh, origins, dirs, t_min=1e-4, t_max=lift * 2.5
    )

    keep = np.nonzero(hit_mask)[0] if drop_missed else np.arange(points.count)
    if len(keep) == 0:
        return PointCloud(positions=np.zeros((0, 3), dtype=np.float32))

    new_pos = np.where(hit_mask[:, None], hit_pos + hit_nrm * np.float32(offset), points.positions)[keep]
    new_nrm = np.where(
        hit_mask[:, None],
        hit_nrm,
        points.normals if points.normals is not None else np.tile([0.0, 1.0, 0.0], (points.count, 1)).astype(np.float32),
    )[keep]
    new_scl = points.scales[keep].copy() if points.scales is not None else np.ones((len(keep), 3), dtype=np.float32)

    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    new_rot = np.zeros((len(keep), 4), dtype=np.float32)
    for out_i, src_i in enumerate(keep):
        base_q = points.rotations[src_i] if points.rotations is not None else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        if align_normal and hit_mask[src_i]:
            n = hit_nrm[src_i]
            blended = up * np.float32(1.0 - normal_blend) + n * np.float32(normal_blend)
            bl = float(np.linalg.norm(blended))
            blended = blended / bl if bl > 1e-6 else up
            q_align = quat_from_two_vectors(up, blended)
            new_rot[out_i] = quat_mul(q_align, base_q)
        else:
            new_rot[out_i] = base_q

    new_attrs = None
    if points.attributes:
        new_attrs = {k: v[keep].copy() for k, v in points.attributes.items()}

    return PointCloud(
        positions=new_pos.astype(np.float32),
        normals=new_nrm.astype(np.float32),
        rotations=new_rot.astype(np.float32),
        scales=new_scl.astype(np.float32),
        attributes=new_attrs,
    )


def copy_to_points(
    mesh: EditableMesh,
    points: np.ndarray | PointCloud,
    *,
    scales: np.ndarray | None = None,
) -> EditableMesh:
    if isinstance(points, PointCloud):
        if points.count == 0:
            return EditableMesh.empty()
        mats = points.transforms()
        return EditableMesh.merge([mesh.transformed(mats[i]) for i in range(points.count)])

    items = []
    for i, pt in enumerate(points):
        m = mesh.copy()
        if scales is not None:
            s = float(scales[i])
            m.positions = (m.positions * s).astype(np.float32)
        m.apply_transform(mat4_translate(float(pt[0]), float(pt[1]), float(pt[2])))
        items.append(m)
    return EditableMesh.merge(items)


def beam_between(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    thickness: float = 0.05,
    bevel: float = 0.004,
) -> EditableMesh:
    """Create a beveled rectangular structural beam connecting 3D points `p0` and `p1`."""
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    vec = b - a
    length = float(np.linalg.norm(vec))
    if length < 1e-5:
        return make_beveled_box((thickness, thickness, thickness), bevel=bevel)
    y_axis = vec / length
    ref = np.array([0.0, 0.0, 1.0]) if abs(y_axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(ref, y_axis)
    x_axis /= max(np.linalg.norm(x_axis), 1e-8)
    z_axis = np.cross(x_axis, y_axis)
    mid = (a + b) * 0.5
    mat: Mat4 = mat4_from_basis(x_axis, y_axis, z_axis, mid)
    beam = make_beveled_box((thickness, length, thickness), bevel=bevel, segments=1)
    beam.apply_transform(mat)
    return beam
