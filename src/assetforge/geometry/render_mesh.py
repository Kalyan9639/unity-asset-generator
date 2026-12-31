"""Tier-2 flattened GPU/glTF-ready RenderMesh compiler.

Performs:
1. Robust polygon triangulation (convex fan + ear-clipping fallback for concave n-gons).
2. Vertex splitting at UV seams, sharp/crease edges, and smooth-angle discontinuities.
3. Area-weighted smooth normal accumulation across unsplit face corners.
4. Orthogonal glTF 2.0 VEC4 tangent generation (Lengyel + Gram-Schmidt + handedness w).
5. Per-vertex curvature (signed dihedral edge convexity/concavity) and height attribute baking.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import xxhash

from assetforge.core.types import Bounds
from assetforge.geometry.editable_mesh import EditableMesh, edge_key


@dataclass(frozen=True)
class RenderMesh:
    """Contiguous Struct-of-Arrays triangle buffer ready for baking, rendering, and glTF export."""

    positions: np.ndarray  # float32 (V, 3)
    normals: np.ndarray  # float32 (V, 3), unit length
    tangents: np.ndarray  # float32 (V, 4), orthogonal + handedness w in {-1, +1}
    uvs: np.ndarray  # float32 (V, 2)
    indices: np.ndarray  # uint32 (T, 3)
    vert_attrs: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def num_vertices(self) -> int:
        return int(self.positions.shape[0])

    @property
    def num_triangles(self) -> int:
        return int(self.indices.shape[0])

    def bounds(self) -> Bounds:
        return Bounds.from_points(self.positions)

    def content_hash(self) -> str:
        h = xxhash.xxh64()
        h.update(np.round(self.positions, 5).astype(np.float32).tobytes())
        h.update(np.round(self.normals, 4).astype(np.float32).tobytes())
        h.update(np.round(self.uvs, 5).astype(np.float32).tobytes())
        h.update(self.indices.astype(np.uint32).tobytes())
        return h.hexdigest()


def _triangulate_polygon(ring: list[int], positions: np.ndarray, normal: np.ndarray) -> list[tuple[int, int, int]]:
    """Triangulate an arbitrary simple polygon ring with CCW outward winding."""
    n = len(ring)
    if n < 3:
        return []
    if n == 3:
        return [(ring[0], ring[1], ring[2])]
    if n == 4:
        # Split along shorter diagonal for better triangle aspect ratios
        p0, p1, p2, p3 = (positions[ring[i]] for i in range(4))
        d02 = float(np.dot(p2 - p0, p2 - p0))
        d13 = float(np.dot(p3 - p1, p3 - p1))
        if d02 <= d13:
            return [(ring[0], ring[1], ring[2]), (ring[0], ring[2], ring[3])]
        return [(ring[1], ring[2], ring[3]), (ring[1], ring[3], ring[0])]

    # Project onto dominant 2D plane perpendicular to face normal for ear-clipping
    an = np.abs(normal)
    if an[2] >= an[0] and an[2] >= an[1]:
        ax, ay = 0, 1
        flip = normal[2] < 0
    elif an[1] >= an[0]:
        ax, ay = 2, 0
        flip = normal[1] < 0
    else:
        ax, ay = 1, 2
        flip = normal[0] < 0

    def cross2(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def pt2(vi: int) -> tuple[float, float]:
        p = positions[vi]
        return (float(p[ax]), float(p[ay]))

    local = list(ring)
    tris: list[tuple[int, int, int]] = []
    guard = n * n + 10
    steps = 0
    while len(local) > 3 and steps < guard:
        steps += 1
        m = len(local)
        clipped = False
        for i in range(m):
            prev_i = local[(i - 1) % m]
            curr_i = local[i]
            next_i = local[(i + 1) % m]
            a, b, c = pt2(prev_i), pt2(curr_i), pt2(next_i)
            cr = cross2(a, b, c)
            if flip:
                cr = -cr
            if cr <= 1e-10:
                continue
            inside = False
            for j in range(m):
                if j in ((i - 1) % m, i, (i + 1) % m):
                    continue
                p = pt2(local[j])
                c1 = cross2(a, b, p)
                c2 = cross2(b, c, p)
                c3 = cross2(c, a, p)
                if flip:
                    c1, c2, c3 = -c1, -c2, -c3
                if c1 >= -1e-10 and c2 >= -1e-10 and c3 >= -1e-10:
                    inside = True
                    break
            if not inside:
                tris.append((prev_i, curr_i, next_i))
                local.pop(i)
                clipped = True
                break
        if not clipped:
            break
    if len(local) == 3:
        tris.append((local[0], local[1], local[2]))
    elif len(local) > 3:
        # Fallback fan for degenerate/self-touching rings
        for k in range(1, len(local) - 1):
            tris.append((local[0], local[k], local[k + 1]))
    return tris


def _orthonormal_tangent_fallback(n: np.ndarray) -> np.ndarray:
    """Return an arbitrary unit vector strictly orthogonal to unit normal n."""
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float64) if abs(n[0]) > 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    t = ref - n * np.dot(n, ref)
    ln = np.linalg.norm(t)
    if ln < 1e-12:
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)
    return (t / ln).astype(np.float32)


def compute_gltf_tangents(
    positions: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """Vectorized Lengyel tangent accumulation + Gram-Schmidt orthogonalization.

    Guarantees |dot(N, T.xyz)| < 1e-4, |T.xyz| == 1.0, and w in {-1.0, +1.0}.
    Matches glTF 2.0 convention: bitangent = cross(N, T.xyz) * T.w.
    """
    v_count = positions.shape[0]
    if v_count == 0 or indices.shape[0] == 0:
        return np.zeros((v_count, 4), dtype=np.float32)

    i0 = indices[:, 0]
    i1 = indices[:, 1]
    i2 = indices[:, 2]

    p0 = positions[i0].astype(np.float64)
    p1 = positions[i1].astype(np.float64)
    p2 = positions[i2].astype(np.float64)
    uv0 = uvs[i0].astype(np.float64)
    uv1 = uvs[i1].astype(np.float64)
    uv2 = uvs[i2].astype(np.float64)

    e1 = p1 - p0
    e2 = p2 - p0
    du1 = uv1[:, 0] - uv0[:, 0]
    dv1 = uv1[:, 1] - uv0[:, 1]
    du2 = uv2[:, 0] - uv0[:, 0]
    dv2 = uv2[:, 1] - uv0[:, 1]

    det = du1 * dv2 - du2 * dv1
    valid = np.abs(det) > 1e-10
    inv_det = np.zeros_like(det)
    inv_det[valid] = 1.0 / det[valid]

    tri_t = (e1 * dv2[:, None] - e2 * dv1[:, None]) * inv_det[:, None]
    tri_b = (e2 * du1[:, None] - e1 * du2[:, None]) * inv_det[:, None]

    tan_acc = np.zeros((v_count, 3), dtype=np.float64)
    bit_acc = np.zeros((v_count, 3), dtype=np.float64)
    np.add.at(tan_acc, i0, tri_t)
    np.add.at(tan_acc, i1, tri_t)
    np.add.at(tan_acc, i2, tri_t)
    np.add.at(bit_acc, i0, tri_b)
    np.add.at(bit_acc, i1, tri_b)
    np.add.at(bit_acc, i2, tri_b)

    n = normals.astype(np.float64)
    # Gram-Schmidt orthogonalization: T' = normalize(T - N * dot(N, T))
    dots = np.sum(n * tan_acc, axis=1, keepdims=True)
    t_ortho = tan_acc - n * dots
    t_len = np.linalg.norm(t_ortho, axis=1)

    out = np.zeros((v_count, 4), dtype=np.float32)
    good = t_len > 1e-8
    if np.any(good):
        t_unit = t_ortho[good] / t_len[good, None]
        out[good, :3] = t_unit.astype(np.float32)
        c = np.cross(n[good], t_unit)
        w = np.where(np.sum(c * bit_acc[good], axis=1) < 0.0, -1.0, 1.0)
        out[good, 3] = w.astype(np.float32)

    bad_idx = np.nonzero(~good)[0]
    for vi in bad_idx:
        t_fb = _orthonormal_tangent_fallback(n[vi])
        out[vi, :3] = t_fb
        out[vi, 3] = 1.0

    # Enforce strict float32 orthogonality residual < 1e-5
    n32 = normals.astype(np.float64)
    t32 = out[:, :3].astype(np.float64)
    t32 = t32 - n32 * np.sum(n32 * t32, axis=1, keepdims=True)
    tl = np.linalg.norm(t32, axis=1, keepdims=True)
    tl = np.where(tl > 1e-8, tl, 1.0)
    out[:, :3] = (t32 / tl).astype(np.float32)
    return out


def compute_vertex_curvature(mesh: EditableMesh) -> np.ndarray:
    """Compute signed vertex curvature in [-1, 1] from dihedral edge angles.

    Positive -> convex exposed edge/corner (ideal for edge wear / chipped paint).
    Negative -> concave crease (ideal for grime / crevice darkening).
    """
    nv = mesh.num_vertices
    curv_sum = np.zeros(nv, dtype=np.float64)
    curv_cnt = np.zeros(nv, dtype=np.int32)
    adj = mesh.adjacency()
    for ek, fs in adj.edge_faces.items():
        if len(fs) != 2:
            continue
        ang = mesh.signed_dihedral_angle_rad(ek)
        # Normalize 90 deg -> ~0.75, 180 deg -> 1.0
        val = max(-1.0, min(1.0, ang / (math.pi * 0.65)))
        a, b = ek
        curv_sum[a] += val
        curv_sum[b] += val
        curv_cnt[a] += 1
        curv_cnt[b] += 1
    out = np.zeros(nv, dtype=np.float32)
    mask = curv_cnt > 0
    out[mask] = np.clip(curv_sum[mask] / curv_cnt[mask], -1.0, 1.0).astype(np.float32)
    return out


def compile_render_mesh(
    mesh: EditableMesh,
    *,
    smooth_angle_deg: float = 40.0,
    part_id: int = 0,
    role_id: int = 0,
) -> RenderMesh:
    """Compile a Tier-1 EditableMesh into a seam-split, tangent-verified RenderMesh."""
    if mesh.num_vertices == 0 or mesh.num_faces == 0:
        return RenderMesh(
            positions=np.zeros((0, 3), dtype=np.float32),
            normals=np.zeros((0, 3), dtype=np.float32),
            tangents=np.zeros((0, 4), dtype=np.float32),
            uvs=np.zeros((0, 2), dtype=np.float32),
            indices=np.zeros((0, 3), dtype=np.uint32),
        )

    adj = mesh.adjacency()
    face_normals = adj.face_normals
    face_areas = adj.face_areas
    cos_thresh = math.cos(math.radians(smooth_angle_deg))
    vert_curv = compute_vertex_curvature(mesh)

    # Determine per-face-corner smoothing group via connected components of faces around each vertex
    # (two adjacent faces around vertex v share a smooth group iff the shared edge is NOT sharp
    # and the dihedral angle is within smooth_angle_deg).
    has_uvs = len(mesh.corner_uvs) == len(mesh.faces)

    # Map original vertex -> list of incident (face_idx, local_corner_idx)
    vert_corners: list[list[tuple[int, int]]] = [[] for _ in range(mesh.num_vertices)]
    for fi, ring in enumerate(mesh.faces):
        for li, vi in enumerate(ring):
            vert_corners[vi].append((fi, li))

    # Build vertex-to-face-corner UV + smooth normal grouping
    out_positions: list[np.ndarray] = []
    out_normals: list[np.ndarray] = []
    out_uvs: list[tuple[float, float]] = []
    out_curv: list[float] = []
    src_uv1 = mesh.vert_attrs.get("uv1")
    has_uv1 = src_uv1 is not None and len(src_uv1) == mesh.num_vertices
    out_uv1: list[np.ndarray] = []
    corner_to_out_vid: dict[tuple[int, int], int] = {}

    # Track per-face chart_id so different UV charts do not merge if UVs match numerically
    chart_arr = mesh.face_attrs.get("chart_id")

    for vi, corners in enumerate(vert_corners):
        if not corners:
            continue
        # Union-find over corners around vertex vi for smooth normal groups
        m = len(corners)
        parent = list(range(m))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        face_to_ci = {fi: ci for ci, (fi, _) in enumerate(corners)}
        # Union corners whose faces share a non-sharp edge incident to vi
        for nbr in adj.vert_edges.get(vi, ()):
            ek = edge_key(vi, nbr)
            if ek in mesh.sharp_edges:
                continue
            fs = adj.edge_faces.get(ek, [])
            if len(fs) != 2:
                continue
            f0, f1 = fs[0], fs[1]
            if f0 in face_to_ci and f1 in face_to_ci:
                dot = float(np.dot(face_normals[f0], face_normals[f1]))
                if dot >= cos_thresh:
                    union(face_to_ci[f0], face_to_ci[f1])

        # Compute averaged smooth normal for each smooth group
        group_nrm: dict[int, np.ndarray] = {}
        for ci, (fi, _) in enumerate(corners):
            g = find(ci)
            w = float(max(face_areas[fi], 1e-8))
            if g not in group_nrm:
                group_nrm[g] = face_normals[fi].astype(np.float64) * w
            else:
                group_nrm[g] += face_normals[fi].astype(np.float64) * w

        for g in list(group_nrm.keys()):
            vec = group_nrm[g]
            ln = float(np.linalg.norm(vec))
            group_nrm[g] = (vec / ln).astype(np.float32) if ln > 1e-12 else np.array([0.0, 1.0, 0.0], dtype=np.float32)

        # Deduplicate output vertices by (smooth_group, quantized_uv, chart_id)
        key_to_vid: dict[tuple[int, int, int, int], int] = {}
        pos_v = mesh.positions[vi]
        curv_v = float(vert_curv[vi])
        for ci, (fi, li) in enumerate(corners):
            g = find(ci)
            uv = mesh.corner_uvs[fi][li] if has_uvs else (0.0, 0.0)
            cid = int(chart_arr[fi]) if chart_arr is not None and fi < len(chart_arr) else 0
            key = (g, int(round(uv[0] * 1e5)), int(round(uv[1] * 1e5)), cid)
            out_vid = key_to_vid.get(key)
            if out_vid is None:
                out_vid = len(out_positions)
                key_to_vid[key] = out_vid
                out_positions.append(pos_v)
                out_normals.append(group_nrm[g])
                out_uvs.append((float(uv[0]), float(uv[1])))
                out_curv.append(curv_v)
                if has_uv1:
                    out_uv1.append(src_uv1[vi])
            corner_to_out_vid[(fi, li)] = out_vid

    # Triangulate faces referencing split vertex IDs
    tris: list[tuple[int, int, int]] = []
    pos_f64 = mesh.positions.astype(np.float64)
    for fi, ring in enumerate(mesh.faces):
        if len(ring) < 3 or face_areas[fi] < 1e-12:
            continue
        # Map local vertex -> out_vid via ring position
        local_map = {vi: corner_to_out_vid[(fi, li)] for li, vi in enumerate(ring)}
        poly_tris = _triangulate_polygon(ring, mesh.positions, face_normals[fi])
        for a, b, c in poly_tris:
            pa, pb, pc = pos_f64[a], pos_f64[b], pos_f64[c]
            area2 = np.linalg.norm(np.cross(pb - pa, pc - pa))
            if area2 < 1e-11:
                continue
            tris.append((local_map[a], local_map[b], local_map[c]))

    if not tris:
        return RenderMesh(
            positions=np.zeros((0, 3), dtype=np.float32),
            normals=np.zeros((0, 3), dtype=np.float32),
            tangents=np.zeros((0, 4), dtype=np.float32),
            uvs=np.zeros((0, 2), dtype=np.float32),
            indices=np.zeros((0, 3), dtype=np.uint32),
        )

    positions_arr = np.asarray(out_positions, dtype=np.float32)
    normals_arr = np.asarray(out_normals, dtype=np.float32)
    # Guarantee strict unit normals
    n_len = np.linalg.norm(normals_arr, axis=1, keepdims=True)
    n_len = np.where(n_len > 1e-8, n_len, 1.0)
    normals_arr = (normals_arr / n_len).astype(np.float32)

    uvs_arr = np.asarray(out_uvs, dtype=np.float32)
    indices_arr = np.asarray(tris, dtype=np.uint32)
    tangents_arr = compute_gltf_tangents(positions_arr, normals_arr, uvs_arr, indices_arr)

    nv = positions_arr.shape[0]
    vert_attrs = {
        "curvature": np.asarray(out_curv, dtype=np.float32),
        "world_height": positions_arr[:, 1].copy(),
        "part_id": np.full(nv, part_id, dtype=np.int32),
        "role_id": np.full(nv, role_id, dtype=np.int32),
    }
    if has_uv1 and len(out_uv1) == nv:
        vert_attrs["uv1"] = np.asarray(out_uv1, dtype=np.float32)

    return RenderMesh(
        positions=positions_arr,
        normals=normals_arr,
        tangents=tangents_arr,
        uvs=uvs_arr,
        indices=indices_arr,
        vert_attrs=vert_attrs,
    )
