"""Flat array-packed BVH builder shared by WGSL raycast AO shader and CPU fallback."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FlatBVH:
    """Compact linear BVH packed into float32/int32 arrays suitable for GPU storage buffers.

    Node layout (8 x 32-bit values per node, matching WGSL `BVHNode`):
      - bmin: float32[3], left_or_first: int32 (when count > 0, first tri index; else left child)
      - bmax: float32[3], right_or_count: int32 (when count > 0, tri count; else right child; sign bit encodes leaf!)
      Actually cleaner:
      nodes_f: float32 (N, 8): [minx, miny, minz, pad, maxx, maxy, maxz, pad]
      nodes_i: int32   (N, 4): [left_or_first, right_child, tri_count, pad]  (tri_count > 0 => leaf!)
      tris_v0: float32 (T, 4): [v0.x, v0.y, v0.z, 0]
      tris_e1: float32 (T, 4): [e1.x, e1.y, e1.z, 0]
      tris_e2: float32 (T, 4): [e2.x, e2.y, e2.z, 0]
    """

    nodes_bounds: np.ndarray  # float32 (N, 8): [minx,miny,minz,0, maxx,maxy,maxz,0]
    nodes_links: np.ndarray  # int32   (N, 4): [left_or_first, right, count, 0]
    tri_v0: np.ndarray  # float32 (T, 4)
    tri_e1: np.ndarray  # float32 (T, 4)
    tri_e2: np.ndarray  # float32 (T, 4)

    def packed_nodes_bytes(self) -> bytes:
        """Pack nodes into 48-byte WGSL struct (min+left, max+right_count) -> 12 x u32."""
        n = self.nodes_bounds.shape[0]
        arr = np.zeros((n, 12), dtype=np.uint32)
        arr[:, 0:3] = self.nodes_bounds[:, 0:3].view(np.uint32)
        arr[:, 3] = self.nodes_links[:, 0].view(np.uint32)
        arr[:, 4:7] = self.nodes_bounds[:, 4:7].view(np.uint32)
        arr[:, 7] = self.nodes_links[:, 1].view(np.uint32)
        arr[:, 8] = self.nodes_links[:, 2].view(np.uint32)
        return arr.tobytes()

    def packed_tris_bytes(self) -> bytes:
        """Pack triangles into 48-byte WGSL struct (v0:vec4, e1:vec4, e2:vec4)."""
        t = self.tri_v0.shape[0]
        arr = np.zeros((t, 12), dtype=np.float32)
        arr[:, 0:4] = self.tri_v0
        arr[:, 4:8] = self.tri_e1
        arr[:, 8:12] = self.tri_e2
        return arr.tobytes()


def build_bvh(positions: np.ndarray, indices: np.ndarray, max_leaf: int = 4) -> FlatBVH:
    """Build a top-down median-extent BVH over world-space triangles."""
    nt = int(indices.shape[0])
    if nt == 0:
        return FlatBVH(
            nodes_bounds=np.zeros((1, 8), dtype=np.float32),
            nodes_links=np.zeros((1, 4), dtype=np.int32),
            tri_v0=np.zeros((0, 4), dtype=np.float32),
            tri_e1=np.zeros((0, 4), dtype=np.float32),
            tri_e2=np.zeros((0, 4), dtype=np.float32),
        )

    p0 = positions[indices[:, 0]].astype(np.float32)
    p1 = positions[indices[:, 1]].astype(np.float32)
    p2 = positions[indices[:, 2]].astype(np.float32)
    t_min = np.minimum(np.minimum(p0, p1), p2)
    t_max = np.maximum(np.maximum(p0, p1), p2)
    t_ctr = (p0 + p1 + p2) * (1.0 / 3.0)

    order = np.arange(nt, dtype=np.int32)
    nodes_b: list[list[float]] = []
    nodes_l: list[list[int]] = []

    def build_node(start: int, end: int) -> int:
        nid = len(nodes_b)
        nodes_b.append([0.0] * 8)
        nodes_l.append([0, 0, 0, 0])

        sub = order[start:end]
        bmin = np.min(t_min[sub], axis=0)
        bmax = np.max(t_max[sub], axis=0)
        # Small pad to avoid degenerate zero-thickness slabs
        pad = 1e-5
        nodes_b[nid] = [
            float(bmin[0]) - pad,
            float(bmin[1]) - pad,
            float(bmin[2]) - pad,
            0.0,
            float(bmax[0]) + pad,
            float(bmax[1]) + pad,
            float(bmax[2]) + pad,
            0.0,
        ]
        count = end - start
        if count <= max_leaf:
            nodes_l[nid] = [start, 0, count, 0]
            return nid

        c_sub = t_ctr[sub]
        ext = np.max(c_sub, axis=0) - np.min(c_sub, axis=0)
        axis = int(np.argmax(ext))
        if float(ext[axis]) < 1e-6:
            nodes_l[nid] = [start, 0, count, 0]
            return nid

        local_ord = np.argsort(c_sub[:, axis], kind="mergesort")
        order[start:end] = sub[local_ord]
        mid = (start + end) // 2
        left = build_node(start, mid)
        right = build_node(mid, end)
        nodes_l[nid] = [left, right, 0, 0]
        return nid

    build_node(0, nt)

    sp0 = p0[order]
    sp1 = p1[order]
    sp2 = p2[order]
    v0 = np.zeros((nt, 4), dtype=np.float32)
    e1 = np.zeros((nt, 4), dtype=np.float32)
    e2 = np.zeros((nt, 4), dtype=np.float32)
    v0[:, :3] = sp0
    e1[:, :3] = sp1 - sp0
    e2[:, :3] = sp2 - sp0

    return FlatBVH(
        nodes_bounds=np.asarray(nodes_b, dtype=np.float32),
        nodes_links=np.asarray(nodes_l, dtype=np.int32),
        tri_v0=v0,
        tri_e1=e1,
        tri_e2=e2,
    )


def raycast_any_hit_cpu(
    bvh: FlatBVH,
    origins: np.ndarray,
    dirs: np.ndarray,
    t_min: float = 1e-3,
    t_max: float = 1.0,
) -> np.ndarray:
    """Fast vectorized Moller-Trumbore shadow-ray query against a subset/batch of rays.

    For CPU fallback AO, uses chunked triangle testing over BVH-cullable bounds.
    """
    n_rays = origins.shape[0]
    nt = bvh.tri_v0.shape[0]
    if n_rays == 0 or nt == 0:
        return np.zeros(n_rays, dtype=bool)

    hits = np.zeros(n_rays, dtype=bool)
    v0 = bvh.tri_v0[:, :3]
    e1 = bvh.tri_e1[:, :3]
    e2 = bvh.tri_e2[:, :3]

    # Process in chunks to keep memory compact and exit early on already-hit rays
    tri_chunk = 256
    for t_start in range(0, nt, tri_chunk):
        active = np.nonzero(~hits)[0]
        if len(active) == 0:
            break
        o = origins[active]  # (A, 3)
        d = dirs[active]  # (A, 3)
        t_end = min(nt, t_start + tri_chunk)
        cv0 = v0[t_start:t_end]  # (C, 3)
        ce1 = e1[t_start:t_end]
        ce2 = e2[t_start:t_end]

        # Broadcast (A, C, 3)
        pvec = np.cross(d[:, None, :], ce2[None, :, :])
        det = np.sum(ce1[None, :, :] * pvec, axis=2)
        valid = np.abs(det) > 1e-7
        inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
        tvec = o[:, None, :] - cv0[None, :, :]
        u = np.sum(tvec * pvec, axis=2) * inv_det
        valid &= (u >= 0.0) & (u <= 1.0)
        qvec = np.cross(tvec, ce1[None, :, :])
        v = np.sum(d[:, None, :] * qvec, axis=2) * inv_det
        valid &= (v >= 0.0) & (u + v <= 1.0)
        t = np.sum(ce2[None, :, :] * qvec, axis=2) * inv_det
        valid &= (t > t_min) & (t < t_max)
        any_h = np.any(valid, axis=1)
        hits[active[any_h]] = True

    return hits


def raycast_closest_hit_cpu(
    bvh: FlatBVH,
    origins: np.ndarray,
    dirs: np.ndarray,
    t_min: float = 1e-4,
    t_max: float = 1e4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """BVH-accelerated closest-hit raycast returning (hit_mask, hit_t, hit_pos, hit_normal)."""
    n_rays = int(origins.shape[0])
    hit_mask = np.zeros(n_rays, dtype=bool)
    hit_t = np.full(n_rays, t_max, dtype=np.float32)
    hit_pos = np.zeros((n_rays, 3), dtype=np.float32)
    hit_nrm = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (n_rays, 1))

    nt = int(bvh.tri_v0.shape[0])
    if n_rays == 0 or nt == 0:
        return hit_mask, hit_t, hit_pos, hit_nrm

    nb = bvh.nodes_bounds
    nl = bvh.nodes_links
    v0 = bvh.tri_v0[:, :3]
    e1 = bvh.tri_e1[:, :3]
    e2 = bvh.tri_e2[:, :3]

    # Precompute unit face normals for triangles
    fn = np.cross(e1, e2)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = (fn / np.where(fn_len > 1e-8, fn_len, 1.0)).astype(np.float32)

    for ri in range(n_rays):
        ox, oy, oz = float(origins[ri, 0]), float(origins[ri, 1]), float(origins[ri, 2])
        dx, dy, dz = float(dirs[ri, 0]), float(dirs[ri, 1]), float(dirs[ri, 2])
        inv_dx = 1.0 / dx if abs(dx) > 1e-9 else 1e30
        inv_dy = 1.0 / dy if abs(dy) > 1e-9 else 1e30
        inv_dz = 1.0 / dz if abs(dz) > 1e-9 else 1e30

        best_t = float(t_max)
        best_tri = -1
        stack = [0]

        while stack:
            nid = stack.pop()
            b = nb[nid]
            # Slab test
            t1x = (float(b[0]) - ox) * inv_dx
            t2x = (float(b[4]) - ox) * inv_dx
            tmin_v = t1x if t1x < t2x else t2x
            tmax_v = t2x if t1x < t2x else t1x

            t1y = (float(b[1]) - oy) * inv_dy
            t2y = (float(b[5]) - oy) * inv_dy
            tymin = t1y if t1y < t2y else t2y
            tymax = t2y if t1y < t2y else t1y
            if tymin > tmin_v:
                tmin_v = tymin
            if tymax < tmax_v:
                tmax_v = tymax

            t1z = (float(b[2]) - oz) * inv_dz
            t2z = (float(b[6]) - oz) * inv_dz
            tzmin = t1z if t1z < t2z else t2z
            tzmax = t2z if t1z < t2z else t1z
            if tzmin > tmin_v:
                tmin_v = tzmin
            if tzmax < tmax_v:
                tmax_v = tzmax

            if tmax_v < max(t_min, tmin_v) or tmin_v > best_t:
                continue

            count = int(nl[nid, 2])
            if count > 0:
                first = int(nl[nid, 0])
                for ti in range(first, first + count):
                    e1x, e1y, e1z = float(e1[ti, 0]), float(e1[ti, 1]), float(e1[ti, 2])
                    e2x, e2y, e2z = float(e2[ti, 0]), float(e2[ti, 1]), float(e2[ti, 2])
                    px = dy * e2z - dz * e2y
                    py = dz * e2x - dx * e2z
                    pz = dx * e2y - dy * e2x
                    det = e1x * px + e1y * py + e1z * pz
                    if abs(det) < 1e-8:
                        continue
                    inv_det = 1.0 / det
                    tx = ox - float(v0[ti, 0])
                    ty = oy - float(v0[ti, 1])
                    tz = oz - float(v0[ti, 2])
                    u = (tx * px + ty * py + tz * pz) * inv_det
                    if u < -1e-5 or u > 1.0 + 1e-5:
                        continue
                    qx = ty * e1z - tz * e1y
                    qy = tz * e1x - tx * e1z
                    qz = tx * e1y - ty * e1x
                    v = (dx * qx + dy * qy + dz * qz) * inv_det
                    if v < -1e-5 or u + v > 1.0 + 1e-5:
                        continue
                    t = (e2x * qx + e2y * qy + e2z * qz) * inv_det
                    if t_min < t < best_t:
                        best_t = t
                        best_tri = ti
            else:
                stack.append(int(nl[nid, 1]))
                stack.append(int(nl[nid, 0]))

        if best_tri >= 0:
            hit_mask[ri] = True
            hit_t[ri] = best_t
            hit_pos[ri] = [ox + dx * best_t, oy + dy * best_t, oz + dz * best_t]
            n = fn[best_tri]
            # Orient normal opposing ray if needed
            if n[0] * dx + n[1] * dy + n[2] * dz > 0.0:
                hit_nrm[ri] = -n
            else:
                hit_nrm[ri] = n

    return hit_mask, hit_t, hit_pos, hit_nrm
