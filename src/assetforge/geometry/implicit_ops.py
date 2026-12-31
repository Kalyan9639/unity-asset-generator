"""Implicit 3D SDF composition and vectorized Marching Tetrahedra surface extraction.

Uses Kuhn's 6-tetrahedra cube decomposition: 100% unambiguous, zero lookup-table
bugs, watertight manifold output with consistent outward CCW winding, and fast
NumPy vectorized evaluation (no per-voxel Python callbacks).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from assetforge.core.fields import fbm_3d, voronoi_3d
from assetforge.core.types import Mat4
from assetforge.geometry.editable_mesh import EditableMesh
from assetforge.geometry.topology_ops import weld_vertices
from assetforge.geometry.uv_ops import smart_uv_project

# Kuhn decomposition of the unit cube [0,1]^3 into 6 consistent tetrahedra sharing main diagonal (0,7)
# Cube corner index: bit0=x, bit1=y, bit2=z
_CUBE_OFFSETS = np.array(
    [
        [0, 0, 0],  # 0
        [1, 0, 0],  # 1
        [0, 1, 0],  # 2
        [1, 1, 0],  # 3
        [0, 0, 1],  # 4
        [1, 0, 1],  # 5
        [0, 1, 1],  # 6
        [1, 1, 1],  # 7
    ],
    dtype=np.int32,
)

_TETS = (
    (0, 5, 1, 7),
    (0, 1, 3, 7),
    (0, 3, 2, 7),
    (0, 2, 6, 7),
    (0, 6, 4, 7),
    (0, 4, 5, 7),
)


def _interp_edge(p0: np.ndarray, p1: np.ndarray, v0: np.ndarray, v1: np.ndarray) -> np.ndarray:
    denom = v1 - v0
    safe = np.where(np.abs(denom) > 1e-8, denom, 1.0)
    t = np.clip(-v0 / safe, 0.0, 1.0)[:, None]
    return (p0 + (p1 - p0) * t).astype(np.float32)


def extract_isosurface(
    sdf_values: np.ndarray,
    bounds_min: tuple[float, float, float],
    bounds_max: tuple[float, float, float],
    *,
    iso: float = 0.0,
) -> EditableMesh:
    """Extract a watertight triangle mesh from a 3D scalar SDF grid (nx, ny, nz)."""
    nx, ny, nz = sdf_values.shape
    bmin = np.asarray(bounds_min, dtype=np.float32)
    bmax = np.asarray(bounds_max, dtype=np.float32)
    step = (bmax - bmin) / np.array([nx - 1, ny - 1, nz - 1], dtype=np.float32)
    field = (sdf_values - np.float32(iso)).astype(np.float32)

    # Cell corner values: shape (nx-1, ny-1, nz-1, 8)
    cx, cy, cz = nx - 1, ny - 1, nz - 1
    corners = np.empty((cx, cy, cz, 8), dtype=np.float32)
    for ci, (ox, oy, oz) in enumerate(_CUBE_OFFSETS):
        corners[:, :, :, ci] = field[ox : ox + cx, oy : oy + cy, oz : oz + cz]

    # Quick cull cubes that don't straddle 0
    active_mask = (np.min(corners, axis=3) <= 0.0) & (np.max(corners, axis=3) >= 0.0)
    ai, aj, ak = np.nonzero(active_mask)
    if len(ai) == 0:
        return EditableMesh(positions=np.zeros((0, 3), dtype=np.float32), faces=[])

    ijk = np.stack([ai, aj, ak], axis=1).astype(np.float32)
    c_vals = corners[ai, aj, ak]  # (A, 8)
    c_pos = bmin[None, None, :] + (ijk[:, None, :] + _CUBE_OFFSETS[None, :, :].astype(np.float32)) * step[None, None, :]

    all_tris: list[np.ndarray] = []

    def emit_oriented(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, grad_ref: np.ndarray) -> None:
        # Ensure triangle normal points along positive SDF gradient (outside)
        n = np.cross(p1 - p0, p2 - p0)
        flip = np.sum(n * grad_ref, axis=1) < 0.0
        q1 = np.where(flip[:, None], p2, p1)
        q2 = np.where(flip[:, None], p1, p2)
        all_tris.append(np.stack([p0, q1, q2], axis=1))

    for t0, t1, t2, t3 in _TETS:
        tv = np.stack([c_vals[:, t0], c_vals[:, t1], c_vals[:, t2], c_vals[:, t3]], axis=1)  # (A, 4)
        tp = np.stack([c_pos[:, t0], c_pos[:, t1], c_pos[:, t2], c_pos[:, t3]], axis=1)  # (A, 4, 3)
        inside = tv < 0.0
        cnt = np.sum(inside, axis=1)

        # Case 1 or 3 inside: 1 triangle
        for target_cnt, neg_sign in ((1, True), (3, False)):
            mask = cnt == target_cnt
            if not np.any(mask):
                continue
            sv = tv[mask]
            sp = tp[mask]
            si = inside[mask] if neg_sign else ~inside[mask]
            # Pick the lone vertex index (0..3)
            lone = np.argmax(si, axis=1)
            idx_m = np.arange(len(sv))
            o0 = lone
            o1 = (lone + 1) % 4
            o2 = (lone + 2) % 4
            o3 = (lone + 3) % 4

            p0, v0 = sp[idx_m, o0], sv[idx_m, o0]
            p1, v1 = sp[idx_m, o1], sv[idx_m, o1]
            p2, v2 = sp[idx_m, o2], sv[idx_m, o2]
            p3, v3 = sp[idx_m, o3], sv[idx_m, o3]

            e01 = _interp_edge(p0, p1, v0, v1)
            e02 = _interp_edge(p0, p2, v0, v2)
            e03 = _interp_edge(p0, p3, v0, v3)
            # Outward vector points from inside toward outside
            out_dir = ((p1 + p2 + p3) / 3.0 - p0) if neg_sign else (p0 - (p1 + p2 + p3) / 3.0)
            emit_oriented(e01, e02, e03, out_dir)

        # Case 2 inside: 1 quad = 2 triangles
        mask2 = cnt == 2
        if np.any(mask2):
            sv = tv[mask2]
            sp = tp[mask2]
            si = inside[mask2]
            # Collect the two inside and two outside vertices
            m_len = len(sv)
            i_idx = np.zeros((m_len, 2), dtype=np.int32)
            o_idx = np.zeros((m_len, 2), dtype=np.int32)
            for row in range(m_len):
                ins = np.nonzero(si[row])[0]
                outs = np.nonzero(~si[row])[0]
                i_idx[row] = ins
                o_idx[row] = outs
            r_arr = np.arange(m_len)
            pi0, vi0 = sp[r_arr, i_idx[:, 0]], sv[r_arr, i_idx[:, 0]]
            pi1, vi1 = sp[r_arr, i_idx[:, 1]], sv[r_arr, i_idx[:, 1]]
            po0, vo0 = sp[r_arr, o_idx[:, 0]], sv[r_arr, o_idx[:, 0]]
            po1, vo1 = sp[r_arr, o_idx[:, 1]], sv[r_arr, o_idx[:, 1]]

            a = _interp_edge(pi0, po0, vi0, vo0)
            b = _interp_edge(pi0, po1, vi0, vo1)
            c = _interp_edge(pi1, po1, vi1, vo1)
            d = _interp_edge(pi1, po0, vi1, vo0)
            out_dir = ((po0 + po1) - (pi0 + pi1)) * 0.5
            emit_oriented(a, b, c, out_dir)
            emit_oriented(a, c, d, out_dir)

    if not all_tris:
        return EditableMesh(positions=np.zeros((0, 3), dtype=np.float32), faces=[])

    tris_np = np.concatenate(all_tris, axis=0)  # (T, 3, 3)
    nt = tris_np.shape[0]
    positions = tris_np.reshape(-1, 3).astype(np.float32)
    faces = [[i * 3, i * 3 + 1, i * 3 + 2] for i in range(nt)]
    raw = EditableMesh(positions=positions, faces=faces)
    welded = weld_vertices(raw, tolerance=float(np.min(step)) * 1e-3)
    welded.ensure_outward_winding()
    return welded


def _worley_3d_f1(pts: np.ndarray, scale: float, seed: int) -> np.ndarray:
    """Fast vectorized 3D Worley cellular distance (F1) for rock strata/fracturing."""
    p = pts.astype(np.float32) * np.float32(scale)
    cell = np.floor(p).astype(np.int32)
    frac = p - cell.astype(np.float32)
    min_d2 = np.full(len(pts), 1e9, dtype=np.float32)
    s_term = np.uint32(((seed & 0xFFFFFFFF) * 1274126177) & 0xFFFFFFFF)
    with np.errstate(over="ignore"):
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                for oz in (-1, 0, 1):
                    cx = (cell[:, 0] + ox).astype(np.uint32)
                    cy = (cell[:, 1] + oy).astype(np.uint32)
                    cz = (cell[:, 2] + oz).astype(np.uint32)
                    h = cx * np.uint32(374761393) + cy * np.uint32(668265263) + cz * np.uint32(2147483647) + s_term
                    h1 = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
                    jx = ((h1 ^ (h1 >> np.uint32(16))).astype(np.float32)) * (1.0 / 4294967296.0)
                    h2 = (h1 * np.uint32(2246822519)) ^ (h >> np.uint32(7))
                    jy = ((h2 ^ (h2 >> np.uint32(15))).astype(np.float32)) * (1.0 / 4294967296.0)
                    h3 = (h2 * np.uint32(3266489917)) ^ (h1 >> np.uint32(9))
                    jz = ((h3 ^ (h3 >> np.uint32(16))).astype(np.float32)) * (1.0 / 4294967296.0)
                    dx = ox + jx - frac[:, 0]
                    dy = oy + jy - frac[:, 1]
                    dz = oz + jz - frac[:, 2]
                    d2 = dx * dx + dy * dy + dz * dz
                    min_d2 = np.minimum(min_d2, d2)
    return np.sqrt(min_d2).astype(np.float32)


def make_sdf_rock(
    size: float = 0.8,
    irregularity: float = 0.35,
    flatness: float = 0.3,
    resolution: int = 24,
    seed: int = 42,
) -> EditableMesh:
    """Generate a faceted realistic rock via 3D SDF + fBm + Voronoi chipping + Marching Tetrahedra."""
    res = max(14, min(42, int(resolution)))
    rx = float(size) * 0.55
    ry = float(size) * 0.5 * max(0.35, 1.0 - float(flatness) * 0.6)
    rz = float(size) * 0.48
    pad = max(rx, ry, rz) * (0.55 + float(irregularity) * 0.4)
    bmin = (-rx - pad, -ry - pad, -rz - pad)
    bmax = (rx + pad, ry + pad, rz + pad)

    xs = np.linspace(bmin[0], bmax[0], res, dtype=np.float32)
    ys = np.linspace(bmin[1], bmax[1], res, dtype=np.float32)
    zs = np.linspace(bmin[2], bmax[2], res, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)

    # Ellipsoid base SDF
    q = np.stack([pts[:, 0] / rx, pts[:, 1] / ry, pts[:, 2] / rz], axis=1)
    d = (np.linalg.norm(q, axis=1) - 1.0) * min(rx, ry, rz)

    # Multi-octave organic shape breakup + bold Worley rock facets/ledges
    irr = max(0.0, min(0.9, float(irregularity)))
    n_macro = fbm_3d(pts, scale=1.9 / max(size, 0.1), octaves=4, seed=seed)
    wor = _worley_3d_f1(pts, scale=3.1 / max(size, 0.1), seed=seed + 311)
    # Angular planar rock facets: sharp ridges from abs(n_macro) + deep Voronoi chip carving
    faceted = (1.0 - np.abs(n_macro)) - 0.5
    d = d + n_macro * (size * 0.18 * irr) + faceted * (size * 0.12 * irr) + (wor - 0.42) * (size * 0.24 * irr)

    # Flatten underside slightly so rock sits solidly on ground plane
    ground_cut = -(pts[:, 1] + ry * 0.62)
    # Smooth max with ground cut plane
    k = size * 0.06
    h = np.clip(0.5 + 0.5 * (ground_cut - d) / max(k, 1e-4), 0.0, 1.0)
    d = d * (1.0 - h) + ground_cut * h + k * h * (1.0 - h)

    mesh = extract_isosurface(d.reshape(res, res, res), bmin, bmax, iso=0.0)
    # Re-center XZ and seat bottom on Y=0
    if mesh.num_vertices > 0:
        b = mesh.bounds()
        bc = b.base_center
        mesh.positions = (mesh.positions - bc[None, :]).astype(np.float32)
        mesh.invalidate_topology()
    return smart_uv_project(mesh, angle_limit_deg=55.0, tile_size_m=max(size, 0.25))


# ==============================================================================
# General Composable 3D SDF Volume AST + Hermite QEF Dual Contouring (v2.0)
# ==============================================================================


class SDFVolume(ABC):
    """Composable signed distance field evaluated vectorized over (N, 3) float32 points."""

    @abstractmethod
    def evaluate(self, pts: np.ndarray) -> np.ndarray:
        """Return signed distance float32 (N,) — negative inside, positive outside."""

    def gradient(self, pts: np.ndarray, eps: float = 1e-3) -> np.ndarray:
        """Central-difference unit normal gradient (N, 3) float32."""
        p = np.asarray(pts, dtype=np.float32)
        e = np.float32(eps)
        gx = self.evaluate(p + np.array([e, 0.0, 0.0], dtype=np.float32)) - self.evaluate(
            p - np.array([e, 0.0, 0.0], dtype=np.float32)
        )
        gy = self.evaluate(p + np.array([0.0, e, 0.0], dtype=np.float32)) - self.evaluate(
            p - np.array([0.0, e, 0.0], dtype=np.float32)
        )
        gz = self.evaluate(p + np.array([0.0, 0.0, e], dtype=np.float32)) - self.evaluate(
            p - np.array([0.0, 0.0, e], dtype=np.float32)
        )
        g = np.stack([gx, gy, gz], axis=1)
        ln = np.linalg.norm(g, axis=1, keepdims=True)
        return (g / np.where(ln > 1e-8, ln, 1.0)).astype(np.float32)


@dataclass(frozen=True)
class SDFSphere(SDFVolume):
    radius: float = 0.5
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def evaluate(self, pts: np.ndarray) -> np.ndarray:
        c = np.asarray(self.center, dtype=np.float32)
        return (np.linalg.norm(pts - c[None, :], axis=1) - np.float32(self.radius)).astype(np.float32)


@dataclass(frozen=True)
class SDFBox(SDFVolume):
    size: tuple[float, float, float] = (1.0, 1.0, 1.0)
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rounding: float = 0.0

    def evaluate(self, pts: np.ndarray) -> np.ndarray:
        c = np.asarray(self.center, dtype=np.float32)
        b = np.asarray(self.size, dtype=np.float32) * np.float32(0.5) - np.float32(self.rounding)
        b = np.maximum(b, np.float32(1e-4))
        q = np.abs(pts - c[None, :]) - b[None, :]
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(np.max(q, axis=1), 0.0)
        return (outside + inside - np.float32(self.rounding)).astype(np.float32)


@dataclass(frozen=True)
class SDFCapsule(SDFVolume):
    a: tuple[float, float, float] = (0.0, -0.4, 0.0)
    b: tuple[float, float, float] = (0.0, 0.4, 0.0)
    radius: float = 0.2

    def evaluate(self, pts: np.ndarray) -> np.ndarray:
        pa = pts - np.asarray(self.a, dtype=np.float32)[None, :]
        ba = (np.asarray(self.b, dtype=np.float32) - np.asarray(self.a, dtype=np.float32))
        baba = max(float(np.dot(ba, ba)), 1e-8)
        h = np.clip(np.sum(pa * ba[None, :], axis=1) / baba, 0.0, 1.0)
        return (np.linalg.norm(pa - ba[None, :] * h[:, None], axis=1) - np.float32(self.radius)).astype(np.float32)


@dataclass(frozen=True)
class SDFTorus(SDFVolume):
    major_radius: float = 0.4
    minor_radius: float = 0.12
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def evaluate(self, pts: np.ndarray) -> np.ndarray:
        p = pts - np.asarray(self.center, dtype=np.float32)[None, :]
        qx = np.sqrt(p[:, 0] ** 2 + p[:, 2] ** 2) - np.float32(self.major_radius)
        qy = p[:, 1]
        return (np.sqrt(qx * qx + qy * qy) - np.float32(self.minor_radius)).astype(np.float32)


@dataclass(frozen=True)
class SDFCylinder(SDFVolume):
    radius: float = 0.35
    height: float = 1.0
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def evaluate(self, pts: np.ndarray) -> np.ndarray:
        p = pts - np.asarray(self.center, dtype=np.float32)[None, :]
        dx = np.sqrt(p[:, 0] ** 2 + p[:, 2] ** 2) - np.float32(self.radius)
        dy = np.abs(p[:, 1]) - np.float32(self.height * 0.5)
        out = np.sqrt(np.maximum(dx, 0.0) ** 2 + np.maximum(dy, 0.0) ** 2)
        ins = np.minimum(np.maximum(dx, dy), 0.0)
        return (out + ins).astype(np.float32)


@dataclass(frozen=True)
class SDFPlane(SDFVolume):
    normal: tuple[float, float, float] = (0.0, 1.0, 0.0)
    offset: float = 0.0

    def evaluate(self, pts: np.ndarray) -> np.ndarray:
        n = np.asarray(self.normal, dtype=np.float32)
        n = n / max(float(np.linalg.norm(n)), 1e-8)
        return (np.sum(pts * n[None, :], axis=1) - np.float32(self.offset)).astype(np.float32)


@dataclass(frozen=True)
class SDFCSG(SDFVolume):
    a: SDFVolume
    b: SDFVolume
    op: str = "union"  # union | subtract | intersect | smooth_union | smooth_subtract | smooth_intersect
    k: float = 0.1

    def evaluate(self, pts: np.ndarray) -> np.ndarray:
        da = self.a.evaluate(pts)
        db = self.b.evaluate(pts)
        op = self.op.lower()
        k = max(float(self.k), 1e-4)
        if op == "union":
            return np.minimum(da, db).astype(np.float32)
        if op in ("subtract", "difference"):
            return np.maximum(da, -db).astype(np.float32)
        if op in ("intersect", "intersection"):
            return np.maximum(da, db).astype(np.float32)
        if op == "smooth_union":
            h = np.clip(0.5 + 0.5 * (db - da) / k, 0.0, 1.0)
            return (db * (1.0 - h) + da * h - k * h * (1.0 - h)).astype(np.float32)
        if op == "smooth_subtract":
            h = np.clip(0.5 - 0.5 * (db + da) / k, 0.0, 1.0)
            return (da * (1.0 - h) + (-db) * h + k * h * (1.0 - h)).astype(np.float32)
        if op == "smooth_intersect":
            h = np.clip(0.5 - 0.5 * (db - da) / k, 0.0, 1.0)
            return (db * (1.0 - h) + da * h + k * h * (1.0 - h)).astype(np.float32)
        raise ValueError(f"Unknown SDF CSG op: {self.op!r}")


@dataclass(frozen=True)
class SDFDisplace(SDFVolume):
    source: SDFVolume
    mode: str = "fbm"  # fbm | voronoi
    amplitude: float = 0.08
    scale: float = 2.5
    octaves: int = 4
    seed: int = 42

    def evaluate(self, pts: np.ndarray) -> np.ndarray:
        d = self.source.evaluate(pts)
        if self.mode.lower() == "voronoi":
            n = voronoi_3d(pts, scale=self.scale, mode="f1", seed=self.seed) - 0.5
        else:
            n = fbm_3d(pts, scale=self.scale, octaves=self.octaves, seed=self.seed)
        return (d + n * np.float32(self.amplitude)).astype(np.float32)


@dataclass(frozen=True)
class SDFTransform(SDFVolume):
    source: SDFVolume
    matrix: Mat4

    def evaluate(self, pts: np.ndarray) -> np.ndarray:
        m = np.asarray(self.matrix, dtype=np.float64)
        inv = np.linalg.inv(m)
        # Approximate isotropic scale correction
        det_scale = abs(float(np.linalg.det(m[:3, :3]))) ** (1.0 / 3.0)
        local = (pts.astype(np.float64) @ inv[:3, :3].T + inv[:3, 3]).astype(np.float32)
        return (self.source.evaluate(local) * np.float32(max(det_scale, 1e-4))).astype(np.float32)


def extract_dual_contouring(
    sdf: SDFVolume,
    bounds_min: tuple[float, float, float],
    bounds_max: tuple[float, float, float],
    *,
    resolution: int = 28,
    iso: float = 0.0,
    qef_reg: float = 1e-2,
) -> EditableMesh:
    """Hermite QEF Dual Contouring extracting sharp-feature-preserving quad meshes from an SDFVolume."""
    res = max(8, min(64, int(resolution)))
    bmin = np.asarray(bounds_min, dtype=np.float64)
    bmax = np.asarray(bounds_max, dtype=np.float64)
    step = (bmax - bmin) / float(res - 1)

    xs = np.linspace(bmin[0], bmax[0], res, dtype=np.float32)
    ys = np.linspace(bmin[1], bmax[1], res, dtype=np.float32)
    zs = np.linspace(bmin[2], bmax[2], res, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    vals = (sdf.evaluate(pts) - np.float32(iso)).reshape((res, res, res))

    # 1. Identify all sign-changing grid edges along X, Y, Z axes and compute exact Hermite crossings
    # Edge arrays:
    #   ex: (res-1, res, res) edge from (i,j,k) to (i+1,j,k)
    #   ey: (res, res-1, res) edge from (i,j,k) to (i,j+1,k)
    #   ez: (res, res, res-1) edge from (i,j,k) to (i,j,k+1)
    sx_flip = (vals[:-1, :, :] < 0.0) != (vals[1:, :, :] < 0.0)
    sy_flip = (vals[:, :-1, :] < 0.0) != (vals[:, 1:, :] < 0.0)
    sz_flip = (vals[:, :, :-1] < 0.0) != (vals[:, :, 1:] < 0.0)

    # Collect all crossing positions to batch-evaluate exact SDF gradients in ONE vectorized call!
    cross_pts: list[np.ndarray] = []
    # Map (axis, i, j, k) -> crossing index
    edge_cross_idx: dict[tuple[int, int, int, int], int] = {}

    def _collect_axis(flip_mask: np.ndarray, axis: int) -> None:
        ii, jj, kk = np.nonzero(flip_mask)
        if len(ii) == 0:
            return
        if axis == 0:
            v0 = vals[ii, jj, kk]
            v1 = vals[ii + 1, jj, kk]
        elif axis == 1:
            v0 = vals[ii, jj, kk]
            v1 = vals[ii, jj + 1, kk]
        else:
            v0 = vals[ii, jj, kk]
            v1 = vals[ii, jj, kk + 1]
        denom = v1 - v0
        t = np.clip(-v0 / np.where(np.abs(denom) > 1e-8, denom, 1.0), 0.0, 1.0)
        p = np.stack([bmin[0] + ii * step[0], bmin[1] + jj * step[1], bmin[2] + kk * step[2]], axis=1)
        p[:, axis] += t * step[axis]
        base = sum(len(c) for c in cross_pts)
        cross_pts.append(p.astype(np.float32))
        for idx_local, (a, b, c) in enumerate(zip(ii.tolist(), jj.tolist(), kk.tolist())):
            edge_cross_idx[(axis, a, b, c)] = base + idx_local

    _collect_axis(sx_flip, 0)
    _collect_axis(sy_flip, 1)
    _collect_axis(sz_flip, 2)

    if not cross_pts:
        return EditableMesh(positions=np.zeros((0, 3), dtype=np.float32), faces=[])

    all_cross_p = np.concatenate(cross_pts, axis=0)
    grad_eps = float(np.min(step)) * 0.2
    all_cross_n = sdf.gradient(all_cross_p, eps=max(grad_eps, 1e-4)).astype(np.float64)
    all_cross_p64 = all_cross_p.astype(np.float64)

    # 2. Gather crossings per active cell (ci, cj, ck) and solve regularized 3x3 QEF
    cell_crossings: dict[tuple[int, int, int], list[int]] = {}

    def _assign_to_cells(axis: int, i: int, j: int, k: int, cidx: int) -> None:
        if axis == 0:
            for dj in (0, -1):
                for dk in (0, -1):
                    cj, ck = j + dj, k + dk
                    if 0 <= i < res - 1 and 0 <= cj < res - 1 and 0 <= ck < res - 1:
                        cell_crossings.setdefault((i, cj, ck), []).append(cidx)
        elif axis == 1:
            for di in (0, -1):
                for dk in (0, -1):
                    ci, ck = i + di, k + dk
                    if 0 <= ci < res - 1 and 0 <= j < res - 1 and 0 <= ck < res - 1:
                        cell_crossings.setdefault((ci, j, ck), []).append(cidx)
        else:
            for di in (0, -1):
                for dj in (0, -1):
                    ci, cj = i + di, j + dj
                    if 0 <= ci < res - 1 and 0 <= cj < res - 1 and 0 <= k < res - 1:
                        cell_crossings.setdefault((ci, cj, k), []).append(cidx)

    for (ax, i, j, k), cidx in edge_cross_idx.items():
        _assign_to_cells(ax, i, j, k, cidx)

    cell_vid: dict[tuple[int, int, int], int] = {}
    vert_positions: list[list[float]] = []
    reg_eye = np.eye(3, dtype=np.float64) * float(qef_reg)

    for (ci, cj, ck), c_list in cell_crossings.items():
        ps = all_cross_p64[c_list]  # (K, 3)
        ns = all_cross_n[c_list]  # (K, 3)
        mass_pt = np.mean(ps, axis=0)
        # Solve relative to mass_pt: min || A (x - m) - b ||^2 + reg * ||x - m||^2
        # where plane equation is n · (x - p_i) = 0 => n · (x - m) = n · (p_i - m)
        b_vec = np.sum(ns * (ps - mass_pt[None, :]), axis=1)
        ata = ns.T @ ns + reg_eye
        atb = ns.T @ b_vec
        try:
            dx = np.linalg.solve(ata, atb)
            vx = mass_pt + dx
        except np.linalg.LinAlgError:
            vx = mass_pt

        # Clamp strictly inside the cell bounds to guarantee fold-free quads
        c_lo = bmin + np.array([ci, cj, ck], dtype=np.float64) * step
        c_hi = c_lo + step
        vx = np.clip(vx, c_lo, c_hi)
        cell_vid[(ci, cj, ck)] = len(vert_positions)
        vert_positions.append([float(vx[0]), float(vx[1]), float(vx[2])])

    # 3. Emit one dual quad around every interior sign-changing grid edge
    faces: list[list[int]] = []
    for (ax, i, j, k), _cidx in edge_cross_idx.items():
        if ax == 0:
            if j == 0 or j == res - 1 or k == 0 or k == res - 1:
                continue
            v00 = cell_vid.get((i, j - 1, k - 1))
            v10 = cell_vid.get((i, j, k - 1))
            v11 = cell_vid.get((i, j, k))
            v01 = cell_vid.get((i, j - 1, k))
            if None in (v00, v10, v11, v01):
                continue
            # Positive outward normal along +X when vals[i,j,k] < 0 and vals[i+1,j,k] >= 0
            if vals[i, j, k] < 0.0:
                faces.append([v00, v10, v11, v01])
            else:
                faces.append([v00, v01, v11, v10])
        elif ax == 1:
            if i == 0 or i == res - 1 or k == 0 or k == res - 1:
                continue
            v00 = cell_vid.get((i - 1, j, k - 1))
            v10 = cell_vid.get((i - 1, j, k))
            v11 = cell_vid.get((i, j, k))
            v01 = cell_vid.get((i, j, k - 1))
            if None in (v00, v10, v11, v01):
                continue
            if vals[i, j, k] < 0.0:
                faces.append([v00, v10, v11, v01])
            else:
                faces.append([v00, v01, v11, v10])
        else:
            if i == 0 or i == res - 1 or j == 0 or j == res - 1:
                continue
            v00 = cell_vid.get((i - 1, j - 1, k))
            v10 = cell_vid.get((i, j - 1, k))
            v11 = cell_vid.get((i, j, k))
            v01 = cell_vid.get((i - 1, j, k))
            if None in (v00, v10, v11, v01):
                continue
            if vals[i, j, k] < 0.0:
                faces.append([v00, v10, v11, v01])
            else:
                faces.append([v00, v01, v11, v10])

    if not faces:
        return EditableMesh(positions=np.zeros((0, 3), dtype=np.float32), faces=[])

    mesh = EditableMesh(positions=np.asarray(vert_positions, dtype=np.float32), faces=faces)
    mesh.ensure_outward_winding()
    return smart_uv_project(mesh, angle_limit_deg=45.0)


def extract_sdf_mesh(
    sdf: SDFVolume,
    bounds_min: tuple[float, float, float] = (-1.2, -1.2, -1.2),
    bounds_max: tuple[float, float, float] = (1.2, 1.2, 1.2),
    *,
    resolution: int = 28,
    method: str = "marching_tetrahedra",
    iso: float = 0.0,
) -> EditableMesh:
    """Extract an EditableMesh from any composable SDFVolume via Marching Tets or Dual Contouring."""
    m = str(method).lower()
    if m in ("dual_contouring", "dc", "qef"):
        return extract_dual_contouring(sdf, bounds_min, bounds_max, resolution=resolution, iso=iso)
    res = max(8, min(64, int(resolution)))
    xs = np.linspace(bounds_min[0], bounds_max[0], res, dtype=np.float32)
    ys = np.linspace(bounds_min[1], bounds_max[1], res, dtype=np.float32)
    zs = np.linspace(bounds_min[2], bounds_max[2], res, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    vals = sdf.evaluate(pts).reshape((res, res, res))
    mesh = extract_isosurface(vals, bounds_min, bounds_max, iso=iso)
    return smart_uv_project(mesh, angle_limit_deg=55.0)
