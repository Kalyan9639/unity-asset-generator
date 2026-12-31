"""Non-destructive spatial deformation operators on EditableMesh."""

from __future__ import annotations

import math

import numpy as np

from assetforge.core.fields import Field, FieldContext, fbm_3d
from assetforge.geometry.editable_mesh import EditableMesh


def bend(mesh: EditableMesh, angle_deg: float = 30.0, axis: str = "y", bend_dir: str = "x") -> EditableMesh:
    """Bend mesh smoothly along `axis` curving toward `bend_dir`."""
    out = mesh.copy()
    if abs(angle_deg) < 1e-4 or out.num_vertices == 0:
        return out
    ax = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    bd = {"x": 0, "y": 1, "z": 2}[bend_dir.lower()]
    if ax == bd:
        raise ValueError("bend axis and bend_dir must differ")

    pos = out.positions.astype(np.float64)
    lo = float(np.min(pos[:, ax]))
    hi = float(np.max(pos[:, ax]))
    span = max(hi - lo, 1e-6)
    rad = math.radians(angle_deg)
    k = rad / span  # curvature
    R = 1.0 / k
    mid = 0.5 * (lo + hi)

    for i in range(len(pos)):
        s = pos[i, ax] - mid
        theta = s * k
        r_local = R - pos[i, bd]
        pos[i, ax] = mid + r_local * math.sin(theta)
        pos[i, bd] = R - r_local * math.cos(theta)

    out.positions = pos.astype(np.float32)
    out.invalidate_topology()
    return out


def taper(mesh: EditableMesh, factor: float = 0.5, axis: str = "y") -> EditableMesh:
    """Linearly scale cross-section along `axis` from 1.0 (bottom) to `factor` (top)."""
    out = mesh.copy()
    if out.num_vertices == 0:
        return out
    ax = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    others = [i for i in (0, 1, 2) if i != ax]
    pos = out.positions.astype(np.float64)
    lo = float(np.min(pos[:, ax]))
    hi = float(np.max(pos[:, ax]))
    span = max(hi - lo, 1e-6)
    t = (pos[:, ax] - lo) / span
    s = 1.0 + t * (float(factor) - 1.0)
    for o in others:
        pos[:, o] *= s
    out.positions = pos.astype(np.float32)
    out.invalidate_topology()
    return out


def twist(mesh: EditableMesh, angle_deg: float = 45.0, axis: str = "y") -> EditableMesh:
    """Twist cross-section around `axis` linearly from 0 to `angle_deg`."""
    out = mesh.copy()
    if abs(angle_deg) < 1e-4 or out.num_vertices == 0:
        return out
    ax = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    u, v = [i for i in (0, 1, 2) if i != ax]
    pos = out.positions.astype(np.float64)
    lo = float(np.min(pos[:, ax]))
    hi = float(np.max(pos[:, ax]))
    span = max(hi - lo, 1e-6)
    t = (pos[:, ax] - lo) / span
    ang = t * math.radians(angle_deg)
    ca = np.cos(ang)
    sa = np.sin(ang)
    pu, pv = pos[:, u].copy(), pos[:, v].copy()
    pos[:, u] = pu * ca - pv * sa
    pos[:, v] = pu * sa + pv * ca
    out.positions = pos.astype(np.float32)
    out.invalidate_topology()
    return out


def noise_warp(
    mesh: EditableMesh,
    amplitude: float = 0.02,
    scale: float = 3.0,
    octaves: int = 3,
    seed: int = 42,
) -> EditableMesh:
    """Displace vertices organically with deterministic 3D fBm vector field."""
    out = mesh.copy()
    if out.num_vertices == 0 or abs(amplitude) < 1e-7:
        return out
    dx = fbm_3d(out.positions, scale=scale, octaves=octaves, seed=seed)
    dy = fbm_3d(out.positions, scale=scale, octaves=octaves, seed=seed + 97)
    dz = fbm_3d(out.positions, scale=scale, octaves=octaves, seed=seed + 193)
    out.positions = (out.positions + np.stack([dx, dy, dz], axis=1) * np.float32(amplitude)).astype(np.float32)
    out.invalidate_topology()
    return out


def displace_along_normal(
    mesh: EditableMesh,
    amount: float = 0.02,
    field: Field | None = None,
    seed: int = 42,
) -> EditableMesh:
    """Displace vertices along vertex normals, modulated optionally by a lazy Field."""
    out = mesh.copy()
    if out.num_vertices == 0:
        return out
    vn = out.vertex_normals()
    if field is None:
        disp = np.full(out.num_vertices, float(amount), dtype=np.float32)
    else:
        ctx = FieldContext(positions=out.positions, normals=vn, attributes=out.vert_attrs, seed=seed)
        disp = field.evaluate(ctx) * np.float32(amount)
    out.positions = (out.positions + vn * disp[:, None]).astype(np.float32)
    out.invalidate_topology()
    return out
