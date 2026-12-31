"""Canonical math, socket, domain, and bounds types for AssetForge.

Internal coordinate space: Right-handed, Y-up, meters, base-center pivot at (0, 0, 0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

Vec3 = tuple[float, float, float]
Mat4 = np.ndarray  # shape (4, 4), dtype float32


class SocketType(str, Enum):
    """Typed sockets enforced across the AssetGraph DAG."""

    MESH = "MESH"
    CURVE = "CURVE"
    PROFILE = "PROFILE"
    POINTS = "POINTS"
    FIELD = "FIELD"
    HEIGHTFIELD = "HEIGHTFIELD"
    SDF_VOLUME = "SDF_VOLUME"
    INSTANCE = "INSTANCE"
    MATERIAL = "MATERIAL"
    PART = "PART"
    PARTS = "PARTS"
    SCENE = "SCENE"
    COLLIDER = "COLLIDER"
    SCALAR = "SCALAR"
    VEC3 = "VEC3"
    ANY = "ANY"


class AttributeDomain(str, Enum):
    """Explicit domains on which mesh/scene attributes and Fields evaluate."""

    VERTEX = "vertex"
    EDGE = "edge"
    FACE = "face"
    CORNER = "corner"
    POINT = "point"
    INSTANCE = "instance"
    SCENE = "scene"


class UVMode(str, Enum):
    """Dual-mode UV architecture resolving tiling vs. baking conflicts."""

    UNIQUE_ATLAS = "unique_atlas"
    WORLD_TILE = "world_tile"


class ColliderMode(str, Enum):
    """Lightweight game-ready collision generation modes."""

    NONE = "none"
    BOX = "box"
    COMPOUND_BOXES = "compound_boxes"
    CONVEX_HULL = "convex_hull"
    TRIMESH = "trimesh"
    HEIGHTFIELD = "heightfield"


@dataclass(frozen=True)
class CurveData:
    """First-class 3D curve data block (polyline/spline samples + optional per-point radius & tangent)."""

    points: np.ndarray  # float32 (N, 3)
    radii: np.ndarray | None = None  # float32 (N,)
    tangents: np.ndarray | None = None  # float32 (N, 3)
    closed: bool = False

    @property
    def num_points(self) -> int:
        return int(self.points.shape[0])


@dataclass(frozen=True)
class Profile2D:
    """First-class 2D cross-section profile for curve sweeps, extrusions, and lofting."""

    points: np.ndarray  # float32 (M, 2)
    closed: bool = True

    @property
    def num_points(self) -> int:
        return int(self.points.shape[0])


@dataclass(frozen=True)
class PointCloud:
    """First-class point cloud with optional surface normals, xyzw quaternions, 3D scales, and attributes."""

    positions: np.ndarray  # float32 (N, 3)
    normals: np.ndarray | None = None  # float32 (N, 3)
    rotations: np.ndarray | None = None  # float32 (N, 4) xyzw quaternions
    scales: np.ndarray | None = None  # float32 (N, 3)
    attributes: dict[str, np.ndarray] | None = None

    @property
    def count(self) -> int:
        return int(self.positions.shape[0])

    def transforms(self) -> np.ndarray:
        """Build (N, 4, 4) float32 rigid/TRS transform matrices for every point."""
        n = self.count
        out = np.zeros((n, 4, 4), dtype=np.float32)
        if n == 0:
            return out
        out[:, 3, 3] = 1.0
        for i in range(n):
            p = self.positions[i]
            q = self.rotations[i] if self.rotations is not None else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            s = self.scales[i] if self.scales is not None else np.array([1.0, 1.0, 1.0], dtype=np.float32)
            out[i] = mat4_from_quat_trs(p, q, s)
        return out


@dataclass
class InstanceCollection:
    """Lightweight instanced mesh cloud referencing one prototype mesh + (N, 4, 4) transforms."""

    name: str
    prototype_mesh: Any  # EditableMesh
    material_slot: str
    transforms: np.ndarray  # float32 (N, 4, 4)
    smooth_angle_deg: float = 40.0
    double_sided: bool = False
    role: str = "instance"

    @property
    def count(self) -> int:
        return int(self.transforms.shape[0])


@dataclass(frozen=True)
class Bounds:
    """Axis-aligned 3D bounding box in meters."""

    min_pt: np.ndarray  # float32 (3,)
    max_pt: np.ndarray  # float32 (3,)

    @staticmethod
    def from_points(pts: np.ndarray) -> Bounds:
        if pts.size == 0:
            z = np.zeros(3, dtype=np.float32)
            return Bounds(z.copy(), z.copy())
        return Bounds(
            np.min(pts, axis=0).astype(np.float32),
            np.max(pts, axis=0).astype(np.float32),
        )

    @staticmethod
    def merge(items: list[Bounds]) -> Bounds:
        if not items:
            z = np.zeros(3, dtype=np.float32)
            return Bounds(z.copy(), z.copy())
        mins = np.stack([b.min_pt for b in items], axis=0)
        maxs = np.stack([b.max_pt for b in items], axis=0)
        return Bounds(np.min(mins, axis=0).astype(np.float32), np.max(maxs, axis=0).astype(np.float32))

    @property
    def size(self) -> np.ndarray:
        return (self.max_pt - self.min_pt).astype(np.float32)

    @property
    def center(self) -> np.ndarray:
        return ((self.min_pt + self.max_pt) * 0.5).astype(np.float32)

    @property
    def base_center(self) -> np.ndarray:
        return np.array(
            [
                (self.min_pt[0] + self.max_pt[0]) * 0.5,
                self.min_pt[1],
                (self.min_pt[2] + self.max_pt[2]) * 0.5,
            ],
            dtype=np.float32,
        )

    @property
    def radius(self) -> float:
        return float(np.linalg.norm(self.size) * 0.5)

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "min": [round(float(x), 6) for x in self.min_pt],
            "max": [round(float(x), 6) for x in self.max_pt],
            "size": [round(float(x), 6) for x in self.size],
            "center": [round(float(x), 6) for x in self.center],
        }


def mat4_identity() -> Mat4:
    return np.eye(4, dtype=np.float32)


def mat4_translate(x: float, y: float, z: float) -> Mat4:
    m = np.eye(4, dtype=np.float32)
    m[0, 3] = x
    m[1, 3] = y
    m[2, 3] = z
    return m


def mat4_scale(sx: float, sy: float, sz: float) -> Mat4:
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = sx
    m[1, 1] = sy
    m[2, 2] = sz
    return m


def mat4_rotate_x(angle_rad: float) -> Mat4:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    m = np.eye(4, dtype=np.float32)
    m[1, 1] = c
    m[1, 2] = -s
    m[2, 1] = s
    m[2, 2] = c
    return m


def mat4_rotate_y(angle_rad: float) -> Mat4:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = c
    m[0, 2] = s
    m[2, 0] = -s
    m[2, 2] = c
    return m


def mat4_rotate_z(angle_rad: float) -> Mat4:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = c
    m[0, 1] = -s
    m[1, 0] = s
    m[1, 1] = c
    return m


def mat4_rotate_euler_deg(rx: float, ry: float, rz: float) -> Mat4:
    """Intrinsic XYZ / extrinsic ZYX rotation matching standard T * Rz * Ry * Rx * S order."""
    return (
        mat4_rotate_z(math.radians(rz))
        @ mat4_rotate_y(math.radians(ry))
        @ mat4_rotate_x(math.radians(rx))
    ).astype(np.float32)


def mat4_trs(
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Mat4:
    t = mat4_translate(*translation)
    r = mat4_rotate_euler_deg(*rotation_deg)
    s = mat4_scale(*scale)
    return (t @ r @ s).astype(np.float32)


def mat4_rotate_axis_angle(axis: np.ndarray, angle_rad: float) -> Mat4:
    a = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(a)
    if n < 1e-12 or abs(angle_rad) < 1e-12:
        return mat4_identity()
    ux, uy, uz = a / n
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    omc = 1.0 - c
    m = np.array(
        [
            [c + ux * ux * omc, ux * uy * omc - uz * s, ux * uz * omc + uy * s, 0.0],
            [uy * ux * omc + uz * s, c + uy * uy * omc, uy * uz * omc - ux * s, 0.0],
            [uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return m


def mat4_from_basis(
    x_axis: np.ndarray, y_axis: np.ndarray, z_axis: np.ndarray, origin: np.ndarray
) -> Mat4:
    m = np.eye(4, dtype=np.float32)
    m[:3, 0] = x_axis
    m[:3, 1] = y_axis
    m[:3, 2] = z_axis
    m[:3, 3] = origin
    return m


def mat4_look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> Mat4:
    """Right-handed look-at view matrix (camera looks down -Z)."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    f = target - eye
    f /= max(np.linalg.norm(f), 1e-12)
    s = np.cross(f, up)
    sn = np.linalg.norm(s)
    if sn < 1e-9:
        fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        s = np.cross(f, fallback)
        sn = np.linalg.norm(s)
    s /= max(sn, 1e-12)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -np.dot(s, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m


def mat4_perspective_wgpu(fov_y_deg: float, aspect: float, near: float, far: float) -> Mat4:
    """Right-handed perspective projection mapping Z to WebGPU clip range [0, 1]."""
    f = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-6)
    m[1, 1] = f
    m[2, 2] = far / (near - far)
    m[2, 3] = (far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def mat4_ortho_wgpu(
    left: float, right: float, bottom: float, top: float, near: float, far: float
) -> Mat4:
    """Right-handed orthographic projection mapping Z to WebGPU clip range [0, 1]."""
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = 2.0 / max(right - left, 1e-6)
    m[1, 1] = 2.0 / max(top - bottom, 1e-6)
    m[2, 2] = 1.0 / (near - far)
    m[0, 3] = -(right + left) / max(right - left, 1e-6)
    m[1, 3] = -(top + bottom) / max(top - bottom, 1e-6)
    m[2, 3] = near / (near - far)
    m[3, 3] = 1.0
    return m


def mat4_to_gltf_trs(mat: Mat4) -> tuple[list[float], list[float], list[float]]:
    """Decompose a rigid/affine TRS matrix into glTF (translation, quaternion xyzw, scale)."""
    m = np.asarray(mat, dtype=np.float64)
    t = m[:3, 3].tolist()
    cols = m[:3, :3].copy()
    sx = float(np.linalg.norm(cols[:, 0]))
    sy = float(np.linalg.norm(cols[:, 1]))
    sz = float(np.linalg.norm(cols[:, 2]))
    if np.linalg.det(cols) < 0.0:
        sx = -sx
    rot = np.column_stack(
        [
            cols[:, 0] / (sx if abs(sx) > 1e-12 else 1.0),
            cols[:, 1] / (sy if abs(sy) > 1e-12 else 1.0),
            cols[:, 2] / (sz if abs(sz) > 1e-12 else 1.0),
        ]
    )
    trace = rot[0, 0] + rot[1, 1] + rot[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (rot[2, 1] - rot[1, 2]) / s
        qy = (rot[0, 2] - rot[2, 0]) / s
        qz = (rot[1, 0] - rot[0, 1]) / s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
        qw = (rot[2, 1] - rot[1, 2]) / s
        qx = 0.25 * s
        qy = (rot[0, 1] + rot[1, 0]) / s
        qz = (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
        qw = (rot[0, 2] - rot[2, 0]) / s
        qx = (rot[0, 1] + rot[1, 0]) / s
        qy = 0.25 * s
        qz = (rot[1, 2] + rot[2, 1]) / s
    else:
        s = math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
        qw = (rot[1, 0] - rot[0, 1]) / s
        qx = (rot[0, 2] + rot[2, 0]) / s
        qy = (rot[1, 2] + rot[2, 1]) / s
        qz = 0.25 * s
    qnorm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if qnorm > 1e-12:
        qx, qy, qz, qw = qx / qnorm, qy / qnorm, qz / qnorm, qw / qnorm
    else:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
    return (
        [float(t[0]), float(t[1]), float(t[2])],
        [float(qx), float(qy), float(qz), float(qw)],
        [float(sx), float(sy), float(sz)],
    )


def transform_points(pts: np.ndarray, mat: Mat4) -> np.ndarray:
    if pts.size == 0:
        return pts.astype(np.float32, copy=True)
    p = np.asarray(pts, dtype=np.float32)
    return (p @ mat[:3, :3].T + mat[:3, 3]).astype(np.float32)


def transform_vectors(vecs: np.ndarray, mat: Mat4, normalize: bool = True) -> np.ndarray:
    """Transform direction/normal vectors via inverse-transpose of upper 3x3."""
    if vecs.size == 0:
        return vecs.astype(np.float32, copy=True)
    m3 = np.asarray(mat[:3, :3], dtype=np.float64)
    try:
        nmat = np.linalg.inv(m3).T
    except np.linalg.LinAlgError:
        nmat = m3
    out = (np.asarray(vecs, dtype=np.float64) @ nmat.T).astype(np.float32)
    if normalize:
        lens = np.linalg.norm(out, axis=1, keepdims=True)
        lens = np.where(lens > 1e-8, lens, 1.0)
        out = (out / lens).astype(np.float32)
    return out


def mat4_is_negative_det(mat: Mat4) -> bool:
    return float(np.linalg.det(mat[:3, :3].astype(np.float64))) < 0.0


def quat_from_two_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Shortest-arc unit quaternion (x, y, z, w) rotating unit vector v_from to v_to."""
    a = np.asarray(v_from, dtype=np.float64)
    b = np.asarray(v_to, dtype=np.float64)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    a /= na
    b /= nb
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.999999:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    if dot < -0.999999:
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        axis = np.cross(a, ortho)
        axis /= max(np.linalg.norm(axis), 1e-12)
        return np.array([axis[0], axis[1], axis[2], 0.0], dtype=np.float32)
    c = np.cross(a, b)
    w = 1.0 + dot
    q = np.array([c[0], c[1], c[2], w], dtype=np.float64)
    q /= max(np.linalg.norm(q), 1e-12)
    return q.astype(np.float32)


def quat_from_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(a)
    if n < 1e-12 or abs(angle_rad) < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    a /= n
    half = 0.5 * angle_rad
    s = math.sin(half)
    return np.array([a[0] * s, a[1] * s, a[2] * s, math.cos(half)], dtype=np.float32)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two xyzw quaternions."""
    x1, y1, z1, w1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    x2, y2, z2, w2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    out = np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float32,
    )
    n = float(np.linalg.norm(out))
    return (out / n).astype(np.float32) if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def mat4_from_quat_trs(pos: np.ndarray, quat_xyzw: np.ndarray, scale: np.ndarray) -> Mat4:
    """Construct a 4x4 float32 TRS matrix from translation, xyzw quaternion, and 3D scale."""
    qx, qy, qz, qw = float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2]), float(quat_xyzw[3])
    qn = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if qn > 1e-12:
        qx, qy, qz, qw = qx / qn, qy / qn, qz / qn, qw / qn
    else:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    sx, sy, sz = float(scale[0]), float(scale[1]), float(scale[2])
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = (1.0 - 2.0 * (yy + zz)) * sx
    m[1, 0] = (2.0 * (xy + wz)) * sx
    m[2, 0] = (2.0 * (xz - wy)) * sx
    m[0, 1] = (2.0 * (xy - wz)) * sy
    m[1, 1] = (1.0 - 2.0 * (xx + zz)) * sy
    m[2, 1] = (2.0 * (yz + wx)) * sy
    m[0, 2] = (2.0 * (xz + wy)) * sz
    m[1, 2] = (2.0 * (yz - wx)) * sz
    m[2, 2] = (1.0 - 2.0 * (xx + yy)) * sz
    m[0, 3] = float(pos[0])
    m[1, 3] = float(pos[1])
    m[2, 3] = float(pos[2])
    return m


def canonical_float(val: Any) -> Any:
    """Round floats slightly for stable JSON hashing across minor formatting differences."""
    if isinstance(val, float):
        return round(val, 8)
    if isinstance(val, (list, tuple)):
        return [canonical_float(x) for x in val]
    if isinstance(val, dict):
        return {str(k): canonical_float(v) for k, v in sorted(val.items())}
    return val
