"""Tier-1 topological mesh kernel (`EditableMesh`), inspired by Blender BMesh / Half-Edge DCEL.

Supports arbitrary polygonal n-gon faces (CCW outward winding), per-corner UVs,
explicit sharp/crease and UV seam edges, domain attributes (vertex, edge, face),
and lazy-cached edge/vertex adjacency queries for real topological operators
(`extrude`, `inset`, `bevel`, `loop_cut`, `subdivide`).
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import xxhash

from assetforge.core.types import Bounds, Mat4, mat4_is_negative_det, transform_points


def edge_key(a: int, b: int) -> tuple[int, int]:
    """Canonical undirected edge key."""
    return (a, b) if a < b else (b, a)


@dataclass
class Adjacency:
    """Lazy topological adjacency tables rebuilt only after mutation."""

    edge_faces: dict[tuple[int, int], list[int]]
    vert_edges: dict[int, set[int]]
    vert_faces: dict[int, list[int]]
    directed_edge_face: dict[tuple[int, int], list[int]]
    face_normals: np.ndarray  # float32 (F, 3)
    face_areas: np.ndarray  # float32 (F,)
    face_centers: np.ndarray  # float32 (F, 3)


@dataclass
class EditableMesh:
    """Tier-1 mutable polygonal mesh carrying topology and domain attributes."""

    positions: np.ndarray  # float32 (V, 3)
    faces: list[list[int]]  # list of CCW vertex-index rings (len >= 3)
    corner_uvs: list[list[tuple[float, float]]] = field(default_factory=list)
    sharp_edges: set[tuple[int, int]] = field(default_factory=set)
    seam_edges: set[tuple[int, int]] = field(default_factory=set)
    vert_attrs: dict[str, np.ndarray] = field(default_factory=dict)
    face_attrs: dict[str, np.ndarray] = field(default_factory=dict)
    edge_attrs: dict[tuple[int, int], dict[str, float]] = field(default_factory=dict)
    _adj: Adjacency | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=np.float32)
        if self.positions.ndim != 2 or self.positions.shape[1] != 3:
            if self.positions.size == 0:
                self.positions = np.zeros((0, 3), dtype=np.float32)
            else:
                raise ValueError(f"positions must have shape (V, 3), got {self.positions.shape}")
        if not self.corner_uvs and self.faces:
            self.corner_uvs = [[(0.0, 0.0) for _ in f] for f in self.faces]
        self.sharp_edges = {edge_key(a, b) for a, b in self.sharp_edges}
        self.seam_edges = {edge_key(a, b) for a, b in self.seam_edges}

    @property
    def num_vertices(self) -> int:
        return int(self.positions.shape[0])

    @property
    def num_faces(self) -> int:
        return len(self.faces)

    @property
    def num_triangles_estimate(self) -> int:
        return sum(max(0, len(f) - 2) for f in self.faces)

    def invalidate_topology(self) -> None:
        self._adj = None

    def copy(self) -> EditableMesh:
        return EditableMesh(
            positions=self.positions.copy(),
            faces=[list(f) for f in self.faces],
            corner_uvs=[list(uvs) for uvs in self.corner_uvs],
            sharp_edges=set(self.sharp_edges),
            seam_edges=set(self.seam_edges),
            vert_attrs={k: v.copy() for k, v in self.vert_attrs.items()},
            face_attrs={k: v.copy() for k, v in self.face_attrs.items()},
            edge_attrs={k: dict(v) for k, v in self.edge_attrs.items()},
        )

    def ensure_face_attr(self, name: str, default: float | int = 0, dtype: Any = np.float32) -> np.ndarray:
        arr = self.face_attrs.get(name)
        if arr is None or len(arr) != len(self.faces):
            arr = np.full(len(self.faces), default, dtype=dtype)
            self.face_attrs[name] = arr
        return arr

    def ensure_vert_attr(self, name: str, default: float = 0.0, dtype: Any = np.float32) -> np.ndarray:
        arr = self.vert_attrs.get(name)
        if arr is None or len(arr) != self.num_vertices:
            arr = np.full(self.num_vertices, default, dtype=dtype)
            self.vert_attrs[name] = arr
        return arr

    def adjacency(self) -> Adjacency:
        """Return cached topological adjacency, rebuilding lazily if dirty."""
        if self._adj is not None:
            return self._adj

        edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
        vert_edges: dict[int, set[int]] = defaultdict(set)
        vert_faces: dict[int, list[int]] = defaultdict(list)
        directed_edge_face: dict[tuple[int, int], list[int]] = defaultdict(list)

        nf = len(self.faces)
        face_normals = np.zeros((nf, 3), dtype=np.float32)
        face_areas = np.zeros(nf, dtype=np.float32)
        face_centers = np.zeros((nf, 3), dtype=np.float32)

        pos = self.positions
        for fi, ring in enumerate(self.faces):
            n = len(ring)
            if n < 3:
                continue
            pts = pos[ring]
            face_centers[fi] = np.mean(pts, axis=0)
            # Newell's method handles arbitrary non-planar n-gons robustly
            nxt = np.roll(pts, -1, axis=0)
            nx = float(np.sum((pts[:, 1] - nxt[:, 1]) * (pts[:, 2] + nxt[:, 2])))
            ny = float(np.sum((pts[:, 2] - nxt[:, 2]) * (pts[:, 0] + nxt[:, 0])))
            nz = float(np.sum((pts[:, 0] - nxt[:, 0]) * (pts[:, 1] + nxt[:, 1])))
            nvec = np.array([nx, ny, nz], dtype=np.float64)
            length = float(np.linalg.norm(nvec))
            face_areas[fi] = float(length * 0.5)
            if length > 1e-12:
                face_normals[fi] = (nvec / length).astype(np.float32)
            else:
                face_normals[fi] = np.array([0.0, 1.0, 0.0], dtype=np.float32)

            for k in range(n):
                a = ring[k]
                b = ring[(k + 1) % n]
                ek = edge_key(a, b)
                edge_faces[ek].append(fi)
                directed_edge_face[(a, b)].append(fi)
                vert_edges[a].add(b)
                vert_edges[b].add(a)
                vert_faces[a].append(fi)

        self._adj = Adjacency(
            edge_faces=dict(edge_faces),
            vert_edges=dict(vert_edges),
            vert_faces=dict(vert_faces),
            directed_edge_face=dict(directed_edge_face),
            face_normals=face_normals,
            face_areas=face_areas,
            face_centers=face_centers,
        )
        return self._adj

    def face_normals(self) -> np.ndarray:
        return self.adjacency().face_normals

    def face_centers(self) -> np.ndarray:
        return self.adjacency().face_centers

    def face_areas(self) -> np.ndarray:
        return self.adjacency().face_areas

    def dihedral_angle_rad(self, ek: tuple[int, int]) -> float:
        """Angle in radians between the two faces sharing edge `ek` (0 if coplanar/boundary)."""
        adj = self.adjacency()
        fs = adj.edge_faces.get(edge_key(*ek), [])
        if len(fs) != 2:
            return 0.0
        n0 = adj.face_normals[fs[0]]
        n1 = adj.face_normals[fs[1]]
        dot = float(np.clip(np.dot(n0, n1), -1.0, 1.0))
        return math.acos(dot)

    def signed_dihedral_angle_rad(self, ek: tuple[int, int]) -> float:
        """Signed dihedral angle: positive for convex outer edges, negative for concave creases."""
        adj = self.adjacency()
        a, b = edge_key(*ek)
        fs = adj.edge_faces.get((a, b), [])
        if len(fs) != 2:
            return 0.0
        f0, f1 = fs[0], fs[1]
        n0 = adj.face_normals[f0].astype(np.float64)
        n1 = adj.face_normals[f1].astype(np.float64)
        dot = float(np.clip(np.dot(n0, n1), -1.0, 1.0))
        angle = math.acos(dot)
        # Convexity test: vector from center of f0 to center of f1 dotted with n0
        diff = (adj.face_centers[f1] - adj.face_centers[f0]).astype(np.float64)
        if np.dot(diff, n0) > 0.0:
            return -angle  # concave crease
        return angle  # convex edge

    def vertex_normals(self) -> np.ndarray:
        adj = self.adjacency()
        vn = np.zeros_like(self.positions, dtype=np.float64)
        for fi, ring in enumerate(self.faces):
            w = float(adj.face_areas[fi])
            nvec = adj.face_normals[fi].astype(np.float64) * max(w, 1e-8)
            for v in ring:
                vn[v] += nvec
        lens = np.linalg.norm(vn, axis=1, keepdims=True)
        lens = np.where(lens > 1e-12, lens, 1.0)
        return (vn / lens).astype(np.float32)

    def bounds(self) -> Bounds:
        return Bounds.from_points(self.positions)

    def signed_volume(self) -> float:
        """Signed volume of the mesh (positive when CCW outward normals on closed solid)."""
        vol = 0.0
        pos = self.positions.astype(np.float64)
        for ring in self.faces:
            if len(ring) < 3:
                continue
            p0 = pos[ring[0]]
            for k in range(1, len(ring) - 1):
                p1 = pos[ring[k]]
                p2 = pos[ring[k + 1]]
                vol += float(np.dot(p0, np.cross(p1, p2))) / 6.0
        return vol

    def is_watertight_manifold(self) -> bool:
        """True iff every edge has exactly 2 incident faces with opposite directed winding."""
        if not self.faces:
            return False
        adj = self.adjacency()
        for ek, fs in adj.edge_faces.items():
            if len(fs) != 2:
                return False
            a, b = ek
            if len(adj.directed_edge_face.get((a, b), [])) != 1:
                return False
            if len(adj.directed_edge_face.get((b, a), [])) != 1:
                return False
        return True

    def boundary_edge_count(self) -> int:
        adj = self.adjacency()
        return sum(1 for fs in adj.edge_faces.values() if len(fs) == 1)

    def non_manifold_edge_count(self) -> int:
        adj = self.adjacency()
        return sum(1 for fs in adj.edge_faces.values() if len(fs) > 2)

    def flip_normals(self) -> EditableMesh:
        """Reverse winding order of every face in place."""
        self.faces = [list(reversed(f)) for f in self.faces]
        self.corner_uvs = [list(reversed(u)) for u in self.corner_uvs]
        self.invalidate_topology()
        return self

    def ensure_outward_winding(self) -> EditableMesh:
        """If closed watertight mesh has negative signed volume, flip all faces outward."""
        if self.is_watertight_manifold() and self.signed_volume() < 0.0:
            self.flip_normals()
        return self

    def apply_transform(self, mat: Mat4) -> EditableMesh:
        """Bake a 4x4 transform into vertex positions; preserves outward winding on mirrors."""
        self.positions = transform_points(self.positions, mat)
        if mat4_is_negative_det(mat):
            self.flip_normals()
        self.invalidate_topology()
        return self

    def transformed(self, mat: Mat4) -> EditableMesh:
        m = self.copy()
        m.apply_transform(mat)
        return m

    def set_chart_id(self, chart_id: int) -> EditableMesh:
        self.face_attrs["chart_id"] = np.full(len(self.faces), chart_id, dtype=np.int32)
        return self

    def content_hash(self) -> str:
        h = xxhash.xxh64()
        h.update(np.round(self.positions, 5).astype(np.float32).tobytes())
        for f in self.faces:
            h.update(np.asarray(f, dtype=np.int32).tobytes())
            h.update(b"|")
        for uvs in self.corner_uvs:
            h.update(np.round(np.asarray(uvs, dtype=np.float32), 5).tobytes())
        return h.hexdigest()

    @staticmethod
    def merge(meshes: list[EditableMesh], reassign_chart_ids: bool = True) -> EditableMesh:
        """Merge multiple EditableMeshes into one, offsetting indices & chart IDs cleanly."""
        if not meshes:
            return EditableMesh(positions=np.zeros((0, 3), dtype=np.float32), faces=[])
        if len(meshes) == 1:
            return meshes[0].copy()

        all_pos: list[np.ndarray] = []
        all_faces: list[list[int]] = []
        all_uvs: list[list[tuple[float, float]]] = []
        sharp: set[tuple[int, int]] = set()
        seams: set[tuple[int, int]] = set()
        edge_attrs: dict[tuple[int, int], dict[str, float]] = {}

        chart_ids: list[int] = []
        next_chart = 0
        v_off = 0

        # Track common face attrs
        common_face_attr_keys: set[str] | None = None
        for m in meshes:
            keys = set(m.face_attrs.keys())
            common_face_attr_keys = keys if common_face_attr_keys is None else (common_face_attr_keys & keys)
        common_face_attr_keys = (common_face_attr_keys or set()) - {"chart_id"}
        merged_face_attrs: dict[str, list[np.ndarray]] = {k: [] for k in common_face_attr_keys}

        for m in meshes:
            if m.num_vertices == 0 or m.num_faces == 0:
                continue
            all_pos.append(m.positions.astype(np.float32))
            for f in m.faces:
                all_faces.append([idx + v_off for idx in f])
            if len(m.corner_uvs) == len(m.faces):
                all_uvs.extend([list(u) for u in m.corner_uvs])
            else:
                all_uvs.extend([[(0.0, 0.0) for _ in f] for f in m.faces])
            for a, b in m.sharp_edges:
                sharp.add(edge_key(a + v_off, b + v_off))
            for a, b in m.seam_edges:
                seams.add(edge_key(a + v_off, b + v_off))
            for (a, b), attrs in m.edge_attrs.items():
                edge_attrs[edge_key(a + v_off, b + v_off)] = dict(attrs)

            if "chart_id" in m.face_attrs and len(m.face_attrs["chart_id"]) == len(m.faces):
                src_cids = m.face_attrs["chart_id"].astype(np.int32)
                if reassign_chart_ids:
                    unique_c = sorted(set(int(c) for c in src_cids))
                    remap = {c: next_chart + i for i, c in enumerate(unique_c)}
                    chart_ids.extend(remap[int(c)] for c in src_cids)
                    next_chart += len(unique_c)
                else:
                    chart_ids.extend(int(c) for c in src_cids)
            else:
                chart_ids.extend([next_chart] * len(m.faces))
                next_chart += 1

            for k in common_face_attr_keys:
                merged_face_attrs[k].append(m.face_attrs[k])

            v_off += m.num_vertices

        if not all_pos:
            return EditableMesh(positions=np.zeros((0, 3), dtype=np.float32), faces=[])

        out_face_attrs: dict[str, np.ndarray] = {"chart_id": np.asarray(chart_ids, dtype=np.int32)}
        for k, chunks in merged_face_attrs.items():
            if chunks:
                out_face_attrs[k] = np.concatenate(chunks, axis=0)

        return EditableMesh(
            positions=np.concatenate(all_pos, axis=0),
            faces=all_faces,
            corner_uvs=all_uvs,
            sharp_edges=sharp,
            seam_edges=seams,
            face_attrs=out_face_attrs,
            edge_attrs=edge_attrs,
        )
