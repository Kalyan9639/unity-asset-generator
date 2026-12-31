"""Lightweight game-ready auto-collider generation (box, compound_boxes, convex_hull, trimesh, heightfield).

Prioritizes Unity (`glTFast`) naming conventions (`COL_<asset>_00`) while remaining
standard glTF 2.0 child nodes cleanly importable by Godot, Unreal, and Blender.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import manifold3d as m3d
import numpy as np

from assetforge.core.types import Bounds, ColliderMode
from assetforge.geometry.decimate import decimate_render_mesh
from assetforge.geometry.editable_mesh import EditableMesh
from assetforge.geometry.primitives import make_box
from assetforge.geometry.render_mesh import RenderMesh, compile_render_mesh, compute_gltf_tangents


@dataclass(frozen=True)
class ColliderShape:
    """Generated collision primitive/mesh attached to an exported asset."""

    name: str
    kind: str  # "box" | "convex_hull" | "trimesh" | "heightfield"
    mesh: RenderMesh
    bounds: Bounds
    extra: dict[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "bounds": self.bounds.to_dict(),
            "triangles": self.mesh.num_triangles,
        }
        if self.extra:
            d.update(self.extra)
        return d


def _box_collider_from_bounds(name: str, bounds: Bounds) -> ColliderShape:
    sz = bounds.size
    size_t = (max(float(sz[0]), 0.01), max(float(sz[1]), 0.01), max(float(sz[2]), 0.01))
    ctr = bounds.center
    box = make_box(size=size_t)
    box.positions = (box.positions + ctr[None, :]).astype(np.float32)
    box.invalidate_topology()
    rm = compile_render_mesh(box, smooth_angle_deg=1.0)
    return ColliderShape(name=name, kind="box", mesh=rm, bounds=bounds)


def _convex_hull_collider(name: str, points: np.ndarray) -> ColliderShape:
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) < 4:
        return _box_collider_from_bounds(name, Bounds.from_points(pts))
    if len(pts) > 512:
        step = max(1, len(pts) // 512)
        pts = pts[::step]
    hull = m3d.Manifold.hull_points(pts)
    mm = hull.to_mesh()
    verts = np.asarray(mm.vert_properties, dtype=np.float32)[:, :3]
    tris = np.asarray(mm.tri_verts, dtype=np.int32)
    em = EditableMesh(positions=verts, faces=[[int(a), int(b), int(c)] for a, b, c in tris])
    em.ensure_outward_winding()
    rm = compile_render_mesh(em, smooth_angle_deg=1.0)
    return ColliderShape(name=name, kind="convex_hull", mesh=rm, bounds=Bounds.from_points(verts))


def _trimesh_collider(
    name: str,
    part_meshes_world: list[tuple[str, RenderMesh]],
    *,
    max_tris: int = 2400,
    kind: str = "trimesh",
    extra: dict[str, Any] | None = None,
) -> ColliderShape:
    """Build a decimated concave collision mesh faithfully following valleys, arches, and stairs."""
    pos_l, nrm_l, uv_l, idx_l = [], [], [], []
    off = 0
    for _pname, rm in part_meshes_world:
        if rm.num_vertices == 0 or rm.num_triangles == 0:
            continue
        pos_l.append(rm.positions)
        nrm_l.append(rm.normals)
        uv_l.append(rm.uvs)
        idx_l.append(rm.indices + np.uint32(off))
        off += rm.num_vertices
    pos = np.concatenate(pos_l, axis=0)
    nrm = np.concatenate(nrm_l, axis=0)
    uv = np.concatenate(uv_l, axis=0)
    idx = np.concatenate(idx_l, axis=0)
    tan = compute_gltf_tangents(pos, nrm, uv, idx)
    combined = RenderMesh(positions=pos, normals=nrm, tangents=tan, uvs=uv, indices=idx)

    if combined.num_triangles > max_tris:
        dec = decimate_render_mesh(
            combined,
            target_triangles=max_tris,
            min_triangles=16,
            preserve_uv_seams=False,  # Colliders don't need UV seams, allowing cleaner geometric reduction!
        )
    else:
        dec = combined
    return ColliderShape(
        name=name,
        kind=kind,
        mesh=dec,
        bounds=dec.bounds(),
        extra=dict(extra or {}),
    )


def _heightfield_trimesh_collider(
    name: str,
    hf: Any,
    bounds: Bounds,
    *,
    grid_res: int = 33,
    kind: str = "trimesh",
    extra: dict[str, Any] | None = None,
) -> ColliderShape:
    """Instant O(grid_res^2) concave terrain collider directly sampled from HeightField (<5ms!)."""
    gh, gw = hf.height.shape
    res = min(int(grid_res), max(gh, gw))
    ys = np.linspace(0, gh - 1, res).round().astype(np.int32)
    xs = np.linspace(0, gw - 1, res).round().astype(np.int32)
    sub_h = hf.height[np.ix_(ys, xs)].astype(np.float32)
    # Align base to compiled scene bounds min Y (after recenter_base_pivot)
    h_shift = float(bounds.min_pt[1]) + max(0.0, float(bounds.max_pt[1] - bounds.min_pt[1]) - float(np.max(sub_h) - np.min(sub_h)))
    sub_h = sub_h - float(np.min(sub_h)) + h_shift

    wx = np.linspace(float(bounds.min_pt[0]), float(bounds.max_pt[0]), res, dtype=np.float32)
    wz = np.linspace(float(bounds.min_pt[2]), float(bounds.max_pt[2]), res, dtype=np.float32)
    gx, gz = np.meshgrid(wx, wz)
    pos = np.stack([gx.ravel(), sub_h.ravel(), gz.ravel()], axis=1).astype(np.float32)
    faces: list[list[int]] = []
    for j in range(res - 1):
        r0 = j * res
        r1 = (j + 1) * res
        for i in range(res - 1):
            a, b, c, d = r0 + i, r0 + i + 1, r1 + i + 1, r1 + i
            faces.append([a, d, c, b])
    em = EditableMesh(positions=pos, faces=faces)
    rm = compile_render_mesh(em, smooth_angle_deg=60.0)
    return ColliderShape(name=name, kind=kind, mesh=rm, bounds=rm.bounds(), extra=dict(extra or {}))


def generate_colliders(
    asset_name: str,
    part_meshes_world: list[tuple[str, RenderMesh]],
    mode: ColliderMode,
    *,
    metadata: dict[str, Any] | None = None,
) -> list[ColliderShape]:
    """Generate collision shapes named `COL_<asset>_00` (Unity glTFast clean convention)."""
    if mode == ColliderMode.NONE or not part_meshes_world:
        return []

    all_pts = np.concatenate([m.positions for _, m in part_meshes_world if m.num_vertices > 0], axis=0)
    if all_pts.size == 0:
        return []

    if mode == ColliderMode.BOX:
        return [_box_collider_from_bounds(f"COL_{asset_name}_00", Bounds.from_points(all_pts))]

    if mode == ColliderMode.COMPOUND_BOXES:
        shapes: list[ColliderShape] = []
        for _pname, rm in part_meshes_world:
            if rm.num_vertices == 0:
                continue
            b = rm.bounds()
            if float(np.max(b.size)) < 0.04:
                continue
            shapes.append(_box_collider_from_bounds(f"COL_{asset_name}_{len(shapes):02d}", b))
        if not shapes:
            return [_box_collider_from_bounds(f"COL_{asset_name}_00", Bounds.from_points(all_pts))]
        return shapes

    if mode == ColliderMode.CONVEX_HULL:
        return [_convex_hull_collider(f"COL_{asset_name}_00", all_pts)]

    if mode == ColliderMode.TRIMESH:
        if metadata and metadata.get("heightfield") is not None:
            return [
                _heightfield_trimesh_collider(
                    f"COL_{asset_name}_00",
                    metadata["heightfield"],
                    Bounds.from_points(all_pts),
                    grid_res=33,
                    kind="trimesh",
                )
            ]
        return [_trimesh_collider(f"COL_{asset_name}_00", part_meshes_world, max_tris=2400, kind="trimesh")]

    if mode == ColliderMode.HEIGHTFIELD:
        hf_meta = dict(metadata.get("heightfield_meta", {})) if metadata else {}
        if metadata and metadata.get("heightfield") is not None:
            return [
                _heightfield_trimesh_collider(
                    f"COL_{asset_name}_00",
                    metadata["heightfield"],
                    Bounds.from_points(all_pts),
                    grid_res=33,
                    kind="heightfield",
                    extra=hf_meta,
                )
            ]
        return [
            _trimesh_collider(
                f"COL_{asset_name}_00",
                part_meshes_world,
                max_tris=2400,
                kind="heightfield",
                extra=hf_meta,
            )
        ]

    raise ValueError(f"Unsupported collider mode: {mode!r}")
