"""Watertight 3D CSG boolean operations via Apache-2.0 `manifold3d`.

Converts Tier-1 EditableMesh <-> manifold3d.Manifold, performs robust union,
difference, or intersection, and re-projects clean angle-segmented box UVs on
the resulting manifold surface.
"""

from __future__ import annotations

import manifold3d as m3d
import numpy as np

from assetforge.geometry.editable_mesh import EditableMesh
from assetforge.geometry.render_mesh import _triangulate_polygon
from assetforge.geometry.uv_ops import smart_uv_project


def _editable_to_manifold(mesh: EditableMesh) -> m3d.Manifold:
    adj = mesh.adjacency()
    tris: list[tuple[int, int, int]] = []
    for fi, ring in enumerate(mesh.faces):
        if len(ring) < 3:
            continue
        tris.extend(_triangulate_polygon(ring, mesh.positions, adj.face_normals[fi]))
    if not tris:
        return m3d.Manifold()
    vp = np.ascontiguousarray(mesh.positions, dtype=np.float32)
    tv = np.ascontiguousarray(tris, dtype=np.uint32)
    mm = m3d.Mesh(vert_properties=vp, tri_verts=tv)
    solid = m3d.Manifold(mm)
    return solid


def _manifold_to_editable(solid: m3d.Manifold, tile_size_m: float = 1.0) -> EditableMesh:
    mm = solid.to_mesh()
    verts = np.asarray(mm.vert_properties, dtype=np.float32)[:, :3]
    tris = np.asarray(mm.tri_verts, dtype=np.int32)
    faces = [[int(a), int(b), int(c)] for a, b, c in tris]
    out = EditableMesh(positions=verts, faces=faces)
    out.ensure_outward_winding()
    return smart_uv_project(out, angle_limit_deg=45.0, tile_size_m=tile_size_m)


def boolean_op(
    a: EditableMesh,
    b: EditableMesh,
    op: str = "difference",
    *,
    tile_size_m: float = 1.0,
) -> EditableMesh:
    """Execute watertight CSG boolean (`union`, `difference`, `intersection`) via manifold3d."""
    ma = _editable_to_manifold(a)
    mb = _editable_to_manifold(b)
    op_l = op.lower()
    if op_l == "union":
        res = ma + mb
    elif op_l in ("difference", "subtract", "diff"):
        res = ma - mb
    elif op_l in ("intersection", "intersect"):
        res = ma ^ mb
    else:
        raise ValueError(f"Unknown boolean op {op!r}; expected union/difference/intersection")
    if res.is_empty():
        raise ValueError(f"Boolean {op_l} produced an empty mesh")
    return _manifold_to_editable(res, tile_size_m=tile_size_m)
