"""Real Tier-1 topological modeling operators on EditableMesh (Blender BMesh-style).

Operators preserve outward winding, propagate face/edge attributes, and emit
clean UVs and seam/sharp tags so downstream UV packing and tangent compilation
stay distortion-free.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from assetforge.core.fields import Field, FieldContext
from assetforge.core.types import Mat4, mat4_scale
from assetforge.geometry.editable_mesh import EditableMesh, edge_key


def select_faces_by_normal(
    mesh: EditableMesh,
    direction: tuple[float, float, float],
    max_angle_deg: float = 30.0,
) -> list[int]:
    d = np.asarray(direction, dtype=np.float64)
    ln = np.linalg.norm(d)
    if ln < 1e-8:
        return []
    d /= ln
    thresh = math.cos(math.radians(max_angle_deg))
    nrms = mesh.face_normals()
    return [i for i in range(mesh.num_faces) if float(np.dot(nrms[i], d)) >= thresh]


def select_faces_by_field(mesh: EditableMesh, field: Field, threshold: float = 0.5, seed: int = 42) -> list[int]:
    if mesh.num_faces == 0:
        return []
    adj = mesh.adjacency()
    ctx = FieldContext(
        positions=adj.face_centers,
        normals=adj.face_normals,
        attributes={k: v.astype(np.float32) for k, v in mesh.face_attrs.items() if v.ndim == 1},
        seed=seed,
    )
    vals = field.evaluate(ctx)
    return [i for i in range(mesh.num_faces) if float(vals[i]) >= threshold]


def select_edges_by_angle(mesh: EditableMesh, angle_min_deg: float = 35.0) -> set[tuple[int, int]]:
    thresh = math.radians(angle_min_deg)
    adj = mesh.adjacency()
    out: set[tuple[int, int]] = set()
    for ek, fs in adj.edge_faces.items():
        if len(fs) == 2 and mesh.dihedral_angle_rad(ek) >= thresh:
            out.add(ek)
    return out


def weld_vertices(mesh: EditableMesh, tolerance: float = 1e-5) -> EditableMesh:
    """Merge coincident vertices within `tolerance`, removing degenerate faces."""
    if mesh.num_vertices == 0:
        return mesh.copy()
    inv_tol = 1.0 / max(float(tolerance), 1e-8)
    keys: dict[tuple[int, int, int], int] = {}
    remap = np.zeros(mesh.num_vertices, dtype=np.int32)
    new_pos: list[np.ndarray] = []
    for vi, p in enumerate(mesh.positions):
        k = (int(round(float(p[0]) * inv_tol)), int(round(float(p[1]) * inv_tol)), int(round(float(p[2]) * inv_tol)))
        nid = keys.get(k)
        if nid is None:
            nid = len(new_pos)
            keys[k] = nid
            new_pos.append(p.copy())
        remap[vi] = nid

    new_faces: list[list[int]] = []
    new_uvs: list[list[tuple[float, float]]] = []
    keep_fi: list[int] = []
    for fi, ring in enumerate(mesh.faces):
        r_new: list[int] = []
        u_new: list[tuple[float, float]] = []
        uvs = mesh.corner_uvs[fi] if fi < len(mesh.corner_uvs) else [(0.0, 0.0)] * len(ring)
        for li, vi in enumerate(ring):
            nv = int(remap[vi])
            if not r_new or r_new[-1] != nv:
                r_new.append(nv)
                u_new.append(uvs[li])
        if len(r_new) >= 2 and r_new[0] == r_new[-1]:
            r_new.pop()
            u_new.pop()
        if len(r_new) >= 3 and len(set(r_new)) >= 3:
            new_faces.append(r_new)
            new_uvs.append(u_new)
            keep_fi.append(fi)

    new_sharp = {edge_key(int(remap[a]), int(remap[b])) for a, b in mesh.sharp_edges if remap[a] != remap[b]}
    new_seam = {edge_key(int(remap[a]), int(remap[b])) for a, b in mesh.seam_edges if remap[a] != remap[b]}
    new_face_attrs = {}
    for k, arr in mesh.face_attrs.items():
        if len(arr) == len(mesh.faces):
            new_face_attrs[k] = arr[keep_fi]

    return EditableMesh(
        positions=np.asarray(new_pos, dtype=np.float32),
        faces=new_faces,
        corner_uvs=new_uvs,
        sharp_edges=new_sharp,
        seam_edges=new_seam,
        face_attrs=new_face_attrs,
    )


def extrude_faces(
    mesh: EditableMesh,
    face_indices: list[int],
    distance: float = 0.1,
    *,
    scale_factor: float = 1.0,
    keep_original_cap: bool = False,
) -> EditableMesh:
    """Extrude selected faces outward along their average normal, generating side-wall quads."""
    if not face_indices or mesh.num_faces == 0:
        return mesh.copy()

    out = mesh.copy()
    adj = out.adjacency()
    sel = set(fi for fi in face_indices if 0 <= fi < out.num_faces)
    if not sel:
        return out

    # Collect directed boundary edges of the selected region
    dir_edges_in_sel: set[tuple[int, int]] = set()
    for fi in sel:
        ring = out.faces[fi]
        for k in range(len(ring)):
            dir_edges_in_sel.add((ring[k], ring[(k + 1) % len(ring)]))

    boundary_edges: list[tuple[int, int, int]] = []  # (a, b, fi)
    for fi in sel:
        ring = out.faces[fi]
        for k in range(len(ring)):
            a, b = ring[k], ring[(k + 1) % len(ring)]
            if (b, a) not in dir_edges_in_sel:
                boundary_edges.append((a, b, fi))

    # Average normal per vertex across selected faces
    v_nrm: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(3, dtype=np.float64))
    sel_verts: set[int] = set()
    for fi in sel:
        nrm = adj.face_normals[fi].astype(np.float64)
        for v in out.faces[fi]:
            v_nrm[v] += nrm
            sel_verts.add(v)

    centroid = np.mean(out.positions[sorted(sel_verts)], axis=0).astype(np.float64)
    new_pos_list = out.positions.tolist()
    v_map: dict[int, int] = {}
    for v in sorted(sel_verts):
        dvec = v_nrm[v]
        ln = float(np.linalg.norm(dvec))
        dvec = dvec / ln if ln > 1e-12 else np.array([0.0, 1.0, 0.0])
        base_p = out.positions[v].astype(np.float64)
        if abs(scale_factor - 1.0) > 1e-6:
            base_p = centroid + (base_p - centroid) * scale_factor
        moved = base_p + dvec * float(distance)
        v_map[v] = len(new_pos_list)
        new_pos_list.append([float(moved[0]), float(moved[1]), float(moved[2])])

    # Determine next chart id for side walls
    chart_arr = out.ensure_face_attr("chart_id", default=0, dtype=np.int32).tolist()
    next_chart = (max(chart_arr) + 1) if chart_arr else 0

    new_faces = list(out.faces)
    new_uvs = [list(u) for u in out.corner_uvs]
    new_charts = list(chart_arr)
    sharp = set(out.sharp_edges)
    seams = set(out.seam_edges)

    # Replace or copy selected faces onto extruded vertices
    for fi in sorted(sel):
        ring = out.faces[fi]
        new_ring = [v_map[v] for v in ring]
        uvs = list(out.corner_uvs[fi])
        if keep_original_cap:
            new_faces.append(new_ring)
            new_uvs.append(uvs)
            new_charts.append(chart_arr[fi])
        else:
            new_faces[fi] = new_ring
            new_uvs[fi] = uvs

    # Create side-wall quads along region boundary with world-scale UVs
    wall_u = 0.0
    pos_np = np.asarray(new_pos_list, dtype=np.float32)
    wall_chart = next_chart
    for a, b, _fi in boundary_edges:
        na, nb = v_map[a], v_map[b]
        w = float(np.linalg.norm(pos_np[b] - pos_np[a]))
        h = float(np.linalg.norm(pos_np[na] - pos_np[a]))
        new_faces.append([a, b, nb, na])
        new_uvs.append([(wall_u, 0.0), (wall_u + w, 0.0), (wall_u + w, h), (wall_u, h)])
        new_charts.append(wall_chart)
        # Mark top & bottom rim edges sharp/seam
        for ek in (edge_key(a, b), edge_key(na, nb), edge_key(a, na), edge_key(b, nb)):
            sharp.add(ek)
            seams.add(ek)
        wall_u += w
        wall_chart += 1

    # Extend other face attrs by inheriting 0
    extra_face_attrs: dict[str, np.ndarray] = {"chart_id": np.asarray(new_charts, dtype=np.int32)}
    extra_n = len(new_faces) - len(out.faces)
    for k, arr in out.face_attrs.items():
        if k == "chart_id":
            continue
        if len(arr) == len(out.faces):
            pad = np.zeros(extra_n, dtype=arr.dtype)
            extra_face_attrs[k] = np.concatenate([arr, pad], axis=0)

    res = EditableMesh(
        positions=pos_np,
        faces=new_faces,
        corner_uvs=new_uvs,
        sharp_edges=sharp,
        seam_edges=seams,
        face_attrs=extra_face_attrs,
    )
    res.invalidate_topology()
    return res


def inset_faces(
    mesh: EditableMesh,
    face_indices: list[int],
    thickness: float = 0.05,
    depth: float = 0.0,
) -> EditableMesh:
    """Inset selected faces individually toward their center, optionally recessing by `depth`."""
    if not face_indices or mesh.num_faces == 0:
        return mesh.copy()

    out = mesh.copy()
    adj = out.adjacency()
    sel = sorted(set(fi for fi in face_indices if 0 <= fi < out.num_faces))
    if not sel:
        return out

    new_pos = out.positions.tolist()
    new_faces = list(out.faces)
    new_uvs = [list(u) for u in out.corner_uvs]
    chart_arr = out.ensure_face_attr("chart_id", default=0, dtype=np.int32).tolist()
    next_chart = (max(chart_arr) + 1) if chart_arr else 0
    sharp = set(out.sharp_edges)
    seams = set(out.seam_edges)

    pos_arr = out.positions.astype(np.float64)
    for fi in sel:
        ring = out.faces[fi]
        uvs = out.corner_uvs[fi]
        n = len(ring)
        if n < 3:
            continue
        center = adj.face_centers[fi].astype(np.float64)
        nrm = adj.face_normals[fi].astype(np.float64)
        uv_center = (
            sum(u[0] for u in uvs) / n,
            sum(u[1] for u in uvs) / n,
        )
        # Compute safe per-vertex inset fraction based on distance to centroid
        inner_ring: list[int] = []
        inner_uvs: list[tuple[float, float]] = []
        for li, vi in enumerate(ring):
            p = pos_arr[vi]
            to_c = center - p
            dist = float(np.linalg.norm(to_c))
            frac = min(0.85, max(0.02, float(thickness) / max(dist, 1e-4)))
            p_in = p + to_c * frac + nrm * float(depth)
            inner_ring.append(len(new_pos))
            new_pos.append([float(p_in[0]), float(p_in[1]), float(p_in[2])])
            u, v = uvs[li]
            inner_uvs.append((u + (uv_center[0] - u) * frac, v + (uv_center[1] - v) * frac))

        # Replace original face with inner face
        new_faces[fi] = inner_ring
        new_uvs[fi] = inner_uvs

        # Build border frame quads
        for li in range(n):
            lj = (li + 1) % n
            a, b = ring[li], ring[lj]
            ia, ib = inner_ring[li], inner_ring[lj]
            new_faces.append([a, b, ib, ia])
            new_uvs.append([uvs[li], uvs[lj], inner_uvs[lj], inner_uvs[li]])
            chart_arr.append(next_chart)
            if abs(depth) > 1e-5:
                sharp.add(edge_key(a, b))
                sharp.add(edge_key(ia, ib))
                seams.add(edge_key(ia, ib))
            next_chart += 1

    extra_face_attrs: dict[str, np.ndarray] = {"chart_id": np.asarray(chart_arr, dtype=np.int32)}
    extra_n = len(new_faces) - len(out.faces)
    for k, arr in out.face_attrs.items():
        if k == "chart_id":
            continue
        if len(arr) == len(out.faces):
            extra_face_attrs[k] = np.concatenate([arr, np.zeros(extra_n, dtype=arr.dtype)], axis=0)

    res = EditableMesh(
        positions=np.asarray(new_pos, dtype=np.float32),
        faces=new_faces,
        corner_uvs=new_uvs,
        sharp_edges=sharp,
        seam_edges=seams,
        face_attrs=extra_face_attrs,
    )
    res.invalidate_topology()
    return res


def _line_intersect_in_plane(
    p_v: np.ndarray,
    t_prev: np.ndarray,
    t_next: np.ndarray,
    nrm: np.ndarray,
    w_prev: float,
    w_next: float,
    face_center: np.ndarray,
    max_shift: float,
) -> np.ndarray:
    """Compute exact intersection of two inward edge-offset lines inside a face plane."""
    inw_prev = np.cross(t_prev, nrm)
    lp = float(np.linalg.norm(inw_prev))
    if lp > 1e-10:
        inw_prev /= lp
    if np.dot(inw_prev, face_center - p_v) < 0.0:
        inw_prev = -inw_prev

    inw_next = np.cross(nrm, t_next)
    ln = float(np.linalg.norm(inw_next))
    if ln > 1e-10:
        inw_next /= ln
    if np.dot(inw_next, face_center - p_v) < 0.0:
        inw_next = -inw_next

    denom_prev = float(np.dot(t_next, inw_prev))
    denom_next = float(np.dot(t_prev, inw_next))
    if abs(denom_prev) > 0.18 and abs(denom_next) > 0.18:
        beta = w_prev / denom_prev
        alpha = w_next / denom_next
        shift = alpha * t_prev + beta * t_next
    else:
        bis = inw_prev + inw_next
        bl = float(np.linalg.norm(bis))
        if bl > 1e-8:
            shift = (bis / bl) * (0.5 * (w_prev + w_next))
        else:
            shift = inw_prev * w_prev

    # Strictly project onto face plane
    shift = shift - nrm * float(np.dot(shift, nrm))
    slen = float(np.linalg.norm(shift))
    if slen > max_shift and slen > 1e-10:
        shift = shift * (max_shift / slen)
    return p_v + shift


def _order_vertex_fan(
    v: int,
    mesh: EditableMesh,
    adj: Any,
) -> tuple[list[int], list[tuple[int, int]]] | None:
    """Walk the exact topological cyclic fan of faces and edges around a manifold interior vertex.

    Returns (faces_cycle, edges_cycle) where:
      - `faces_cycle[i]` enters `v` along `edges_cycle[i]` and leaves `v` along `edges_cycle[(i+1)%m]`.
      - `edges_cycle[i]` separates `faces_cycle[i-1]` and `faces_cycle[i]`.
    Returns None if `v` is non-manifold or lies on an open boundary.
    """
    inc_faces = adj.vert_faces.get(v, [])
    if len(inc_faces) < 3:
        return None
    # Verify every edge incident to v is strictly 2-manifold with opposite half-edges
    nbrs = adj.vert_edges.get(v, set())
    if len(nbrs) != len(inc_faces):
        return None
    for nb in nbrs:
        ek = edge_key(v, nb)
        if len(adj.edge_faces.get(ek, ())) != 2:
            return None
        if len(adj.directed_edge_face.get((v, nb), ())) != 1:
            return None
        if len(adj.directed_edge_face.get((nb, v), ())) != 1:
            return None

    # Walk cycle: if face f has ... -> u -> v -> w -> ..., the next face across (v, w)
    # contains directed edge (w, v), so it enters v via w!
    start_f = inc_faces[0]
    faces_cycle: list[int] = []
    edges_cycle: list[tuple[int, int]] = []
    seen_f: set[int] = set()
    curr_f = start_f

    while len(faces_cycle) < len(inc_faces):
        if curr_f in seen_f:
            return None
        seen_f.add(curr_f)
        ring = mesh.faces[curr_f]
        idx = ring.index(v)
        u = ring[(idx - 1) % len(ring)]
        w = ring[(idx + 1) % len(ring)]
        faces_cycle.append(curr_f)
        edges_cycle.append(edge_key(v, u))
        # Across outgoing edge (v, w), neighbor face traverses (w, v)
        nbr_faces = adj.directed_edge_face.get((w, v), [])
        if len(nbr_faces) != 1:
            return None
        curr_f = nbr_faces[0]

    if curr_f != start_f or len(faces_cycle) != len(inc_faces):
        return None
    return faces_cycle, edges_cycle


def bevel_edges(
    mesh: EditableMesh,
    width: float = 0.02,
    segments: int = 1,
    angle_min_deg: float = 40.0,
    *,
    edges: set[tuple[int, int]] | None = None,
    clamp_overlap: bool = True,
) -> EditableMesh:
    """Partial-manifold BoundVert/VMesh polygonal bevel (chamfer or smooth fillet).

    Features:
    - Local per-edge overlap clamping (a tiny 1mm edge elsewhere never shrinks unrelated bevels).
    - Exact topological cyclic half-edge fan reconstruction around every vertex (handles convex,
      concave inner corners, T-junctions, stepped L-blocks, and partial edge selections while
      preserving 0 boundary edges and 0 non-manifold edges on closed manifold inputs).
    - Oriented unmatched half-edge loop chaining for corner caps (immune to saddle normal errors).
    """
    if width <= 1e-6 or mesh.num_faces == 0:
        return mesh.copy()

    adj = mesh.adjacency()
    raw_bevel = (
        {edge_key(a, b) for a, b in edges}
        if edges is not None
        else select_edges_by_angle(mesh, angle_min_deg=angle_min_deg)
    )
    if not raw_bevel:
        return mesh.copy()

    segs = max(1, int(segments))
    pos = mesh.positions.astype(np.float64)
    face_nrms = adj.face_normals.astype(np.float64)
    face_centers = adj.face_centers.astype(np.float64)

    # Filter out edges whose endpoints lack a clean manifold cyclic fan
    vert_fans: dict[int, tuple[list[int], list[tuple[int, int]]]] = {}
    bevel_set: set[tuple[int, int]] = set()
    for ek in raw_bevel:
        a, b = ek
        if len(adj.edge_faces.get(ek, ())) != 2:
            continue
        if a not in vert_fans:
            fan_a = _order_vertex_fan(a, mesh, adj)
            if fan_a is not None:
                vert_fans[a] = fan_a
        if b not in vert_fans:
            fan_b = _order_vertex_fan(b, mesh, adj)
            if fan_b is not None:
                vert_fans[b] = fan_b
        if a in vert_fans and b in vert_fans:
            bevel_set.add(ek)

    if not bevel_set:
        return mesh.copy()

    # Local per-edge overlap clamping (only constrained by edges adjacent to ek itself!)
    edge_width: dict[tuple[int, int], float] = {}
    for ek in bevel_set:
        a, b = ek
        adj_lens: list[float] = []
        for nb in adj.vert_edges.get(a, ()):
            if nb != b:
                ln = float(np.linalg.norm(pos[nb] - pos[a]))
                if ln > 1e-7:
                    adj_lens.append(ln)
        for nb in adj.vert_edges.get(b, ()):
            if nb != a:
                ln = float(np.linalg.norm(pos[nb] - pos[b]))
                if ln > 1e-7:
                    adj_lens.append(ln)
        if clamp_overlap and adj_lens:
            local_limit = min(adj_lens) * 0.42
            w_eff = min(float(width), local_limit)
        else:
            w_eff = float(width)
        if w_eff > 1e-6:
            edge_width[ek] = w_eff

    bevel_set = set(edge_width.keys())
    if not bevel_set:
        return mesh.copy()

    bevel_verts: set[int] = set()
    for a, b in bevel_set:
        bevel_verts.add(a)
        bevel_verts.add(b)

    # Start new_pos with all original vertices (untouched vertices keep their exact IDs!)
    new_pos: list[list[float]] = [p.tolist() for p in pos]

    def add_pt(p: np.ndarray) -> int:
        idx = len(new_pos)
        new_pos.append([float(p[0]), float(p[1]), float(p[2])])
        return idx

    # Map (fi, orig_v) -> ordered list of replacement vertex IDs along face fi's ring
    # Usually length 1 ([bv]), or length >= 2 ([bv_in, ..., bv_out]) for k>=3 sectors / B==1 splits.
    face_v_replace: dict[tuple[int, int], list[int]] = {}
    # Also record which BoundVerts belong to each original vertex `v` for corner-cap reconstruction
    vert_bound_verts: dict[int, set[int]] = defaultdict(set)

    def _slide_along_edge(v: int, nb: int, dist: float) -> int:
        dvec = pos[nb] - pos[v]
        elen = float(np.linalg.norm(dvec))
        if elen < 1e-9:
            return v
        d = min(max(dist, 1e-6), elen * 0.42)
        return add_pt(pos[v] + (dvec / elen) * d)

    def _other(ek: tuple[int, int], v: int) -> int:
        return ek[1] if ek[0] == v else ek[0]

    for v in sorted(bevel_verts):
        faces_cyc, edges_cyc = vert_fans[v]
        m = len(faces_cyc)
        bev_indices = [i for i in range(m) if edges_cyc[i] in bevel_set]
        b_cnt = len(bev_indices)
        if b_cnt == 0:
            continue

        if b_cnt == 1:
            # Single beveled edge ending at v (T-junction / partial bevel termination)
            bi = bev_indices[0]
            # Rotate cycle so bi is index 0
            f_rot = faces_cyc[bi:] + faces_cyc[:bi]
            e_rot = edges_cyc[bi:] + edges_cyc[:bi]
            w0 = edge_width[e_rot[0]]
            nb_start = _other(e_rot[1], v)
            nb_end = _other(e_rot[m - 1], v)
            # Compute slide distance accounting for angle between e_rot[0] and side edges
            t0 = pos[_other(e_rot[0], v)] - pos[v]
            t0 /= max(float(np.linalg.norm(t0)), 1e-9)
            ts = pos[nb_start] - pos[v]
            ts /= max(float(np.linalg.norm(ts)), 1e-9)
            te = pos[nb_end] - pos[v]
            te /= max(float(np.linalg.norm(te)), 1e-9)
            sin_s = max(float(np.linalg.norm(np.cross(t0, ts))), 0.35)
            sin_e = max(float(np.linalg.norm(np.cross(t0, te))), 0.35)
            bv_start = _slide_along_edge(v, nb_start, w0 / sin_s)
            bv_end = _slide_along_edge(v, nb_end, w0 / sin_e)

            face_v_replace[(f_rot[0], v)] = [bv_start]
            face_v_replace[(f_rot[m - 1], v)] = [bv_end]
            vert_bound_verts[v].update((bv_start, bv_end))
            if m == 3:
                if segs == 1:
                    face_v_replace[(f_rot[1], v)] = [bv_start, bv_end]
                else:
                    face_v_replace[(f_rot[1], v)] = [bv_start, v, bv_end]
                    vert_bound_verts[v].add(v)
            else:
                face_v_replace[(f_rot[1], v)] = [bv_start, v]
                face_v_replace[(f_rot[m - 2], v)] = [v, bv_end]
                for mid_i in range(2, m - 2):
                    face_v_replace[(f_rot[mid_i], v)] = [v]
                vert_bound_verts[v].add(v)
            continue

        # B >= 2: partition cycle into B contiguous sectors between consecutive beveled edges
        for si in range(b_cnt):
            idx0 = bev_indices[si]
            idx1 = bev_indices[(si + 1) % b_cnt]
            # Faces in sector: idx0 .. (idx1 - 1) mod m
            sec_faces: list[int] = []
            sec_inner_edges: list[tuple[int, int]] = []
            cur = idx0
            while True:
                sec_faces.append(faces_cyc[cur])
                nxt = (cur + 1) % m
                if nxt == idx1:
                    break
                sec_inner_edges.append(edges_cyc[nxt])
                cur = nxt

            e_start = edges_cyc[idx0]
            e_end = edges_cyc[idx1]
            w_start = edge_width[e_start]
            w_end = edge_width[e_end]
            k = len(sec_faces)

            if k == 1:
                fi = sec_faces[0]
                u = _other(e_start, v)
                w_nb = _other(e_end, v)
                lu = float(np.linalg.norm(pos[u] - pos[v]))
                lw = float(np.linalg.norm(pos[w_nb] - pos[v]))
                t_prev = (pos[u] - pos[v]) / max(lu, 1e-9)
                t_next = (pos[w_nb] - pos[v]) / max(lw, 1e-9)
                max_sh = min(min(lu, lw) * 0.44, float(np.linalg.norm(face_centers[fi] - pos[v])) * 0.72)
                p_bv = _line_intersect_in_plane(
                    pos[v], t_prev, t_next, face_nrms[fi], w_start, w_end, face_centers[fi], max_sh
                )
                bv = add_pt(p_bv)
                face_v_replace[(fi, v)] = [bv]
                vert_bound_verts[v].add(bv)

            elif k == 2:
                # Two faces separated by 1 unbeveled edge u1: place shared BoundVert along u1
                u1 = sec_inner_edges[0]
                nb1 = _other(u1, v)
                tu = pos[nb1] - pos[v]
                tu_len = float(np.linalg.norm(tu))
                tu_dir = tu / max(tu_len, 1e-9)
                t_s = pos[_other(e_start, v)] - pos[v]
                t_s /= max(float(np.linalg.norm(t_s)), 1e-9)
                t_e = pos[_other(e_end, v)] - pos[v]
                t_e /= max(float(np.linalg.norm(t_e)), 1e-9)
                sin_s = max(float(np.linalg.norm(np.cross(t_s, tu_dir))), 0.35)
                sin_e = max(float(np.linalg.norm(np.cross(t_e, tu_dir))), 0.35)
                dist = max(w_start / sin_s, w_end / sin_e)
                bv = _slide_along_edge(v, nb1, dist)
                face_v_replace[(sec_faces[0], v)] = [bv]
                face_v_replace[(sec_faces[1], v)] = [bv]
                vert_bound_verts[v].add(bv)

            else:
                # k >= 3 faces with >= 2 interior unbeveled edges (e.g. stepped L-block coplanar faces!)
                inner_bvs: list[int] = []
                t_s = pos[_other(e_start, v)] - pos[v]
                t_s /= max(float(np.linalg.norm(t_s)), 1e-9)
                t_e = pos[_other(e_end, v)] - pos[v]
                t_e /= max(float(np.linalg.norm(t_e)), 1e-9)
                for ei_idx, ue in enumerate(sec_inner_edges):
                    nb = _other(ue, v)
                    tu = pos[nb] - pos[v]
                    tu_dir = tu / max(float(np.linalg.norm(tu)), 1e-9)
                    if ei_idx == 0:
                        sin_a = max(float(np.linalg.norm(np.cross(t_s, tu_dir))), 0.35)
                        dist = w_start / sin_a
                    elif ei_idx == len(sec_inner_edges) - 1:
                        sin_a = max(float(np.linalg.norm(np.cross(t_e, tu_dir))), 0.35)
                        dist = w_end / sin_a
                    else:
                        dist = 0.5 * (w_start + w_end)
                    bv = _slide_along_edge(v, nb, dist)
                    inner_bvs.append(bv)
                    vert_bound_verts[v].add(bv)

                face_v_replace[(sec_faces[0], v)] = [inner_bvs[0]]
                face_v_replace[(sec_faces[-1], v)] = [inner_bvs[-1]]
                for mid_i in range(1, k - 1):
                    face_v_replace[(sec_faces[mid_i], v)] = [inner_bvs[mid_i - 1], inner_bvs[mid_i]]

    # 1. Rebuild all original faces with their replacement BoundVert chains
    new_faces: list[list[int]] = []
    new_uvs: list[list[tuple[float, float]]] = []
    chart_ids: list[int] = []
    old_chart_arr = mesh.face_attrs.get("chart_id")

    for fi, ring in enumerate(mesh.faces):
        n = len(ring)
        uvs = mesh.corner_uvs[fi] if fi < len(mesh.corner_uvs) else [(0.0, 0.0)] * n
        new_ring: list[int] = []
        new_f_uv: list[tuple[float, float]] = []
        for li, vi in enumerate(ring):
            rep = face_v_replace.get((fi, vi))
            if rep is None:
                new_ring.append(vi)
                new_f_uv.append(uvs[li])
            else:
                for rv in rep:
                    if not new_ring or new_ring[-1] != rv:
                        new_ring.append(rv)
                        new_f_uv.append(uvs[li])
        if len(new_ring) >= 2 and new_ring[0] == new_ring[-1]:
            new_ring.pop()
            new_f_uv.pop()
        if len(new_ring) >= 3:
            new_faces.append(new_ring)
            new_uvs.append(new_f_uv)
            chart_ids.append(
                int(old_chart_arr[fi]) if old_chart_arr is not None and fi < len(old_chart_arr) else fi
            )

    next_chart = (max(chart_ids) + 1) if chart_ids else 0

    # Helper: get the exact BoundVert at endpoint `v` on face `fi` bordering beveled edge `ek`
    def _face_edge_bv(fi: int, v: int, outgoing: bool) -> int:
        rep = face_v_replace.get((fi, v))
        if not rep:
            return v
        # Face enters v via rep[0] and leaves v via rep[-1]
        return rep[-1] if outgoing else rep[0]

    # Shared profile arc cache keyed by (orig_v, edge_key(bv0, bv1)) so B==2 junctions share exact verts!
    arc_cache: dict[tuple[int, tuple[int, int]], list[int]] = {}

    def _get_profile_arc(orig_v: int, bv_from: int, bv_to: int) -> list[int]:
        """Return ordered vertex chain [bv_from, mid_1, ..., mid_{segs-1}, bv_to]."""
        if segs == 1 or bv_from == bv_to:
            return [bv_from, bv_to]
        ck = (orig_v, edge_key(bv_from, bv_to))
        cached = arc_cache.get(ck)
        if cached is not None:
            if cached[0] == bv_from and cached[-1] == bv_to:
                return cached
            return list(reversed(cached))
        p0 = np.asarray(new_pos[bv_from], dtype=np.float64)
        p1 = np.asarray(new_pos[bv_to], dtype=np.float64)
        pv = pos[orig_v]
        chain = [bv_from]
        for si in range(1, segs):
            t = si / float(segs)
            p_lin = (1.0 - t) * p0 + t * p1
            bulge = math.sin(math.pi * t) * 0.41421356
            q = p_lin + (pv - p_lin) * bulge
            vid = add_pt(q)
            chain.append(vid)
            vert_bound_verts[orig_v].add(vid)
        chain.append(bv_to)
        arc_cache[ck] = chain
        return chain

    # 2. Emit bevel strips across every beveled edge with exact opposing half-edge winding
    for ek in sorted(bevel_set):
        a, b = ek
        f_ab_list = adj.directed_edge_face.get((a, b), [])
        f_ba_list = adj.directed_edge_face.get((b, a), [])
        if len(f_ab_list) != 1 or len(f_ba_list) != 1:
            continue
        f_left = f_ab_list[0]   # traverses a -> b
        f_right = f_ba_list[0]  # traverses b -> a

        # f_left has directed edge bv_la -> bv_lb; f_right has bv_rb -> bv_ra
        bv_la = _face_edge_bv(f_left, a, outgoing=True)
        bv_lb = _face_edge_bv(f_left, b, outgoing=False)
        bv_rb = _face_edge_bv(f_right, b, outgoing=True)
        bv_ra = _face_edge_bv(f_right, a, outgoing=False)

        arc_a = _get_profile_arc(a, bv_la, bv_ra)
        arc_b = _get_profile_arc(b, bv_lb, bv_rb)
        edge_len = float(np.linalg.norm(pos[b] - pos[a]))
        bw_total = float(
            np.linalg.norm(
                np.asarray(new_pos[bv_ra], dtype=np.float64)
                - np.asarray(new_pos[bv_la], dtype=np.float64)
            )
        )

        # Strip traverses bv_lb -> bv_la on f_left side and bv_ra -> bv_rb on f_right side!
        for si in range(segs):
            v00 = arc_b[si]
            v01 = arc_a[si]
            v11 = arc_a[si + 1]
            v10 = arc_b[si + 1]
            quad = [v00, v01, v11, v10]
            # Deduplicate consecutive identical verts (in degenerate edge case)
            clean_q: list[int] = []
            for qv in quad:
                if not clean_q or clean_q[-1] != qv:
                    clean_q.append(qv)
            if len(clean_q) >= 2 and clean_q[0] == clean_q[-1]:
                clean_q.pop()
            if len(clean_q) >= 3:
                tv0 = (si / float(segs)) * bw_total
                tv1 = ((si + 1) / float(segs)) * bw_total
                uv_q = [(0.0, tv0), (edge_len, tv0), (edge_len, tv1), (0.0, tv1)][: len(clean_q)]
                new_faces.append(clean_q)
                new_uvs.append(uv_q)
                chart_ids.append(next_chart)
        next_chart += 1

    # 3. Reconstruct corner caps directly from unmatched directed half-edges at each bevel_vert!
    # Every existing face (original + bevel strips) contributes directed half-edges (u -> w).
    # For any vertex v, the corner cap MUST close every unmatched half-edge touching vert_bound_verts[v]
    # in the EXACT opposite direction (w -> u) -> mathematically guaranteed watertight & outward CCW!
    dir_edge_counts: dict[tuple[int, int], int] = defaultdict(int)
    for ring in new_faces:
        rn = len(ring)
        for k in range(rn):
            dir_edge_counts[(ring[k], ring[(k + 1) % rn])] += 1

    # Find all open boundary directed edges needing a reverse mate
    needed_next: dict[int, list[int]] = defaultdict(list)
    for (u, w), cnt in dir_edge_counts.items():
        rev_cnt = dir_edge_counts.get((w, u), 0)
        if cnt > rev_cnt:
            # Corner cap must traverse w -> u
            for _ in range(cnt - rev_cnt):
                needed_next[w].append(u)

    for v in sorted(bevel_verts):
        vset = vert_bound_verts.get(v)
        if not vset:
            continue
        # Extract local directed edges strictly within vset
        local_adj: dict[int, list[int]] = defaultdict(list)
        local_edge_count = 0
        for u in vset:
            for w in needed_next.get(u, ()):
                if w in vset:
                    local_adj[u].append(w)
                    local_edge_count += 1
        if local_edge_count < 3:
            continue

        # Trace all closed loops within local_adj
        while True:
            start = next((u for u, lst in local_adj.items() if lst), None)
            if start is None:
                break
            loop = [start]
            curr = local_adj[start].pop(0)
            guard = local_edge_count + 4
            steps = 0
            while curr != start and steps < guard:
                loop.append(curr)
                nxt_list = local_adj.get(curr)
                if not nxt_list:
                    break
                curr = nxt_list.pop(0)
                steps += 1
            if curr != start or len(loop) < 3:
                continue

            pts_loop = np.asarray([new_pos[i] for i in loop], dtype=np.float64)
            ctr = np.mean(pts_loop, axis=0)
            # Compute local tangent frame from Newell normal of the oriented loop
            nxt_pts = np.roll(pts_loop, -1, axis=0)
            lnx = float(np.sum((pts_loop[:, 1] - nxt_pts[:, 1]) * (pts_loop[:, 2] + nxt_pts[:, 2])))
            lny = float(np.sum((pts_loop[:, 2] - nxt_pts[:, 2]) * (pts_loop[:, 0] + nxt_pts[:, 0])))
            lnz = float(np.sum((pts_loop[:, 0] - nxt_pts[:, 0]) * (pts_loop[:, 1] + nxt_pts[:, 1])))
            lnrm = np.array([lnx, lny, lnz], dtype=np.float64)
            ln_len = float(np.linalg.norm(lnrm))
            lnrm = lnrm / ln_len if ln_len > 1e-10 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
            ref = np.array([0.0, 1.0, 0.0]) if abs(lnrm[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
            tx = np.cross(ref, lnrm)
            tx /= max(float(np.linalg.norm(tx)), 1e-9)
            ty = np.cross(lnrm, tx)

            if segs > 1 or len(loop) > 4:
                bulge = 0.41421356 if segs > 1 else 0.0
                cap_center = ctr + (pos[v] - ctr) * bulge
                cid = add_pt(cap_center)
                for k in range(len(loop)):
                    a_i = loop[k]
                    b_i = loop[(k + 1) % len(loop)]
                    pa = np.asarray(new_pos[a_i], dtype=np.float64)
                    pb = np.asarray(new_pos[b_i], dtype=np.float64)
                    new_faces.append([a_i, b_i, cid])
                    new_uvs.append(
                        [
                            (float(np.dot(pa - ctr, tx)), float(np.dot(pa - ctr, ty))),
                            (float(np.dot(pb - ctr, tx)), float(np.dot(pb - ctr, ty))),
                            (0.0, 0.0),
                        ]
                    )
                    chart_ids.append(next_chart)
                next_chart += 1
            else:
                new_faces.append(loop)
                new_uvs.append(
                    [
                        (
                            float(np.dot(np.asarray(new_pos[i], dtype=np.float64) - ctr, tx)),
                            float(np.dot(np.asarray(new_pos[i], dtype=np.float64) - ctr, ty)),
                        )
                        for i in loop
                    ]
                )
                chart_ids.append(next_chart)
                next_chart += 1

    res = EditableMesh(
        positions=np.asarray(new_pos, dtype=np.float32),
        faces=new_faces,
        corner_uvs=new_uvs,
        sharp_edges=set(),
        seam_edges=set(),
        face_attrs={"chart_id": np.asarray(chart_ids, dtype=np.int32)},
    )
    res = weld_vertices(res, tolerance=1e-6)
    res.invalidate_topology()
    return res


def subdivide_catmull_clark(mesh: EditableMesh, levels: int = 1) -> EditableMesh:
    """Classic Catmull-Clark subdivision surface preserving UV interpolation and outward winding."""
    cur = mesh.copy()
    for _ in range(max(0, int(levels))):
        adj = cur.adjacency()
        pos = cur.positions.astype(np.float64)
        nf = len(cur.faces)
        nv = cur.num_vertices

        # Face points: centroid of each face
        fp_start = nv
        face_pts = adj.face_centers.astype(np.float64)
        face_uv_centers = [
            (
                sum(u[0] for u in cur.corner_uvs[fi]) / max(len(cur.corner_uvs[fi]), 1),
                sum(u[1] for u in cur.corner_uvs[fi]) / max(len(cur.corner_uvs[fi]), 1),
            )
            for fi in range(nf)
        ]

        # Edge points
        edges = sorted(adj.edge_faces.keys())
        edge_vid: dict[tuple[int, int], int] = {}
        edge_pts: list[np.ndarray] = []
        ep_start = fp_start + nf
        for ei, ek in enumerate(edges):
            a, b = ek
            fs = adj.edge_faces[ek]
            if len(fs) == 2 and ek not in cur.sharp_edges:
                ep = (pos[a] + pos[b] + face_pts[fs[0]] + face_pts[fs[1]]) * 0.25
            else:
                ep = (pos[a] + pos[b]) * 0.5
            edge_vid[ek] = ep_start + ei
            edge_pts.append(ep)

        # Updated original vertex points
        new_orig = pos.copy()
        for v in range(nv):
            inc_faces = list(set(adj.vert_faces.get(v, [])))
            nbrs = sorted(adj.vert_edges.get(v, set()))
            if not inc_faces or not nbrs:
                continue
            b_edges = [edge_key(v, nb) for nb in nbrs if len(adj.edge_faces.get(edge_key(v, nb), [])) == 1]
            s_edges = [edge_key(v, nb) for nb in nbrs if edge_key(v, nb) in cur.sharp_edges]
            if len(b_edges) >= 2:
                mids = [(pos[a] + pos[b]) * 0.5 for a, b in b_edges[:2]]
                new_orig[v] = (pos[v] * 0.5 + mids[0] * 0.25 + mids[1] * 0.25)
            elif len(s_edges) >= 3:
                new_orig[v] = pos[v]
            elif len(s_edges) == 2:
                a0 = s_edges[0][1] if s_edges[0][0] == v else s_edges[0][0]
                a1 = s_edges[1][1] if s_edges[1][0] == v else s_edges[1][0]
                new_orig[v] = pos[v] * 0.75 + (pos[a0] + pos[a1]) * 0.125
            else:
                n = len(inc_faces)
                if n < 3:
                    continue
                F = np.mean([face_pts[fi] for fi in inc_faces], axis=0)
                R = np.mean([(pos[v] + pos[nb]) * 0.5 for nb in nbrs], axis=0)
                new_orig[v] = (F + 2.0 * R + (n - 3) * pos[v]) / n

        all_pos = np.vstack([new_orig, face_pts, np.asarray(edge_pts, dtype=np.float64)]).astype(np.float32)

        old_charts = cur.face_attrs.get("chart_id")
        new_faces: list[list[int]] = []
        new_uvs: list[list[tuple[float, float]]] = []
        new_charts: list[int] = []
        new_sharp: set[tuple[int, int]] = set()
        new_seam: set[tuple[int, int]] = set()

        for fi, ring in enumerate(cur.faces):
            m = len(ring)
            uvs = cur.corner_uvs[fi]
            fp_i = fp_start + fi
            fuv = face_uv_centers[fi]
            cid = int(old_charts[fi]) if old_charts is not None and fi < len(old_charts) else 0
            for k in range(m):
                v_prev = ring[(k - 1) % m]
                v_curr = ring[k]
                v_next = ring[(k + 1) % m]
                e_prev = edge_key(v_prev, v_curr)
                e_next = edge_key(v_curr, v_next)
                ep_prev = edge_vid[e_prev]
                ep_next = edge_vid[e_next]
                uv_prev = ((uvs[(k - 1) % m][0] + uvs[k][0]) * 0.5, (uvs[(k - 1) % m][1] + uvs[k][1]) * 0.5)
                uv_next = ((uvs[(k + 1) % m][0] + uvs[k][0]) * 0.5, (uvs[(k + 1) % m][1] + uvs[k][1]) * 0.5)
                new_faces.append([v_curr, ep_next, fp_i, ep_prev])
                new_uvs.append([uvs[k], uv_next, fuv, uv_prev])
                new_charts.append(cid)
                if e_prev in cur.sharp_edges:
                    new_sharp.add(edge_key(v_curr, ep_prev))
                if e_next in cur.sharp_edges:
                    new_sharp.add(edge_key(v_curr, ep_next))
                if e_prev in cur.seam_edges:
                    new_seam.add(edge_key(v_curr, ep_prev))
                if e_next in cur.seam_edges:
                    new_seam.add(edge_key(v_curr, ep_next))

        cur = EditableMesh(
            positions=all_pos,
            faces=new_faces,
            corner_uvs=new_uvs,
            sharp_edges=new_sharp,
            seam_edges=new_seam,
            face_attrs={"chart_id": np.asarray(new_charts, dtype=np.int32)},
        )
    return cur


def loop_cut(mesh: EditableMesh, axis: str = "y", position: float = 0.0) -> EditableMesh:
    """Slice mesh faces cleanly across an axis-aligned plane (`x`, `y`, or `z` = `position`)."""
    ax = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    pos = mesh.positions.astype(np.float64)
    new_pos = pos.tolist()
    edge_split_vid: dict[tuple[int, int], int] = {}

    def get_split(a: int, b: int) -> int:
        ek = edge_key(a, b)
        if ek in edge_split_vid:
            return edge_split_vid[ek]
        da = float(pos[a, ax] - position)
        db = float(pos[b, ax] - position)
        t = da / (da - db) if abs(da - db) > 1e-12 else 0.5
        p = pos[a] + (pos[b] - pos[a]) * t
        vid = len(new_pos)
        new_pos.append(p.tolist())
        edge_split_vid[ek] = vid
        return vid

    new_faces: list[list[int]] = []
    new_uvs: list[list[tuple[float, float]]] = []
    old_charts = mesh.face_attrs.get("chart_id")
    new_charts: list[int] = []
    eps = 1e-6

    for fi, ring in enumerate(mesh.faces):
        uvs = mesh.corner_uvs[fi]
        cid = int(old_charts[fi]) if old_charts is not None and fi < len(old_charts) else 0
        vals = [float(pos[v, ax] - position) for v in ring]
        if all(d >= -eps for d in vals) or all(d <= eps for d in vals):
            new_faces.append(list(ring))
            new_uvs.append(list(uvs))
            new_charts.append(cid)
            continue

        # Split polygon into positive and negative rings
        pos_r: list[int] = []
        pos_u: list[tuple[float, float]] = []
        neg_r: list[int] = []
        neg_u: list[tuple[float, float]] = []
        m = len(ring)
        for k in range(m):
            a, b = ring[k], ring[(k + 1) % m]
            da, db = vals[k], vals[(k + 1) % m]
            ua, ub = uvs[k], uvs[(k + 1) % m]
            if da >= -eps:
                pos_r.append(a)
                pos_u.append(ua)
            if da <= eps:
                neg_r.append(a)
                neg_u.append(ua)
            if (da > eps and db < -eps) or (da < -eps and db > eps):
                sv = get_split(a, b)
                t = da / (da - db)
                suv = (ua[0] + (ub[0] - ua[0]) * t, ua[1] + (ub[1] - ua[1]) * t)
                pos_r.append(sv)
                pos_u.append(suv)
                neg_r.append(sv)
                neg_u.append(suv)

        if len(pos_r) >= 3:
            new_faces.append(pos_r)
            new_uvs.append(pos_u)
            new_charts.append(cid)
        if len(neg_r) >= 3:
            new_faces.append(neg_r)
            new_uvs.append(neg_u)
            new_charts.append(cid)

    res = EditableMesh(
        positions=np.asarray(new_pos, dtype=np.float32),
        faces=new_faces,
        corner_uvs=new_uvs,
        sharp_edges=set(mesh.sharp_edges),
        seam_edges=set(mesh.seam_edges),
        face_attrs={"chart_id": np.asarray(new_charts, dtype=np.int32)},
    )
    return res


def mirror_mesh(mesh: EditableMesh, axis: str = "x", *, merge_original: bool = True) -> EditableMesh:
    ax = axis.lower()
    sx = -1.0 if ax == "x" else 1.0
    sy = -1.0 if ax == "y" else 1.0
    sz = -1.0 if ax == "z" else 1.0
    mat: Mat4 = mat4_scale(sx, sy, sz)
    mirrored = mesh.transformed(mat)
    if merge_original:
        return EditableMesh.merge([mesh, mirrored])
    return mirrored


def solidify(
    mesh: EditableMesh,
    thickness: float = 0.05,
    *,
    offset: float = -1.0,
    flat_bottom_y: float | None = None,
) -> EditableMesh:
    """Turn an open surface sheet into a closed watertight manifold solid with rim walls.

    - `offset = -1.0`: extrudes backward along -vertex_normal (standard shell thickness).
    - `offset = +1.0`: extrudes forward along +vertex_normal.
    - `offset = 0.0`: centers shell around original surface.
    - `flat_bottom_y`: optional constant Y floor for the back face (ideal for solid terrain skirts!).
    """
    if mesh.num_faces == 0 or mesh.num_vertices == 0:
        return mesh.copy()

    t = abs(float(thickness))
    if t < 1e-6:
        return mesh.copy()

    adj = mesh.adjacency()
    vn = mesh.vertex_normals().astype(np.float64)
    pos = mesh.positions.astype(np.float64)
    nv = mesh.num_vertices

    # Top shell and bottom shell vertex positions
    d_top = 0.5 * (float(offset) + 1.0) * t
    d_bot = 0.5 * (float(offset) - 1.0) * t
    pos_top = pos + vn * d_top
    if flat_bottom_y is not None:
        pos_bot = pos.copy()
        pos_bot[:, 1] = float(flat_bottom_y)
    else:
        pos_bot = pos + vn * d_bot

    all_pos = np.vstack([pos_top, pos_bot]).astype(np.float32)

    old_charts = mesh.face_attrs.get("chart_id")
    chart_top = [
        int(old_charts[fi]) if old_charts is not None and fi < len(old_charts) else 0
        for fi in range(mesh.num_faces)
    ]
    next_chart = (max(chart_top) + 1) if chart_top else 1

    new_faces: list[list[int]] = []
    new_uvs: list[list[tuple[float, float]]] = []
    new_charts: list[int] = []
    sharp = set(mesh.sharp_edges)
    seams = set(mesh.seam_edges)

    # Top faces (original winding)
    for fi, ring in enumerate(mesh.faces):
        uvs = list(mesh.corner_uvs[fi]) if fi < len(mesh.corner_uvs) else [(0.0, 0.0)] * len(ring)
        new_faces.append(list(ring))
        new_uvs.append(uvs)
        new_charts.append(chart_top[fi])

    # Bottom faces (reversed winding + vertex offset `nv`)
    bot_chart_off = next_chart
    for fi, ring in enumerate(mesh.faces):
        uvs = list(mesh.corner_uvs[fi]) if fi < len(mesh.corner_uvs) else [(0.0, 0.0)] * len(ring)
        new_faces.append([v + nv for v in reversed(ring)])
        new_uvs.append(list(reversed(uvs)))
        new_charts.append(bot_chart_off + chart_top[fi])
    next_chart = (max(new_charts) + 1) if new_charts else next_chart + 1

    # Stitch rim wall quads along every open boundary edge
    rim_u = 0.0
    for ek, fs in adj.edge_faces.items():
        if len(fs) != 1:
            continue
        fi = fs[0]
        ring = mesh.faces[fi]
        a, b = ek
        # Find directed orientation of (a, b) in `ring`
        ia = ring.index(a)
        if ring[(ia + 1) % len(ring)] == b:
            u0, u1 = a, b
        else:
            u0, u1 = b, a
        # Top face traverses u0 -> u1, bottom face traverses (u1+nv) -> (u0+nv)
        # Rim quad must traverse u1 -> u0 -> (u0+nv) -> (u1+nv)
        w_e = float(np.linalg.norm(all_pos[u1] - all_pos[u0]))
        h_e = float(np.linalg.norm(all_pos[u0 + nv] - all_pos[u0]))
        new_faces.append([u1, u0, u0 + nv, u1 + nv])
        new_uvs.append([(rim_u, 0.0), (rim_u + w_e, 0.0), (rim_u + w_e, h_e), (rim_u, h_e)])
        new_charts.append(next_chart)
        rim_u += w_e
        sharp.add(edge_key(u0, u1))
        sharp.add(edge_key(u0 + nv, u1 + nv))
        seams.add(edge_key(u0, u1))
        seams.add(edge_key(u0 + nv, u1 + nv))

    res = EditableMesh(
        positions=all_pos,
        faces=new_faces,
        corner_uvs=new_uvs,
        sharp_edges=sharp,
        seam_edges=seams,
        face_attrs={"chart_id": np.asarray(new_charts, dtype=np.int32)},
    )
    res.ensure_outward_winding()
    res.invalidate_topology()
    return res


def loft_profiles(
    profiles_3d: list[np.ndarray],
    *,
    closed_u: bool = True,
    closed_v: bool = False,
    cap_ends: bool = True,
) -> EditableMesh:
    """Skin a sequence of 3D cross-section rings into a smooth quad mesh with arc-length UVs."""
    if len(profiles_3d) < 2:
        raise ValueError("loft_profiles requires at least 2 cross-section rings")
    rings_pts = [np.asarray(p, dtype=np.float64) for p in profiles_3d]
    m = int(rings_pts[0].shape[0])
    if m < 3:
        raise ValueError("Each loft profile must have at least 3 points")
    for r in rings_pts:
        if r.shape != (m, 3):
            raise ValueError(f"All loft profiles must share shape ({m}, 3), got {r.shape}")

    n_rings = len(rings_pts)
    positions: list[list[float]] = []
    ring_vids: list[list[int]] = []
    for r in rings_pts:
        vids = []
        for p in r:
            vids.append(len(positions))
            positions.append([float(p[0]), float(p[1]), float(p[2])])
        ring_vids.append(vids)

    # Arc-length V along ring centroids and U along mean ring perimeter
    ctrs = [np.mean(r, axis=0) for r in rings_pts]
    v_coords = [0.0]
    for i in range(1, n_rings):
        v_coords.append(v_coords[-1] + float(np.linalg.norm(ctrs[i] - ctrs[i - 1])))

    u_coords = [0.0]
    for j in range(1, m + 1):
        seg_lens = [float(np.linalg.norm(r[j % m] - r[j - 1])) for r in rings_pts]
        u_coords.append(u_coords[-1] + sum(seg_lens) / len(seg_lens))

    faces: list[list[int]] = []
    uvs: list[list[tuple[float, float]]] = []
    chart_ids: list[int] = []
    seams: set[tuple[int, int]] = set()
    sharp: set[tuple[int, int]] = set()

    v_pairs = [(i, i + 1) for i in range(n_rings - 1)]
    if closed_v:
        v_pairs.append((n_rings - 1, 0))
    u_steps = m if closed_u else (m - 1)

    for i0, i1 in v_pairs:
        r0 = ring_vids[i0]
        r1 = ring_vids[i1]
        v0 = v_coords[i0]
        v1 = v_coords[i1] if i1 > i0 else (v_coords[-1] + float(np.linalg.norm(ctrs[0] - ctrs[-1])))
        for j in range(u_steps):
            jn = (j + 1) % m
            faces.append([r0[j], r0[jn], r1[jn], r1[j]])
            uvs.append([(u_coords[j], v0), (u_coords[j + 1], v0), (u_coords[j + 1], v1), (u_coords[j], v1)])
            chart_ids.append(0)
            if j == 0 and closed_u:
                seams.add(edge_key(r0[j], r1[j]))

    if cap_ends and closed_u and not closed_v:
        # Start cap (reversed)
        c0 = len(positions)
        positions.append(ctrs[0].tolist())
        r0 = ring_vids[0]
        p0_arr = rings_pts[0]
        n0 = np.cross(p0_arr[1] - ctrs[0], p0_arr[2] - ctrs[0])
        n0 /= max(float(np.linalg.norm(n0)), 1e-9)
        ref = np.array([0.0, 1.0, 0.0]) if abs(n0[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
        tx = np.cross(ref, n0)
        tx /= max(float(np.linalg.norm(tx)), 1e-9)
        ty = np.cross(n0, tx)
        for j in range(m):
            jn = (j + 1) % m
            faces.append([r0[jn], r0[j], c0])
            uvs.append(
                [
                    (float(np.dot(p0_arr[jn] - ctrs[0], tx)), float(np.dot(p0_arr[jn] - ctrs[0], ty))),
                    (float(np.dot(p0_arr[j] - ctrs[0], tx)), float(np.dot(p0_arr[j] - ctrs[0], ty))),
                    (0.0, 0.0),
                ]
            )
            chart_ids.append(1)
            sharp.add(edge_key(r0[j], r0[jn]))
            seams.add(edge_key(r0[j], r0[jn]))

        # End cap
        c1 = len(positions)
        positions.append(ctrs[-1].tolist())
        r1 = ring_vids[-1]
        p1_arr = rings_pts[-1]
        for j in range(m):
            jn = (j + 1) % m
            faces.append([r1[j], r1[jn], c1])
            uvs.append(
                [
                    (float(np.dot(p1_arr[j] - ctrs[-1], tx)), float(np.dot(p1_arr[j] - ctrs[-1], ty))),
                    (float(np.dot(p1_arr[jn] - ctrs[-1], tx)), float(np.dot(p1_arr[jn] - ctrs[-1], ty))),
                    (0.0, 0.0),
                ]
            )
            chart_ids.append(2)
            sharp.add(edge_key(r1[j], r1[jn]))
            seams.add(edge_key(r1[j], r1[jn]))

    res = EditableMesh(
        positions=np.asarray(positions, dtype=np.float32),
        faces=faces,
        corner_uvs=uvs,
        sharp_edges=sharp,
        seam_edges=seams,
        face_attrs={"chart_id": np.asarray(chart_ids, dtype=np.int32)},
    )
    res.ensure_outward_winding()
    return res


def bridge_edge_loops(
    mesh: EditableMesh,
    loop_a: list[int],
    loop_b: list[int],
    *,
    segments: int = 1,
) -> EditableMesh:
    """Connect two equal-length vertex edge loops with a smooth quad bridge."""
    n = len(loop_a)
    if n < 3 or len(loop_b) != n:
        raise ValueError("bridge_edge_loops requires two equal-length loops with >= 3 vertices")
    out = mesh.copy()
    pos = out.positions.astype(np.float64)
    # Align loop_b rotation to minimize total edge distance to loop_a
    best_shift = 0
    best_rev = False
    best_cost = float("inf")
    for rev in (False, True):
        cand = list(reversed(loop_b)) if rev else list(loop_b)
        for sh in range(n):
            cost = sum(float(np.linalg.norm(pos[loop_a[i]] - pos[cand[(i + sh) % n]])) for i in range(n))
            if cost < best_cost:
                best_cost = cost
                best_shift = sh
                best_rev = rev
    b_aligned = list(reversed(loop_b)) if best_rev else list(loop_b)
    b_aligned = b_aligned[best_shift:] + b_aligned[:best_shift]

    segs = max(1, int(segments))
    new_pos = out.positions.tolist()
    rings = [list(loop_a)]
    for si in range(1, segs):
        t = si / float(segs)
        ring: list[int] = []
        for i in range(n):
            p = (1.0 - t) * pos[loop_a[i]] + t * pos[b_aligned[i]]
            ring.append(len(new_pos))
            new_pos.append(p.tolist())
        rings.append(ring)
    rings.append(b_aligned)

    chart_arr = out.ensure_face_attr("chart_id", default=0, dtype=np.int32).tolist()
    next_chart = (max(chart_arr) + 1) if chart_arr else 0
    new_faces = list(out.faces)
    new_uvs = [list(u) for u in out.corner_uvs]
    for si in range(segs):
        r0, r1 = rings[si], rings[si + 1]
        for i in range(n):
            inext = (i + 1) % n
            new_faces.append([r0[i], r0[inext], r1[inext], r1[i]])
            new_uvs.append([(i / n, si / segs), ((i + 1) / n, si / segs), ((i + 1) / n, (si + 1) / segs), (i / n, (si + 1) / segs)])
            chart_arr.append(next_chart)

    res = EditableMesh(
        positions=np.asarray(new_pos, dtype=np.float32),
        faces=new_faces,
        corner_uvs=new_uvs,
        sharp_edges=set(out.sharp_edges),
        seam_edges=set(out.seam_edges),
        face_attrs={"chart_id": np.asarray(chart_arr, dtype=np.int32)},
    )
    res.ensure_outward_winding()
    res.invalidate_topology()
    return res


def smooth_laplacian(
    mesh: EditableMesh,
    iterations: int = 2,
    factor: float = 0.45,
    *,
    preserve_boundary: bool = True,
    taubin: bool = True,
) -> EditableMesh:
    """Taubin shrink-free (or pure Laplacian) mesh smoothing."""
    out = mesh.copy()
    if out.num_vertices == 0 or iterations <= 0:
        return out
    adj = out.adjacency()
    boundary_verts: set[int] = set()
    if preserve_boundary:
        for ek, fs in adj.edge_faces.items():
            if len(fs) == 1:
                boundary_verts.add(ek[0])
                boundary_verts.add(ek[1])

    pos = out.positions.astype(np.float64)
    lam = float(np.clip(factor, 0.0, 0.95))
    mu = -lam * 1.04  # Taubin inflate pass prevents volume shrinkage

    def _pass(cur: np.ndarray, weight: float) -> np.ndarray:
        nxt = cur.copy()
        for v in range(out.num_vertices):
            if v in boundary_verts:
                continue
            nbrs = adj.vert_edges.get(v)
            if not nbrs:
                continue
            avg = np.mean(cur[list(nbrs)], axis=0)
            nxt[v] = cur[v] + (avg - cur[v]) * weight
        return nxt

    for _ in range(int(iterations)):
        pos = _pass(pos, lam)
        if taubin:
            pos = _pass(pos, mu)

    out.positions = pos.astype(np.float32)
    out.invalidate_topology()
    return out
