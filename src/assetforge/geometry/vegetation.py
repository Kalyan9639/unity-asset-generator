"""Procedural Vegetation Engine: Space Colonization (Runions), Weber-Penn Conifers,
Murray's Law Tapering, Arc-Length UV Bark Skinning, and Botanical Alpha-Cutout Leaf Cards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from assetforge.core.rng import PCG32
from assetforge.core.types import (
    PointCloud,
    quat_from_axis_angle,
    quat_from_two_vectors,
    quat_mul,
)
from assetforge.geometry.curves import parallel_transport_frames
from assetforge.geometry.editable_mesh import EditableMesh, edge_key


@dataclass
class TreeSkeleton:
    """Hierarchical branching skeleton produced by Space Colonization or Weber-Penn growth."""

    positions: np.ndarray  # float32 (N, 3)
    parents: np.ndarray  # int32 (N,), -1 for root
    radii: np.ndarray  # float32 (N,)
    depth: np.ndarray  # int32 (N,) branch order (0=trunk, 1=bough, 2=limb...)
    species: str = "oak"

    @property
    def num_nodes(self) -> int:
        return int(self.positions.shape[0])


def _apply_murrays_law(
    positions: np.ndarray,
    parents: np.ndarray,
    *,
    tip_radius: float = 0.016,
    trunk_radius: float = 0.24,
    exponent: float = 2.45,
    root_flare: float = 1.45,
) -> np.ndarray:
    """Compute biologically realistic radii via Murray's Law: r_p = (sum r_c^n)^(1/n) + root flare."""
    n = len(positions)
    children: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        p = int(parents[i])
        if p >= 0:
            children[p].append(i)

    # Topological post-order (parents always have smaller index than children)
    radii = np.full(n, float(tip_radius), dtype=np.float64)
    inv_exp = 1.0 / float(exponent)
    for i in range(n - 1, -1, -1):
        ch = children[i]
        if not ch:
            radii[i] = float(tip_radius)
        else:
            s = sum(radii[c] ** exponent for c in ch)
            radii[i] = max(float(tip_radius), s ** inv_exp)

    # Scale smoothly to target trunk base radius while preserving tip radius floor
    r0 = max(float(radii[0]), 1e-4)
    scale = float(trunk_radius) / r0
    radii = np.maximum(radii * scale, float(tip_radius) * 0.75)

    # Flared root buttress over lowest 14% of total tree height
    y_min = float(np.min(positions[:, 1]))
    y_max = float(np.max(positions[:, 1]))
    y_span = max(y_max - y_min, 0.5)
    for i in range(n):
        yh = (float(positions[i, 1]) - y_min) / y_span
        if yh < 0.14:
            t = 1.0 - yh / 0.14
            radii[i] *= 1.0 + (float(root_flare) - 1.0) * (t * t)

    return radii.astype(np.float32)


def build_space_colonization_skeleton(
    *,
    height_m: float = 5.5,
    crown_radius_m: float = 2.3,
    trunk_ratio: float = 0.36,
    trunk_radius_m: float = 0.24,
    crown_shape: str = "dome",  # dome | sphere | umbrella | gnarl
    attractor_count: int = 420,
    max_steps: int = 65,
    gnarl: float = 0.22,
    rng: PCG32 | None = None,
    seed: int = 42,
) -> TreeSkeleton:
    """Runions et al. (2007) Space Colonization branching tree skeleton."""
    r = rng if rng is not None else PCG32.from_key(seed, "space_col")
    h = max(1.2, float(height_m))
    cr = max(0.5, float(crown_radius_m))
    trunk_h = h * float(np.clip(trunk_ratio, 0.18, 0.65))
    crown_h = max(0.6, h - trunk_h)
    crown_cy = trunk_h + crown_h * 0.52

    # 1. Seed auxin attraction points inside the chosen crown envelope
    auxins: list[np.ndarray] = []
    shape_l = crown_shape.lower()
    attempts = 0
    while len(auxins) < int(attractor_count) and attempts < int(attractor_count) * 12:
        attempts += 1
        rx = r.uniform(-1.0, 1.0)
        ry = r.uniform(-1.0, 1.0)
        rz = r.uniform(-1.0, 1.0)
        if shape_l == "umbrella":
            # Wide flattened acacia-like crown concentrated near top
            if rx * rx + rz * rz + (ry * 1.65) ** 2 > 1.0:
                continue
            pt = np.array([rx * cr * 1.25, trunk_h + crown_h * (0.62 + ry * 0.32), rz * cr * 1.25], dtype=np.float64)
        elif shape_l == "dome":
            # Classic oak broad rounded dome with slightly fuller upper canopy
            if rx * rx + rz * rz + ry * ry > 1.0:
                continue
            if ry < -0.55 and (rx * rx + rz * rz) < 0.25:
                continue  # keep inner fork open so boughs show clearly!
            pt = np.array([rx * cr, crown_cy + ry * (crown_h * 0.54), rz * cr], dtype=np.float64)
        elif shape_l == "gnarl":
            if rx * rx + rz * rz + ry * ry > 1.0:
                continue
            pt = np.array([rx * cr * 1.1 + 0.15 * cr * math.sin(ry * 2.5), crown_cy + ry * (crown_h * 0.5), rz * cr * 1.05], dtype=np.float64)
        else:  # sphere
            if rx * rx + ry * ry + rz * rz > 1.0:
                continue
            pt = np.array([rx * cr, crown_cy + ry * (crown_h * 0.5), rz * cr], dtype=np.float64)
        if pt[1] >= trunk_h * 0.85:
            auxins.append(pt)

    aux_arr = np.asarray(auxins, dtype=np.float64) if auxins else np.zeros((0, 3), dtype=np.float64)

    # 2. Grow organic trunk up into the crown base, seeding 3-5 initial scaffold boughs
    step_len = max(0.14, h * 0.048)
    influence_r = cr * 1.15
    kill_r = step_len * 1.85

    nodes_pos: list[np.ndarray] = [np.array([0.0, 0.0, 0.0], dtype=np.float64)]
    nodes_par: list[int] = [-1]
    nodes_dep: list[int] = [0]

    trunk_steps = max(4, int(round(trunk_h / step_len)))
    lean_x = r.uniform(-0.08, 0.08) * h * 0.15
    lean_z = r.uniform(-0.08, 0.08) * h * 0.15
    cur_idx = 0
    for ti in range(1, trunk_steps + 1):
        t = ti / float(trunk_steps)
        sway_x = lean_x * t + math.sin(t * math.pi * 1.4) * gnarl * step_len * 1.2
        sway_z = lean_z * t + math.cos(t * math.pi * 1.2) * gnarl * step_len * 1.2
        p_new = np.array([sway_x, t * trunk_h, sway_z], dtype=np.float64)
        nodes_pos.append(p_new)
        nodes_par.append(cur_idx)
        nodes_dep.append(0)
        cur_idx = len(nodes_pos) - 1

    # Seed 4-5 angled primary bough starters around top of trunk so crown spreads widely
    n_boughs = 5 if shape_l != "gnarl" else 4
    base_top = nodes_pos[cur_idx]
    bough_angle0 = r.uniform(0.0, 2.0 * math.pi)
    for bi in range(n_boughs):
        ang = bough_angle0 + (2.0 * math.pi * bi) / n_boughs + r.uniform(-0.22, 0.22)
        elev = r.uniform(0.55, 0.95)
        d = np.array([math.cos(ang), elev, math.sin(ang)], dtype=np.float64)
        d /= np.linalg.norm(d)
        # Attach slightly below top for natural staggered fork
        attach = max(1, cur_idx - (bi % 2))
        p_b = nodes_pos[attach] + d * (step_len * 1.15)
        nodes_pos.append(p_b)
        nodes_par.append(attach)
        nodes_dep.append(1)

    # 3. Space Colonization iterative growth
    active_aux = np.ones(len(aux_arr), dtype=bool)
    max_nodes = 950
    for _step in range(int(max_steps)):
        if len(nodes_pos) >= max_nodes or not np.any(active_aux):
            break
        n_arr = np.asarray(nodes_pos, dtype=np.float64)
        act_idx = np.nonzero(active_aux)[0]
        a_pts = aux_arr[act_idx]

        # Pairwise distances (A, N) — small (< 500 x 950) so vectorized NumPy is ~1ms!
        diff = a_pts[:, None, :] - n_arr[None, :, :]  # (A, N, 3)
        dist2 = np.sum(diff * diff, axis=2)  # (A, N)
        nearest_n = np.argmin(dist2, axis=1)
        nearest_d2 = dist2[np.arange(len(act_idx)), nearest_n]

        # Kill colonized auxins
        killed = nearest_d2 <= (kill_r * kill_r)
        if np.any(killed):
            active_aux[act_idx[killed]] = False

        # Accumulate normalized pull vectors on nodes within influence_r
        in_range = (~killed) & (nearest_d2 <= (influence_r * influence_r))
        if not np.any(in_range):
            break

        pulls: dict[int, list[np.ndarray]] = {}
        for ai_local in np.nonzero(in_range)[0]:
            ni = int(nearest_n[ai_local])
            # Don't sprout branches out of the lower trunk
            if nodes_dep[ni] == 0 and ni < trunk_steps - 2:
                continue
            v = diff[ai_local, ni]
            vl = float(np.linalg.norm(v))
            if vl > 1e-8:
                pulls.setdefault(ni, []).append(v / vl)

        if not pulls:
            break

        added_any = False
        for ni, vecs in pulls.items():
            if len(nodes_pos) >= max_nodes:
                break
            avg_d = np.sum(vecs, axis=0)
            # Mild upward phototropism + organic gnarl jitter
            avg_d += np.array([r.uniform(-gnarl, gnarl), 0.16 + r.uniform(-gnarl * 0.5, gnarl * 0.5), r.uniform(-gnarl, gnarl)], dtype=np.float64)
            dl = float(np.linalg.norm(avg_d))
            if dl < 1e-7:
                continue
            avg_d /= dl
            cand = nodes_pos[ni] + avg_d * step_len
            # Avoid duplicating an existing child in the same direction
            dup_dist = np.min(np.linalg.norm(n_arr - cand[None, :], axis=1))
            if dup_dist < step_len * 0.45:
                continue
            nodes_pos.append(cand)
            nodes_par.append(ni)
            nodes_dep.append(min(3, nodes_dep[ni] + (1 if len(vecs) > 2 else 0)))
            added_any = True

        if not added_any:
            break

    pos_np = np.asarray(nodes_pos, dtype=np.float32)
    par_np = np.asarray(nodes_par, dtype=np.int32)
    dep_np = np.asarray(nodes_dep, dtype=np.int32)
    radii = _apply_murrays_law(
        pos_np,
        par_np,
        tip_radius=max(0.012, trunk_radius_m * 0.08),
        trunk_radius=trunk_radius_m,
        root_flare=1.55,
    )
    return TreeSkeleton(positions=pos_np, parents=par_np, radii=radii, depth=dep_np, species="oak")


def build_weber_penn_pine_skeleton(
    *,
    height_m: float = 6.5,
    crown_radius_m: float = 1.9,
    trunk_radius_m: float = 0.20,
    whorl_tiers: int = 11,
    branches_per_whorl: int = 5,
    droop: float = 0.28,
    rng: PCG32 | None = None,
    seed: int = 42,
) -> TreeSkeleton:
    """Weber-Penn parametric conifer/pine skeleton with conical whorled boughs and twigs."""
    r = rng if rng is not None else PCG32.from_key(seed, "weber_pine")
    h = max(1.5, float(height_m))
    cr = max(0.5, float(crown_radius_m))
    tiers = max(5, min(20, int(whorl_tiers)))

    nodes_pos: list[np.ndarray] = [np.array([0.0, 0.0, 0.0], dtype=np.float64)]
    nodes_par: list[int] = [-1]
    nodes_dep: list[int] = [0]

    # Central leader trunk
    trunk_segs = tiers + 4
    trunk_ids = [0]
    cur = 0
    for si in range(1, trunk_segs + 1):
        t = si / float(trunk_segs)
        px = math.sin(t * 2.4) * h * 0.018 + r.uniform(-0.015, 0.015)
        pz = math.cos(t * 2.1) * h * 0.018 + r.uniform(-0.015, 0.015)
        nodes_pos.append(np.array([px, t * h, pz], dtype=np.float64))
        nodes_par.append(cur)
        nodes_dep.append(0)
        cur = len(nodes_pos) - 1
        trunk_ids.append(cur)

    # Whorled lateral boughs from ~22% height up to 94% height
    start_tier_y = 0.22
    for ti in range(tiers):
        frac = ti / float(max(1, tiers - 1))
        y_frac = start_tier_y + frac * (0.93 - start_tier_y)
        trunk_idx = trunk_ids[min(len(trunk_ids) - 1, max(1, int(round(y_frac * trunk_segs))))]
        base_p = nodes_pos[trunk_idx]

        # Conical silhouette envelope (widest near bottom tiers, tapered sharply toward apex)
        env = (1.0 - frac * 0.86) ** 0.85
        b_len = cr * env * r.uniform(0.90, 1.12)
        n_b = max(3, int(round(branches_per_whorl * (1.0 - frac * 0.35))))
        ang0 = ti * 2.39996 + r.uniform(-0.2, 0.2)  # golden-angle whorl stagger!

        for bi in range(n_b):
            ang = ang0 + (2.0 * math.pi * bi) / n_b + r.uniform(-0.18, 0.18)
            rad_dir = np.array([math.cos(ang), 0.0, math.sin(ang)], dtype=np.float64)
            side_dir = np.array([-math.sin(ang), 0.0, math.cos(ang)], dtype=np.float64)
            b_segs = 4 if b_len > 0.7 else 3
            prev_i = trunk_idx
            for s in range(1, b_segs + 1):
                st = s / float(b_segs)
                # Classic pine droop downward in middle, gentle upturn at tip!
                dy = -droop * b_len * math.sin(st * math.pi * 0.82) + (0.14 * b_len * (st ** 2.2)) + (frac * 0.22 * b_len * st)
                p_b = base_p + rad_dir * (b_len * st) + np.array([0.0, dy, 0.0]) + side_dir * r.uniform(-0.04, 0.04) * b_len
                nodes_pos.append(p_b)
                nodes_par.append(prev_i)
                nodes_dep.append(1)
                prev_i = len(nodes_pos) - 1

                # Secondary lateral twigs sprouting horizontally left & right along bough
                if s >= 1 and b_len > 0.45:
                    twig_len = b_len * (0.42 * (1.0 - st * 0.45))
                    for side in (-1.0, 1.0):
                        t_dir = rad_dir * 0.58 + side_dir * (side * 0.82) + np.array([0.0, 0.12, 0.0])
                        t_dir /= np.linalg.norm(t_dir)
                        p_t = p_b + t_dir * twig_len
                        nodes_pos.append(p_t)
                        nodes_par.append(prev_i)
                        nodes_dep.append(2)

    pos_np = np.asarray(nodes_pos, dtype=np.float32)
    par_np = np.asarray(nodes_par, dtype=np.int32)
    dep_np = np.asarray(nodes_dep, dtype=np.int32)
    radii = _apply_murrays_law(
        pos_np,
        par_np,
        tip_radius=max(0.010, trunk_radius_m * 0.07),
        trunk_radius=trunk_radius_m,
        root_flare=1.35,
    )
    return TreeSkeleton(positions=pos_np, parents=par_np, radii=radii, depth=dep_np, species="pine")


def skin_tree_skeleton(
    skeleton: TreeSkeleton,
    *,
    trunk_segments: int = 10,
    branch_segments: int = 6,
    leaf_cards_per_tip: int = 3,
    leaf_scale_m: float = 0.55,
    rng: PCG32 | None = None,
    seed: int = 42,
) -> tuple[EditableMesh, PointCloud]:
    """Skin a TreeSkeleton into a continuous arc-length UV bark EditableMesh + terminal leaf PointCloud."""
    r = rng if rng is not None else PCG32.from_key(seed, "skin_tree")
    n = skeleton.num_nodes
    if n < 2:
        return EditableMesh(positions=np.zeros((0, 3), dtype=np.float32), faces=[]), PointCloud(
            positions=np.zeros((0, 3), dtype=np.float32)
        )

    children: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        p = int(skeleton.parents[i])
        if p >= 0:
            children[p].append(i)

    # Decompose tree into maximal continuous chains following the thickest child at every fork
    chains: list[list[int]] = []
    visited_edge: set[tuple[int, int]] = set()

    def _trace_chain(start_parent: int, first_child: int) -> None:
        chain = [start_parent, first_child]
        visited_edge.add((start_parent, first_child))
        curr = first_child
        while children[curr]:
            # Pick thickest unvisited child to continue smoothly; queue others as side branches
            chs = sorted(children[curr], key=lambda c: float(skeleton.radii[c]), reverse=True)
            main_c = chs[0]
            for side_c in chs[1:]:
                if (curr, side_c) not in visited_edge:
                    _trace_chain(curr, side_c)
            if (curr, main_c) in visited_edge:
                break
            visited_edge.add((curr, main_c))
            chain.append(main_c)
            curr = main_c
        chains.append(chain)

    # Start from root (0)
    if children[0]:
        root_chs = sorted(children[0], key=lambda c: float(skeleton.radii[c]), reverse=True)
        for rc in root_chs:
            _trace_chain(0, rc)

    branch_meshes: list[EditableMesh] = []
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    leaf_pos: list[np.ndarray] = []
    leaf_nrm: list[np.ndarray] = []
    leaf_rot: list[np.ndarray] = []
    leaf_scl: list[np.ndarray] = []

    for ci, chain in enumerate(chains):
        if len(chain) < 2:
            continue
        pts = skeleton.positions[chain].astype(np.float64)
        rads = skeleton.radii[chain].astype(np.float64)
        is_trunk = (chain[0] == 0 and ci == 0)
        n_rad = max(5, int(trunk_segments if is_trunk else (branch_segments if rads[0] > 0.03 else 5)))

        # Embed side-branch base slightly inside parent branch so zero floating seams appear!
        if not is_trunk:
            d0 = pts[1] - pts[0]
            dl = float(np.linalg.norm(d0))
            if dl > 1e-6:
                pts[0] = pts[0] - (d0 / dl) * min(rads[0] * 0.65, dl * 0.35)

        tangents, normals, binormals = parallel_transport_frames(pts)
        arc = [0.0]
        for k in range(1, len(pts)):
            arc.append(arc[-1] + float(np.linalg.norm(pts[k] - pts[k - 1])))
        circumf = 2.0 * math.pi * max(float(np.mean(rads)), 0.015)

        m_pos: list[list[float]] = []
        rings: list[list[int]] = []
        for k in range(len(pts)):
            rk = max(float(rads[k]), 0.004)
            nrm = normals[k].astype(np.float64)
            bnm = binormals[k].astype(np.float64)
            ring: list[int] = []
            # Subtle root-buttress fluting near base of main trunk
            flute_amp = 0.16 * max(0.0, 1.0 - (arc[k] / max(arc[-1] * 0.22, 0.2))) if is_trunk else 0.0
            for s in range(n_rad):
                a = 2.0 * math.pi * (s / n_rad)
                r_mod = rk * (1.0 + flute_amp * math.cos(a * 5.0))
                p = pts[k] + (math.cos(a) * nrm + math.sin(a) * bnm) * r_mod
                ring.append(len(m_pos))
                m_pos.append(p.tolist())
            rings.append(ring)

        faces: list[list[int]] = []
        uvs: list[list[tuple[float, float]]] = []
        cids: list[int] = []
        seams: set[tuple[int, int]] = set()

        for k in range(len(pts) - 1):
            r0, r1 = rings[k], rings[k + 1]
            v0, v1 = arc[k], arc[k + 1]
            for s in range(n_rad):
                sn = (s + 1) % n_rad
                u0 = (s / n_rad) * circumf
                u1 = ((s + 1) / n_rad) * circumf
                faces.append([r0[s], r0[sn], r1[sn], r1[s]])
                uvs.append([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
                cids.append(0)
                if s == 0:
                    seams.add(edge_key(r0[s], r1[s]))

        # Tapered tip cap
        tip_id = len(m_pos)
        tip_p = pts[-1] + tangents[-1].astype(np.float64) * max(float(rads[-1]), 0.008)
        m_pos.append(tip_p.tolist())
        r_end = rings[-1]
        for s in range(n_rad):
            sn = (s + 1) % n_rad
            faces.append([r_end[s], r_end[sn], tip_id])
            uvs.append([(s / n_rad * circumf, arc[-1]), ((s + 1) / n_rad * circumf, arc[-1]), (0.5 * circumf, arc[-1] + 0.02)])
            cids.append(0)

        # Base cap (keeps each branch tube strictly closed & manifold!)
        base_id = len(m_pos)
        m_pos.append(pts[0].tolist())
        r_st = rings[0]
        for s in range(n_rad):
            sn = (s + 1) % n_rad
            faces.append([r_st[sn], r_st[s], base_id])
            uvs.append([(0.0, 0.0), (0.02, 0.0), (0.01, 0.02)])
            cids.append(1)

        bm = EditableMesh(
            positions=np.asarray(m_pos, dtype=np.float32),
            faces=faces,
            corner_uvs=uvs,
            seam_edges=seams,
            face_attrs={
                "chart_id": np.asarray(cids, dtype=np.int32),
                "lock_uv_rot": np.ones(len(faces), dtype=np.int32),
            },
        )
        bm.ensure_outward_winding()
        branch_meshes.append(bm)

    # Generate volumetric outward-oriented leaf card PointCloud on outer branches & terminal twigs
    if leaf_cards_per_tip > 0:
        tree_h = max(float(np.max(skeleton.positions[:, 1])), 1.0)
        canopy_center = np.mean(skeleton.positions[skeleton.positions[:, 1] > tree_h * 0.35], axis=0) if np.any(skeleton.positions[:, 1] > tree_h * 0.35) else np.array([0.0, tree_h * 0.65, 0.0])

        for ni in range(1, n):
            is_tip = len(children[ni]) == 0
            is_outer_twig = (skeleton.depth[ni] >= 1) and (float(skeleton.radii[ni]) <= float(skeleton.radii[0]) * 0.28)
            if not (is_tip or is_outer_twig):
                continue
            p_node = skeleton.positions[ni].astype(np.float32)
            p_par = skeleton.positions[int(skeleton.parents[ni])].astype(np.float32)
            b_dir = p_node - p_par
            bl = float(np.linalg.norm(b_dir))
            b_dir = b_dir / bl if bl > 1e-6 else up

            out_dir = p_node - canopy_center.astype(np.float32)
            ol = float(np.linalg.norm(out_dir))
            out_dir = out_dir / ol if ol > 1e-5 else b_dir

            # More cards on terminal tips, fewer along sub-twigs
            k_cards = int(leaf_cards_per_tip) if is_tip else max(1, int(leaf_cards_per_tip) // 2)
            for ci in range(k_cards):
                jitter = np.array(
                    [r.uniform(-1.0, 1.0), r.uniform(-0.7, 0.85), r.uniform(-1.0, 1.0)],
                    dtype=np.float32,
                )
                offset = jitter * np.float32(leaf_scale_m * 0.42)
                pos_c = p_node + offset
                # Point card outward + slightly upward with random roll/yaw for lush organic canopy!
                aim = out_dir * np.float32(0.55) + b_dir * np.float32(0.35) + np.array([r.uniform(-0.5, 0.5), r.uniform(-0.2, 0.6), r.uniform(-0.5, 0.5)], dtype=np.float32)
                al = float(np.linalg.norm(aim))
                aim = aim / al if al > 1e-6 else up
                q1 = quat_from_two_vectors(up, aim)
                q2 = quat_from_axis_angle(up, r.uniform(0.0, 2.0 * math.pi))
                q = quat_mul(q1, q2)
                sc = float(leaf_scale_m) * r.uniform(0.76, 1.28)
                leaf_pos.append(pos_c)
                leaf_nrm.append(aim)
                leaf_rot.append(q)
                leaf_scl.append(np.array([sc, sc, sc], dtype=np.float32))

    trunk_mesh = EditableMesh.merge(branch_meshes) if branch_meshes else EditableMesh(
        positions=np.zeros((0, 3), dtype=np.float32), faces=[]
    )
    if leaf_pos:
        leaf_cloud = PointCloud(
            positions=np.stack(leaf_pos, axis=0).astype(np.float32),
            normals=np.stack(leaf_nrm, axis=0).astype(np.float32),
            rotations=np.stack(leaf_rot, axis=0).astype(np.float32),
            scales=np.stack(leaf_scl, axis=0).astype(np.float32),
        )
    else:
        leaf_cloud = PointCloud(positions=np.zeros((0, 3), dtype=np.float32))
    return trunk_mesh, leaf_cloud


def make_leaf_card_mesh(
    *,
    width: float = 1.0,
    height: float = 1.0,
    vanes: int = 3,
    bend_amount: float = 0.14,
) -> EditableMesh:
    """Create a 3D multi-vane arched botanical foliage sprig prototype with exact [0, 1]^2 UVs!

    Using 2 or 3 gently arched crossed vanes ensures lush foliage volume from every angle
    (never vanishes edge-on like a single flat quad!) while costing only 6-12 triangles total.
    """
    w = float(width) * 0.5
    h = float(height)
    b = float(bend_amount) * h
    k = max(1, min(4, int(vanes)))

    positions: list[list[float]] = []
    faces: list[list[int]] = []
    uvs: list[list[tuple[float, float]]] = []
    cids: list[int] = []

    for vi in range(k):
        ang = (math.pi * vi) / float(k)
        ca, sa = math.cos(ang), math.sin(ang)
        # Slightly tilt each vane outward so cluster looks cupped like a real twig spray
        tilt = 0.22 if k > 1 else 0.0
        base_idx = len(positions)
        # 2x2 arched quad strip (6 verts -> 2 quads)
        rows = [
            (0.0, 0.0, 0.0),
            (0.5, h * 0.5, b),
            (1.0, h, b * 0.25 + tilt * h * 0.35),
        ]
        for _v_uv, y, z_arch in rows:
            for x_local in (-w, w):
                # Rotate (x_local, z_arch) around Y by `ang`
                wx = x_local * ca - z_arch * sa
                wz = x_local * sa + z_arch * ca
                positions.append([wx, y, wz])

        # Lower quad & upper quad with full [0, 1]^2 botanical twig UVs
        # Verts: 0=(-w,0), 1=(+w,0), 2=(-w,0.5), 3=(+w,0.5), 4=(-w,1), 5=(+w,1)
        faces.append([base_idx + 0, base_idx + 1, base_idx + 3, base_idx + 2])
        uvs.append([(0.0, 0.0), (1.0, 0.0), (1.0, 0.5), (0.0, 0.5)])
        cids.append(0)

        faces.append([base_idx + 2, base_idx + 3, base_idx + 5, base_idx + 4])
        uvs.append([(0.0, 0.5), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0)])
        cids.append(0)

    return EditableMesh(
        positions=np.asarray(positions, dtype=np.float32),
        faces=faces,
        corner_uvs=uvs,
        face_attrs={"chart_id": np.asarray(cids, dtype=np.int32)},
    )
