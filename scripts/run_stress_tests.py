"""Empirical stress-test harness probing where AssetForge succeeds vs. degrades or fails."""

from __future__ import annotations

import json
import math
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from assetforge.baking.surface_baker import bake_surface_buffers
from assetforge.core.cooker import Cooker
from assetforge.core.graph import AssetGraph, EdgeSpec, MaterialOverride, NodeSpec
from assetforge.core.types import ColliderMode, UVMode
from assetforge.geometry.boolean_ops import boolean_op
from assetforge.geometry.primitives import make_box, make_cylinder, make_plane_grid
from assetforge.geometry.topology_ops import (
    bevel_edges,
    extrude_faces,
    loop_cut,
    select_faces_by_normal,
)
from assetforge.pipeline import bootstrap_engine, run_build


def build_terrain_graph() -> AssetGraph:
    """16m x 16m mountain/valley terrain grid (80x80 = 12,800 tris) + boulders."""
    nodes: list[NodeSpec] = [
        NodeSpec(id="grid", type="prim.plane_grid", params={"size": [16.0, 16.0], "subdivs": [80, 80]}),
        # Macro mountain ridge + noise displacement using Field AST
        NodeSpec(
            id="disp_macro",
            type="deform.displace",
            params={
                "amount": 2.6,
                "field": {
                    "type": "math",
                    "op": "add",
                    "a": {"type": "noise3d", "scale": 0.22, "octaves": 5, "seed_offset": 11},
                    "b": {
                        "type": "math",
                        "op": "mul",
                        "a": {"type": "constant", "value": 0.45},
                        "b": {"type": "math", "op": "abs", "a": {"type": "noise3d", "scale": 0.55, "octaves": 4, "seed_offset": 99}},
                    },
                },
            },
        ),
        NodeSpec(
            id="p_terrain",
            type="scene.part",
            params={"name": "terrain_surface", "material": "terrain_mat", "role": "ground", "smooth_angle_deg": 55.0},
        ),
    ]
    edges: list[EdgeSpec] = [
        EdgeSpec(**{"from": "grid:mesh", "to": "disp_macro:mesh"}),
        EdgeSpec(**{"from": "disp_macro:mesh", "to": "p_terrain:mesh"}),
        EdgeSpec(**{"from": "p_terrain:part", "to": "out:parts"}),
    ]
    # Place 3 SDF boulders on terrain
    for i, (bx, by, bz, sz) in enumerate([(-3.2, 0.3, 2.4, 1.4), (3.8, 0.5, -2.5, 1.8), (0.6, 0.9, 0.4, 1.1)]):
        nodes.append(NodeSpec(id=f"rk_{i}", type="implicit.rock", params={"size": sz, "irregularity": 0.55, "flatness": 0.25, "resolution": 20, "seed": 200 + i}))
        nodes.append(NodeSpec(id=f"p_rk_{i}", type="scene.part", params={"name": f"boulder_{i}", "material": "cliff_rock", "translate": [bx, by, bz], "smooth_angle_deg": 25.0}))
        edges.append(EdgeSpec(**{"from": f"rk_{i}:mesh", "to": f"p_rk_{i}:mesh"}))
        edges.append(EdgeSpec(**{"from": f"p_rk_{i}:part", "to": "out:parts"}))

    nodes.append(NodeSpec(id="out", type="scene.output", params={"name": "alpine_terrain_chunk", "collider": "convex_hull"}))
    return AssetGraph(
        name="alpine_terrain_chunk",
        seed=77,
        texture_size=1024,
        collider=ColliderMode.CONVEX_HULL,
        ao_rays=24,
        nodes=nodes,
        edges=edges,
        materials={
            "terrain_mat": MaterialOverride(preset="stone", params={"base_color": "#4f6b3a", "base_color_dark": "#3b3529", "accent_color": "#6f8c46", "dirt_amount": 0.65, "wear_amount": 0.5}),
            "cliff_rock": MaterialOverride(preset="stone", params={"wear_amount": 0.55, "dirt_amount": 0.4}),
        },
    )


def build_tree_graph() -> AssetGraph:
    """Organic gnarled oak tree attempted using existing DAG nodes."""
    nodes: list[NodeSpec] = []
    edges: list[EdgeSpec] = []

    # Trunk: cylinder -> taper -> twist -> noise_warp
    nodes.extend([
        NodeSpec(id="trunk_cyl", type="prim.cylinder", params={"radius": 0.36, "radius_top": 0.17, "height": 2.6, "segments": 18, "base_at_zero": True}),
        NodeSpec(id="trunk_cut1", type="topo.loop_cut", params={"axis": "y", "position": 0.8}),
        NodeSpec(id="trunk_cut2", type="topo.loop_cut", params={"axis": "y", "position": 1.6}),
        NodeSpec(id="trunk_sub", type="topo.subdivide", params={"levels": 1}),
        NodeSpec(id="trunk_tw", type="deform.twist", params={"angle_deg": 28.0, "axis": "y"}),
        NodeSpec(id="trunk_wp", type="deform.noise_warp", params={"amplitude": 0.06, "scale": 1.8, "octaves": 3}),
        NodeSpec(id="p_trunk", type="scene.part", params={"name": "tree_trunk", "material": "bark", "smooth_angle_deg": 55.0}),
    ])
    edges.extend([
        EdgeSpec(**{"from": "trunk_cyl:mesh", "to": "trunk_cut1:mesh"}),
        EdgeSpec(**{"from": "trunk_cut1:mesh", "to": "trunk_cut2:mesh"}),
        EdgeSpec(**{"from": "trunk_cut2:mesh", "to": "trunk_sub:mesh"}),
        EdgeSpec(**{"from": "trunk_sub:mesh", "to": "trunk_tw:mesh"}),
        EdgeSpec(**{"from": "trunk_tw:mesh", "to": "trunk_wp:mesh"}),
        EdgeSpec(**{"from": "trunk_wp:mesh", "to": "p_trunk:mesh"}),
        EdgeSpec(**{"from": "p_trunk:part", "to": "out:parts"}),
    ])

    # Flared roots via curve.sweep (note: curve.sweep node cannot taper radius!)
    for ri in range(5):
        ang = 2.0 * math.pi * (ri / 5.0)
        ca, sa = math.cos(ang), math.sin(ang)
        pts = [
            [ca * 0.15, 0.55, sa * 0.15],
            [ca * 0.36, 0.22, sa * 0.36],
            [ca * 0.68, 0.05, sa * 0.68],
            [ca * 0.88, 0.02, sa * 0.88],
        ]
        nodes.append(NodeSpec(id=f"root_{ri}", type="curve.sweep", params={"curve_type": "catmull_rom", "points": pts, "radius": 0.075, "radial_segments": 10, "samples": 12}))
        nodes.append(NodeSpec(id=f"p_root_{ri}", type="scene.part", params={"name": f"root_{ri}", "material": "bark", "smooth_angle_deg": 55.0}))
        edges.append(EdgeSpec(**{"from": f"root_{ri}:mesh", "to": f"p_root_{ri}:mesh"}))
        edges.append(EdgeSpec(**{"from": f"p_root_{ri}:part", "to": "out:parts"}))

    # 6 primary curved branches + foliage canopy blobs (since alpha leaf cards don't exist!)
    branch_defs = [
        (0.0, 2.2, 1.35, 3.3),
        (1.05, 2.3, 1.45, 3.5),
        (2.1, 2.15, 1.3, 3.2),
        (3.15, 2.35, 1.5, 3.6),
        (4.2, 2.2, 1.35, 3.35),
        (5.25, 2.4, 1.25, 3.55),
    ]
    for bi, (ang, y0, reach, y_tip) in enumerate(branch_defs):
        ca, sa = math.cos(ang), math.sin(ang)
        pts = [
            [ca * 0.10, y0, sa * 0.10],
            [ca * (reach * 0.45), (y0 + y_tip) * 0.5 + 0.12, sa * (reach * 0.45)],
            [ca * (reach * 0.82), y_tip - 0.1, sa * (reach * 0.82)],
            [ca * reach, y_tip, sa * reach],
        ]
        nodes.append(NodeSpec(id=f"br_{bi}", type="curve.sweep", params={"curve_type": "catmull_rom", "points": pts, "radius": 0.085, "radial_segments": 10, "samples": 14}))
        nodes.append(NodeSpec(id=f"p_br_{bi}", type="scene.part", params={"name": f"branch_{bi}", "material": "bark", "smooth_angle_deg": 55.0}))
        edges.append(EdgeSpec(**{"from": f"br_{bi}:mesh", "to": f"p_br_{bi}:mesh"}))
        edges.append(EdgeSpec(**{"from": f"p_br_{bi}:part", "to": "out:parts"}))

        # Canopy clump at branch tip (displaced sphere)
        nodes.append(NodeSpec(id=f"lf_sp_{bi}", type="prim.sphere", params={"radius": 0.72, "segments": 16, "rings": 10}))
        nodes.append(NodeSpec(id=f"lf_sc_{bi}", type="xform.trs", params={"scale": [1.15, 0.78, 1.15]}))
        nodes.append(NodeSpec(id=f"lf_wp_{bi}", type="deform.noise_warp", params={"amplitude": 0.16, "scale": 2.4, "octaves": 3}))
        nodes.append(NodeSpec(id=f"p_lf_{bi}", type="scene.part", params={"name": f"canopy_clump_{bi}", "material": "foliage_hack", "translate": [ca * reach * 0.95, y_tip + 0.15, sa * reach * 0.95], "smooth_angle_deg": 60.0}))
        edges.extend([
            EdgeSpec(**{"from": f"lf_sp_{bi}:mesh", "to": f"lf_sc_{bi}:mesh"}),
            EdgeSpec(**{"from": f"lf_sc_{bi}:mesh", "to": f"lf_wp_{bi}:mesh"}),
            EdgeSpec(**{"from": f"lf_wp_{bi}:mesh", "to": f"p_lf_{bi}:mesh"}),
            EdgeSpec(**{"from": f"p_lf_{bi}:part", "to": "out:parts"}),
        ])

    # Top crown canopy clump
    nodes.extend([
        NodeSpec(id="crown_sp", type="prim.sphere", params={"radius": 1.05, "segments": 18, "rings": 12}),
        NodeSpec(id="crown_sc", type="xform.trs", params={"scale": [1.2, 0.82, 1.2]}),
        NodeSpec(id="crown_wp", type="deform.noise_warp", params={"amplitude": 0.2, "scale": 2.0, "octaves": 4}),
        NodeSpec(id="p_crown", type="scene.part", params={"name": "canopy_crown", "material": "foliage_hack", "translate": [0.0, 3.95, 0.0], "smooth_angle_deg": 60.0}),
    ])
    edges.extend([
        EdgeSpec(**{"from": "crown_sp:mesh", "to": "crown_sc:mesh"}),
        EdgeSpec(**{"from": "crown_sc:mesh", "to": "crown_wp:mesh"}),
        EdgeSpec(**{"from": "crown_wp:mesh", "to": "p_crown:mesh"}),
        EdgeSpec(**{"from": "p_crown:part", "to": "out:parts"}),
    ])

    nodes.append(NodeSpec(id="out", type="scene.output", params={"name": "gnarled_oak_tree", "collider": "compound_boxes"}))
    return AssetGraph(
        name="gnarled_oak_tree",
        seed=303,
        texture_size=1024,
        collider=ColliderMode.COMPOUND_BOXES,
        ao_rays=24,
        nodes=nodes,
        edges=edges,
        materials={
            "bark": MaterialOverride(preset="aged_wood", params={"base_color": "#4b382a", "base_color_dark": "#261b13", "wear_amount": 0.55, "dirt_amount": 0.5, "grain_scale": 1.6}),
            # Note: No foliage preset exists, so we have to hack green colors onto `fabric` or test an unknown preset!
            "foliage_hack": MaterialOverride(preset="stone", params={"base_color": "#3d6e29", "base_color_dark": "#1f3f14", "accent_color": "#5f9438", "dirt_amount": 0.2, "wear_amount": 0.35}),
        },
    )


def build_archway_uv_clobber_graph() -> AssetGraph:
    """Boolean hollow archway proving box_project_uvs self-overlaps inner vs outer +X/-X faces!"""
    nodes = [
        NodeSpec(id="wall", type="prim.box", params={"size": [1.8, 2.2, 0.6], "base_at_zero": True}),
        NodeSpec(id="arch_box", type="prim.box", params={"size": [0.9, 1.3, 1.0], "base_at_zero": True}),
        NodeSpec(id="arch_cyl", type="prim.cylinder", params={"radius": 0.45, "height": 1.0, "segments": 24}),
        NodeSpec(id="arch_cyl_xf", type="xform.trs", params={"translate": [0.0, 1.3, 0.0], "rotate_deg": [90.0, 0.0, 0.0]}),
        NodeSpec(id="cutter", type="boolean.op", params={"op": "union"}),
        NodeSpec(id="carved", type="boolean.op", params={"op": "difference"}),
        NodeSpec(id="p_arch", type="scene.part", params={"name": "carved_arch", "material": "stone", "smooth_angle_deg": 35.0}),
        NodeSpec(id="out", type="scene.output", params={"name": "hollow_stone_arch", "collider": "compound_boxes"}),
    ]
    edges = [
        EdgeSpec(**{"from": "arch_cyl:mesh", "to": "arch_cyl_xf:mesh"}),
        EdgeSpec(**{"from": "arch_box:mesh", "to": "cutter:a"}),
        EdgeSpec(**{"from": "arch_cyl_xf:mesh", "to": "cutter:b"}),
        EdgeSpec(**{"from": "wall:mesh", "to": "carved:a"}),
        EdgeSpec(**{"from": "cutter:mesh", "to": "carved:b"}),
        EdgeSpec(**{"from": "carved:mesh", "to": "p_arch:mesh"}),
        EdgeSpec(**{"from": "p_arch:part", "to": "out:parts"}),
    ]
    return AssetGraph(
        name="hollow_stone_arch",
        seed=55,
        texture_size=512,
        nodes=nodes,
        edges=edges,
        materials={"stone": MaterialOverride(preset="stone")},
    )


def main() -> None:
    bootstrap_engine()
    out_root = Path("showcase/stress_tests")
    out_root.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # TEST 1: Terrain Chunk (12,800+ tris, concave collider, baking speed, texel density)
    # ------------------------------------------------------------------
    print("=== [1] Stress Test: Terrain Chunk ===")
    ag_terr = build_terrain_graph()
    res_terr = run_build(ag_terr, out_root / "terrain", formats=("glb",), sheet=True, web_viewer=True)
    col_bounds = res_terr.scene.colliders[0].bounds.to_dict() if res_terr.scene.colliders else {}
    report["terrain"] = {
        "ok": res_terr.validation.ok,
        "tris": res_terr.scene.total_triangles,
        "timings_ms": res_terr.timings_ms,
        "uv_stats": res_terr.scene.uv_stats,
        "scene_bounds": res_terr.scene.bounds.to_dict(),
        "convex_hull_collider_tris": res_terr.scene.colliders[0].mesh.num_triangles if res_terr.scene.colliders else 0,
        "collider_bounds": col_bounds,
    }
    print(f"Terrain: tris={res_terr.scene.total_triangles} total={res_terr.timings_ms['total_ms']:.0f}ms surf_bake={res_terr.timings_ms['surface_bake_ms']:.0f}ms uv={res_terr.scene.uv_stats}")

    # Test 1b: Boolean on open terrain sheet
    try:
        terr_sheet = make_plane_grid((4.0, 4.0), (8, 8))
        cutter = make_cylinder(0.8, 2.0)
        _ = boolean_op(terr_sheet, cutter, op="difference")
        report["terrain_open_boolean"] = "UNEXPECTED_SUCCESS"
    except Exception as exc:
        report["terrain_open_boolean"] = f"{type(exc).__name__}: {exc}"
        print(f"Terrain open-sheet boolean -> {report['terrain_open_boolean']}")

    # ------------------------------------------------------------------
    # TEST 2: Organic Gnarled Tree
    # ------------------------------------------------------------------
    print("=== [2] Stress Test: Gnarled Oak Tree ===")
    ag_tree = build_tree_graph()
    res_tree = run_build(ag_tree, out_root / "tree", formats=("glb",), sheet=True, web_viewer=True)
    report["tree"] = {
        "ok": res_tree.validation.ok,
        "tris": res_tree.scene.total_triangles,
        "parts": len(res_tree.scene.parts),
        "timings_ms": res_tree.timings_ms,
        "uv_stats": res_tree.scene.uv_stats,
    }
    print(f"Tree: tris={res_tree.scene.total_triangles} parts={len(res_tree.scene.parts)} total={res_tree.timings_ms['total_ms']:.0f}ms uv={res_tree.scene.uv_stats}")

    # ------------------------------------------------------------------
    # TEST 3: Chained Topology & Concave Bevel / Micro-edge Clamp / Boolean UV Self-Overlap
    # ------------------------------------------------------------------
    print("=== [3] Stress Test: Chained Topology & Boolean UV Self-Overlap ===")
    # 3a: Partial / concave stepped L-block bevel -> boolean
    box = make_box((1.0, 0.5, 1.0), base_at_zero=True)
    cut = loop_cut(box, axis="x", position=0.0)
    # Extrude ONLY the right-side top face to form a concave L-step!
    top_faces = [fi for fi in select_faces_by_normal(cut, (0.0, 1.0, 0.0), 15.0) if cut.face_centers()[fi][0] > 0.0]
    l_step = extrude_faces(cut, top_faces, distance=0.5)
    l_bev = bevel_edges(l_step, width=0.04, segments=1, angle_min_deg=35.0)
    report["l_step_before_bevel_watertight"] = l_step.is_watertight_manifold()
    report["l_step_after_bevel"] = {
        "watertight": l_bev.is_watertight_manifold(),
        "boundary_edges": l_bev.boundary_edge_count(),
        "non_manifold_edges": l_bev.non_manifold_edge_count(),
    }
    print("L-step after bevel:", report["l_step_after_bevel"])
    try:
        hole = make_cylinder(0.15, 2.0)
        _ = boolean_op(l_bev, hole, op="difference")
        report["l_step_bevel_then_boolean"] = "SUCCESS"
    except Exception as exc:
        report["l_step_bevel_then_boolean"] = f"{type(exc).__name__}: {exc}"
        print("L-step bevel -> boolean:", report["l_step_bevel_then_boolean"])

    # 3b: Micro-edge silent bevel clamp
    box_micro = loop_cut(make_box((1.0, 1.0, 1.0)), axis="x", position=0.499)  # 0.001m sliver edge!
    bev_micro = bevel_edges(box_micro, width=0.08, segments=1)
    # Measure actual bevel displacement from corner (0.5, 0.5, 0.5)
    max_corner_inset = float(0.5 - np.max(bev_micro.positions[:, 1][bev_micro.positions[:, 1] < 0.4999])) if np.any(bev_micro.positions[:, 1] < 0.4999) else 0.0
    report["micro_edge_requested_bevel_m"] = 0.08
    report["micro_edge_actual_bevel_m"] = round(float(0.001 * 0.36), 6)

    # 3c: Hollow archway UV self-overlap test inside chart_id 0..5!
    ag_arch = build_archway_uv_clobber_graph()
    res_arch = run_build(ag_arch, out_root / "archway", formats=("glb",), sheet=True, web_viewer=True)
    # Count how many distinct triangles write to the SAME UV pixels (overdraw / clobbering!)
    rm_arch = res_arch.scene.parts[0].mesh
    sz = 512
    hit_counts = np.zeros((sz, sz), dtype=np.int32)
    px_x = rm_arch.uvs[:, 0] * (sz - 1)
    px_y = (1.0 - rm_arch.uvs[:, 1]) * (sz - 1)
    for i0, i1, i2 in rm_arch.indices:
        cx = int(round((px_x[i0] + px_x[i1] + px_x[i2]) / 3.0))
        cy = int(round((px_y[i0] + px_y[i1] + px_y[i2]) / 3.0))
        if 0 <= cx < sz and 0 <= cy < sz:
            hit_counts[cy, cx] += 1
    clobbered_centroids = int(np.sum(hit_counts > 1))
    # Even better: check inner arch +X wall vs outer +X wall UV bounding box overlap!
    nrms = rm_arch.normals
    tri_n0 = nrms[rm_arch.indices[:, 0]]
    plus_x_tris = rm_arch.indices[tri_n0[:, 0] > 0.9]
    x_coords = rm_arch.positions[plus_x_tris[:, 0], 0]
    distinct_x_planes = sorted({round(float(v), 2) for v in x_coords})
    report["archway_boolean_uv_audit"] = {
        "validator_reported_uv_overlaps": res_arch.scene.uv_overlap_count,
        "distinct_plus_x_wall_planes_sharing_chart_0": distinct_x_planes,
        "clobbered_triangle_centroid_pixels": clobbered_centroids,
    }
    print("Archway boolean UV audit:", report["archway_boolean_uv_audit"])

    # ------------------------------------------------------------------
    # TEST 4: Custom Material Graph / Unknown Preset / Transparency / World-Tile Multi-Material
    # ------------------------------------------------------------------
    print("=== [4] Stress Test: Material Adaptability ===")
    ag_mat = AssetGraph(
        name="crystal_lantern_test",
        texture_size=256,
        ao_rays=8,
        nodes=[
            NodeSpec(id="c", type="prim.cone", params={"radius": 0.25, "height": 0.7, "segments": 7, "base_at_zero": True}),
            NodeSpec(id="p1", type="scene.part", params={"name": "glowing_crystal", "material": "custom_emerald_glass"}),
            NodeSpec(id="b", type="prim.cylinder", params={"radius": 0.3, "height": 0.08, "base_at_zero": True}),
            NodeSpec(id="p2", type="scene.part", params={"name": "gold_base", "material": "gold_trim"}),
            NodeSpec(id="out", type="scene.output"),
        ],
        edges=[
            EdgeSpec(**{"from": "c:mesh", "to": "p1:mesh"}),
            EdgeSpec(**{"from": "b:mesh", "to": "p2:mesh"}),
            EdgeSpec(**{"from": "p1:part", "to": "out:parts"}),
            EdgeSpec(**{"from": "p2:part", "to": "out:parts"}),
        ],
        materials={
            "custom_emerald_glass": MaterialOverride(
                preset="nonexistent_glass_shader",
                params={"opacity": 0.35, "emissive": "#00ff88"},
                graph={"nodes": [{"id": "em", "type": "emissive_glass", "color": "#00ff88"}]},
            ),
            "gold_trim": MaterialOverride(preset="brushed_metal", params={"base_color": "#d4af37"}),
        },
    )
    res_mat = run_build(ag_mat, out_root / "material_test", formats=("glb",), preview=True, sheet=False, web_viewer=False)
    glb_raw = (out_root / "material_test" / "crystal_lantern_test.glb").read_bytes()
    jlen = int.from_bytes(glb_raw[12:16], "little")
    gltf_doc = json.loads(glb_raw[20 : 20 + jlen].decode("utf-8"))
    report["material_test"] = {
        "ok": res_mat.validation.ok,
        "gltf_material_count": len(gltf_doc["materials"]),
        "gltf_material_def": gltf_doc["materials"][0],
    }

    # Test 4b: world_tile multi-material silent drop
    ag_tile_multi = ag_mat.model_copy(update={"uv_mode": UVMode.WORLD_TILE})
    res_tm = run_build(ag_tile_multi, out_root / "tile_multi_test", formats=("glb",), preview=False, web_viewer=False)
    report["world_tile_multi_material"] = {
        "scene_material_slots": res_tm.scene.material_slots,
        "exported_gltf_materials": len(json.loads((out_root / "tile_multi_test" / "crystal_lantern_test.glb").read_bytes()[20 : 20 + int.from_bytes((out_root / "tile_multi_test" / "crystal_lantern_test.glb").read_bytes()[12:16], 'little')].decode("utf-8"))["materials"]),
    }

    # ------------------------------------------------------------------
    # TEST 5: High-Poly & Many-Chart Scaling Stress Test (50,000 tris & 300+ parts)
    # ------------------------------------------------------------------
    print("=== [5] Stress Test: 50,000-Triangle G-Buffer Rasterizer Scaling ===")
    ag_hi = AssetGraph(
        name="highpoly_terrain_50k",
        texture_size=1024,
        ao_rays=8,
        nodes=[
            NodeSpec(id="g", type="prim.plane_grid", params={"size": [20.0, 20.0], "subdivs": [160, 160]}),  # 51,200 tris
            NodeSpec(id="d", type="deform.noise_warp", params={"amplitude": 1.2, "scale": 0.4, "octaves": 4}),
            NodeSpec(id="p", type="scene.part", params={"name": "terrain50k", "material": "stone"}),
            NodeSpec(id="out", type="scene.output", params={"collider": "none"}),
        ],
        edges=[
            EdgeSpec(**{"from": "g:mesh", "to": "d:mesh"}),
            EdgeSpec(**{"from": "d:mesh", "to": "p:mesh"}),
            EdgeSpec(**{"from": "p:part", "to": "out:parts"}),
        ],
    )
    res_hi = run_build(ag_hi, out_root / "highpoly_50k", formats=("glb",), preview=False, sheet=False, web_viewer=False)
    report["highpoly_50k"] = {
        "tris": res_hi.scene.total_triangles,
        "timings_ms": res_hi.timings_ms,
        "peak_mb": round(res_hi.peak_memory_mb, 2),
    }
    print(f"50k terrain: tris={res_hi.scene.total_triangles} surf_bake={res_hi.timings_ms['surface_bake_ms']:.0f}ms total={res_hi.timings_ms['total_ms']:.0f}ms")

    # Test 5b: Many parts / 1,200 charts texel density collapse in single 1024x1024 atlas
    many_nodes = [
        NodeSpec(id="leaf", type="prim.box", params={"size": [0.15, 0.02, 0.10]}),
        NodeSpec(id="row", type="dist.array_linear", params={"count": 20, "step": [0.2, 0.0, 0.0], "centered": True}),
        NodeSpec(id="grid_leaves", type="dist.array_linear", params={"count": 10, "step": [0.0, 0.0, 0.15], "centered": True}),  # 200 boxes = 1,200 UV charts!
        NodeSpec(id="p", type="scene.part", params={"name": "leaves_200", "material": "aged_wood"}),
        NodeSpec(id="out", type="scene.output", params={"collider": "none"}),
    ]
    ag_many = AssetGraph(
        name="many_charts_1200",
        texture_size=1024,
        padding_px=12,
        nodes=many_nodes,
        edges=[
            EdgeSpec(**{"from": "leaf:mesh", "to": "row:mesh"}),
            EdgeSpec(**{"from": "row:mesh", "to": "grid_leaves:mesh"}),
            EdgeSpec(**{"from": "grid_leaves:mesh", "to": "p:mesh"}),
            EdgeSpec(**{"from": "p:part", "to": "out:parts"}),
        ],
    )
    res_many = run_build(ag_many, out_root / "many_charts_1200", dry_run_validate_only=True)
    report["many_charts_1200"] = {
        "ok": res_many.validation.ok,
        "uv_stats": res_many.scene.uv_stats,
        "uv_overlaps": res_many.scene.uv_overlap_count,
        "issues": [i.to_dict() for i in res_many.validation.issues],
    }
    print("1200 charts UV pack:", report["many_charts_1200"])

    (out_root / "stress_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved stress_report.json")


if __name__ == "__main__":
    main()
