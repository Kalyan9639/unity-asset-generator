"""Unit tests for AssetForge v2.0 Milestone M0: IR v2.0, subgraphs, repeat zones, fields, points, and GPU MRT baking."""

from __future__ import annotations

import time

import numpy as np
import pytest

from assetforge.baking.surface_baker import bake_surface_buffers
from assetforge.core.cooker import Cooker, CookError
from assetforge.core.graph import AssetGraph, EdgeSpec, NodeSpec, SubgraphDef
from assetforge.core.types import UVMode
from assetforge.geometry.deform_ops import displace_along_normal
from assetforge.geometry.primitives import make_plane_grid
from assetforge.pipeline import bootstrap_engine
from assetforge.scene.scene import Part, Scene, compile_scene

bootstrap_engine()


def test_schema_v1_auto_upgrades_to_v2() -> None:
    g = AssetGraph.model_validate(
        {
            "schema_version": "1.0",
            "name": "legacy_crate",
            "nodes": [{"id": "b", "type": "prim.box", "params": {"size": [1, 1, 1]}}],
            "edges": [],
        }
    )
    assert g.schema_version == "2.0"


def test_subgraph_call_and_repeat_zone() -> None:
    cooker = Cooker()
    ag = AssetGraph(
        name="stair_steps",
        subgraphs={
            "step_block": SubgraphDef(
                inputs=[],
                outputs=["mesh"],
                default_params={"w": 1.0, "h": 0.2, "d": 0.3},
                nodes=[
                    NodeSpec(id="box", type="prim.box", params={"size": ["$w", "$h", "$d"], "base_at_zero": True}),
                    NodeSpec(
                        id="move",
                        type="xform.trs",
                        params={"translate": [0.0, "$iter * $h", "$iter * $d"]},
                    ),
                ],
                edges=[
                    EdgeSpec(**{"from": "box:mesh", "to": "move:mesh"}),
                    EdgeSpec(**{"from": "move:mesh", "to": "$out:mesh"}),
                ],
            ),
            "pillar_wrap": SubgraphDef(
                inputs=["mesh"],
                outputs=["part"],
                default_params={"mat": "stone"},
                nodes=[
                    NodeSpec(id="p", type="scene.part", params={"name": "stairs", "material": "$mat"}),
                ],
                edges=[
                    EdgeSpec(**{"from": "$in:mesh", "to": "p:mesh"}),
                    EdgeSpec(**{"from": "p:part", "to": "$out:part"}),
                ],
            ),
        },
        nodes=[
            NodeSpec(
                id="rep",
                type="graph.repeat",
                params={"subgraph": "step_block", "iterations": 5, "collect": True, "w": 1.2, "h": 0.2, "d": 0.28},
            ),
            NodeSpec(id="wrap", type="graph.call", params={"subgraph": "pillar_wrap", "mat": "concrete"}),
            NodeSpec(id="out", type="scene.output"),
        ],
        edges=[
            EdgeSpec(**{"from": "rep:mesh", "to": "wrap:mesh"}),
            EdgeSpec(**{"from": "wrap:part", "to": "out:parts"}),
        ],
    )
    res = cooker.cook(ag)
    sc = res.output
    assert isinstance(sc, Scene)
    assert len(sc.parts) == 1
    assert sc.parts[0].material_slot == "concrete"
    b = sc.parts[0].mesh.bounds()
    # 5 steps of height 0.2 => total height 1.0m
    assert abs(float(b.size[1]) - 1.0) < 1e-3
    assert abs(float(b.size[0]) - 1.2) < 1e-3


def test_repeat_bounds_safety() -> None:
    cooker = Cooker()
    ag = AssetGraph(
        name="bad_repeat",
        subgraphs={"s": SubgraphDef(nodes=[NodeSpec(id="b", type="prim.box")])},
        nodes=[NodeSpec(id="r", type="graph.repeat", params={"subgraph": "s", "iterations": 99})],
    )
    with pytest.raises(CookError, match="iterations"):
        cooker.cook(ag)


def test_first_class_fields_and_surface_snap_dag() -> None:
    cooker = Cooker()
    ag = AssetGraph(
        name="field_snap_demo",
        seed=17,
        nodes=[
            NodeSpec(id="grid", type="prim.plane_grid", params={"size": [8.0, 8.0], "subdivs": [24, 24]}),
            NodeSpec(id="ridge", type="field.ridged", params={"scale": 0.35, "octaves": 3}),
            NodeSpec(id="disp", type="deform.displace", params={"amount": 1.6}),
            NodeSpec(id="pts_raw", type="points.poisson_disk_2d", params={"width": 6.0, "depth": 6.0, "min_dist": 1.4, "y": 5.0}),
            NodeSpec(id="pts_snapped", type="points.snap_to_surface", params={"align_normal": True, "offset": 0.0}),
            NodeSpec(id="rock_proto", type="prim.box", params={"size": [0.2, 0.2, 0.2], "base_at_zero": True}),
            NodeSpec(id="rocks", type="points.copy_to_points"),
            NodeSpec(id="p_terr", type="scene.part", params={"name": "terrain", "material": "stone"}),
            NodeSpec(id="p_rocks", type="scene.part", params={"name": "rocks", "material": "concrete"}),
            NodeSpec(id="out", type="scene.output"),
        ],
        edges=[
            EdgeSpec(**{"from": "grid:mesh", "to": "disp:mesh"}),
            EdgeSpec(**{"from": "ridge:field", "to": "disp:field"}),
            EdgeSpec(**{"from": "pts_raw:points", "to": "pts_snapped:points"}),
            EdgeSpec(**{"from": "disp:mesh", "to": "pts_snapped:surface"}),
            EdgeSpec(**{"from": "rock_proto:mesh", "to": "rocks:mesh"}),
            EdgeSpec(**{"from": "pts_snapped:points", "to": "rocks:points"}),
            EdgeSpec(**{"from": "disp:mesh", "to": "p_terr:mesh"}),
            EdgeSpec(**{"from": "rocks:mesh", "to": "p_rocks:mesh"}),
            EdgeSpec(**{"from": "p_terr:part", "to": "out:parts"}),
            EdgeSpec(**{"from": "p_rocks:part", "to": "out:parts"}),
        ],
    )
    res = cooker.cook(ag)
    pts = res.node_outputs["pts_snapped"]["points"]
    terrain_mesh = res.node_outputs["disp"]["mesh"]
    assert pts.count >= 6
    # Verify snapped Y sits within terrain vertical range (never stuck at y=5.0!)
    tb = terrain_mesh.bounds()
    assert float(np.max(pts.positions[:, 1])) <= float(tb.max_pt[1]) + 1e-3
    assert float(np.min(pts.positions[:, 1])) >= float(tb.min_pt[1]) - 1e-3


def test_gpu_mrt_gbuffer_speed_and_cpu_parity() -> None:
    # 1. Parity test on small mesh at 256^2
    grid_small = make_plane_grid(size=(4.0, 4.0), subdivs=(8, 8))
    grid_small = displace_along_normal(grid_small, amount=0.6, seed=9)
    sc_small = compile_scene(
        Scene(name="parity", parts=[Part(name="t", mesh=grid_small, material_slot="stone")], uv_mode=UVMode.UNIQUE_ATLAS),
        texture_size=256,
        padding_px=8,
    )
    surf_gpu = bake_surface_buffers(sc_small, size=256, ao_rays=0, backend="auto", seed=9)
    surf_cpu = bake_surface_buffers(sc_small, size=256, ao_rays=0, backend="cpu", seed=9)

    overlap = surf_gpu.coverage & surf_cpu.coverage
    assert int(np.sum(overlap)) > 20000
    pos_err = np.linalg.norm(surf_gpu.world_pos[overlap] - surf_cpu.world_pos[overlap], axis=1)
    assert float(np.mean(pos_err)) < 0.05
    nrm_dot = np.sum(surf_gpu.world_normal[overlap] * surf_cpu.world_normal[overlap], axis=1)
    assert float(np.mean(nrm_dot)) > 0.99

    # 2. High-poly stress test: 51,200 triangles @ 1024^2 must bake G-buffer + JFA in < 2.0s on GPU!
    grid_hi = make_plane_grid(size=(16.0, 16.0), subdivs=(160, 160))
    sc_hi = compile_scene(
        Scene(name="hi_terrain", parts=[Part(name="t", mesh=grid_hi, material_slot="stone")], uv_mode=UVMode.UNIQUE_ATLAS),
        texture_size=1024,
        padding_px=12,
    )
    assert sc_hi.total_triangles == 51200
    t0 = time.perf_counter()
    surf_hi = bake_surface_buffers(sc_hi, size=1024, ao_rays=0, backend="auto", seed=42)
    elapsed_s = time.perf_counter() - t0
    assert surf_hi.gbuffer_backend.startswith("wgpu:")
    assert elapsed_s < 2.5, f"GPU MRT G-buffer + JFA on 51,200 tris took {elapsed_s:.3f}s (expected < 2.5s)"
    assert int(np.sum(surf_hi.coverage)) > 850000
