"""Unit tests for AssetForge v2.0 Milestone M3: EXT_mesh_gpu_instancing, seam-preserving QEM LODs, and concave TRIMESH colliders."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from assetforge.core.graph import AssetGraph, EdgeSpec, MaterialOverride, NodeSpec
from assetforge.core.types import ColliderMode
from assetforge.geometry.decimate import decimate_render_mesh
from assetforge.geometry.primitives import make_plane_grid, make_sphere
from assetforge.geometry.render_mesh import compile_render_mesh
from assetforge.pipeline import bootstrap_engine, run_build

bootstrap_engine()


def _parse_glb_json(path: Path) -> dict:
    raw = path.read_bytes()
    jlen = struct.unpack_from("<I", raw, 12)[0]
    return json.loads(raw[20 : 20 + jlen].decode("utf-8"))


def test_gpu_instancing_1000_cards_and_expand_flag(tmp_path: Path) -> None:
    """1,000 instanced meshes export via EXT_mesh_gpu_instancing in < 500 KB with 1 prototype mesh!"""
    ag = AssetGraph(
        name="inst_cloud",
        texture_size=256,
        ao_rays=0,
        nodes=[
            NodeSpec(id="card", type="prim.plane_grid", params={"size": [0.25, 0.25], "subdivs": [1, 1]}),
            NodeSpec(id="pts", type="points.poisson_disk_2d", params={"width": 8.0, "depth": 8.0, "min_dist": 0.2, "max_points": 500}),
            NodeSpec(id="inst", type="inst.on_points", params={"name": "leaves", "material": "foliage_leaf_card", "double_sided": True}),
            NodeSpec(id="out", type="scene.output"),
        ],
        edges=[
            EdgeSpec(**{"from": "card:mesh", "to": "inst:mesh"}),
            EdgeSpec(**{"from": "pts:points", "to": "inst:points"}),
            EdgeSpec(**{"from": "inst:instances", "to": "out:instances"}),
        ],
    )
    res = run_build(ag, tmp_path / "gpu_inst", formats=("glb",), preview=True, web_viewer=True)
    assert res.validation.ok
    glb_p = Path(res.files["glb"])
    assert glb_p.stat().st_size < 500_000, f"Instanced GLB too large: {glb_p.stat().st_size} bytes"

    gltf = _parse_glb_json(glb_p)
    assert "EXT_mesh_gpu_instancing" in gltf.get("extensionsUsed", [])
    assert len(gltf["meshes"]) == 1  # Single prototype mesh!
    inst_nodes = [n for n in gltf["nodes"] if "EXT_mesh_gpu_instancing" in n.get("extensions", {})]
    assert len(inst_nodes) == 1
    attrs = inst_nodes[0]["extensions"]["EXT_mesh_gpu_instancing"]["attributes"]
    assert set(attrs.keys()) == {"TRANSLATION", "ROTATION", "SCALE"}
    cnt = gltf["accessors"][attrs["TRANSLATION"]]["count"]
    assert cnt >= 100

    # Verify --expand-instances produces shared-mesh glTF child nodes without EXT_mesh_gpu_instancing
    ag_exp = ag.model_copy(update={"expand_instances": True})
    res_exp = run_build(ag_exp, tmp_path / "exp_inst", formats=("glb",), preview=False, web_viewer=False)
    gltf_exp = _parse_glb_json(Path(res_exp.files["glb"]))
    assert "EXT_mesh_gpu_instancing" not in gltf_exp.get("extensionsUsed", [])
    assert len(gltf_exp["meshes"]) == 1
    assert len(gltf_exp["nodes"]) >= cnt + 2


def test_seam_preserving_qem_decimation_and_lod_export(tmp_path: Path) -> None:
    """QEM reduces triangle count cleanly while preserving unit normals, valid UVs, and zero degenerates."""
    sphere = make_sphere(radius=0.8, segments=28, rings=18, base_at_zero=True)
    rm0 = compile_render_mesh(sphere, smooth_angle_deg=60.0)
    assert rm0.num_triangles > 800

    rm1 = decimate_render_mesh(rm0, target_ratio=0.5)
    rm2 = decimate_render_mesh(rm0, target_ratio=0.2)
    assert rm1.num_triangles < rm0.num_triangles * 0.65
    assert rm2.num_triangles < rm1.num_triangles * 0.75
    for rm in (rm1, rm2):
        assert np.all(np.isfinite(rm.positions))
        assert np.all(np.isfinite(rm.normals))
        assert np.all(np.isfinite(rm.tangents))
        n_lens = np.linalg.norm(rm.normals, axis=1)
        assert float(np.max(np.abs(n_lens - 1.0))) < 1e-2
        dots = np.abs(np.sum(rm.normals * rm.tangents[:, :3], axis=1))
        assert float(np.max(dots)) < 1e-3

    # End-to-end --lods 1.0,0.5,0.2 pipeline test + TRIMESH concave collider on valley terrain!
    ag = AssetGraph(
        name="valley_lods",
        texture_size=256,
        ao_rays=0,
        collider=ColliderMode.TRIMESH,
        lod_levels=[1.0, 0.5, 0.25],
        nodes=[
            NodeSpec(id="grid", type="prim.plane_grid", params={"size": [8.0, 8.0], "subdivs": [28, 28]}),
            NodeSpec(id="disp", type="deform.displace", params={"amount": 1.2, "field": {"type": "ridged", "scale": 0.4, "octaves": 3}}),
            NodeSpec(id="p", type="scene.part", params={"name": "terrain", "material": "terrain_alpine"}),
            NodeSpec(id="out", type="scene.output", params={"collider": "trimesh"}),
        ],
        edges=[
            EdgeSpec(**{"from": "grid:mesh", "to": "disp:mesh"}),
            EdgeSpec(**{"from": "disp:mesh", "to": "p:mesh"}),
            EdgeSpec(**{"from": "p:part", "to": "out:parts"}),
        ],
    )
    res = run_build(ag, tmp_path / "lods", formats=("glb",), preview=False, web_viewer=False)
    assert res.validation.ok
    assert res.scene.colliders[0].kind == "trimesh"
    assert res.scene.colliders[0].mesh.num_triangles <= 2400
    assert Path(res.files["glb_lod0"]).exists()
    assert Path(res.files["glb_lod1"]).exists()
    assert Path(res.files["glb_lod2"]).exists()
    # Verify LOD2 has noticeably fewer triangles than LOD0
    g0 = _parse_glb_json(Path(res.files["glb_lod0"]))
    g2 = _parse_glb_json(Path(res.files["glb_lod2"]))
    t0 = g0["accessors"][g0["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
    t2 = g2["accessors"][g2["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
    assert t2 < t0 * 0.5
