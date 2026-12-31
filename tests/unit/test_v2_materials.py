"""Unit tests for AssetForge v2.0 Milestone M2: Compiled MaterialGraph WGSL ShaderGen, CPU parity, strict validation, and multi-material GLB."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import trimesh
from typer.testing import CliRunner

from assetforge.cli import app
from assetforge.compute.wgpu_context import get_wgpu_context
from assetforge.core.graph import AssetGraph, EdgeSpec, MaterialOverride, NodeSpec
from assetforge.core.types import UVMode
from assetforge.materials.graph import MaterialGraphError, compile_material_graph, evaluate_material_graph_cpu
from assetforge.materials.presets_v2 import GRAPH_PRESET_FACTORIES
from assetforge.materials.wgsl_codegen import evaluate_material_graph_wgpu
from assetforge.pipeline import bootstrap_engine, run_build

bootstrap_engine()


def _parse_glb_json(path: Path) -> dict:
    raw = path.read_bytes()
    jlen = struct.unpack_from("<I", raw, 12)[0]
    return json.loads(raw[20 : 20 + jlen].decode("utf-8"))


@pytest.mark.parametrize("preset_name", sorted(GRAPH_PRESET_FACTORIES.keys()))
def test_material_graph_wgsl_vs_cpu_parity(preset_name: str) -> None:
    """Every compiled MaterialGraph preset must run on Intel UHD WGSL and match CPU within MAE < 3/255."""
    factory, _desc, defaults = GRAPH_PRESET_FACTORIES[preset_name]
    ir = compile_material_graph(factory(defaults))

    rng = np.random.default_rng(123)
    n = 4096
    wpos = rng.uniform(-3.0, 3.0, size=(n, 3)).astype(np.float32)
    uv = rng.uniform(0.02, 0.98, size=(n, 2)).astype(np.float32)
    wnrm = rng.normal(size=(n, 3)).astype(np.float32)
    wnrm /= np.maximum(np.linalg.norm(wnrm, axis=1, keepdims=True), 1e-6)
    slp = np.clip(1.0 - np.clip(wnrm[:, 1], 0.0, 1.0), 0.0, 1.0).astype(np.float32)
    hgt = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    curv = rng.uniform(-1.0, 1.0, size=n).astype(np.float32)
    gao = rng.uniform(0.2, 1.0, size=n).astype(np.float32)
    pseed = rng.uniform(-1.0, 1.0, size=n).astype(np.float32)
    flow = rng.uniform(0.0, 1.0, size=n).astype(np.float32)

    cpu = evaluate_material_graph_cpu(
        ir,
        world_pos=wpos,
        uv=uv,
        world_normal=wnrm,
        slope=slp,
        height=hgt,
        curvature=curv,
        geo_ao=gao,
        part_seed=pseed,
        flow_map=flow,
        seed=42,
    )

    ctx = get_wgpu_context("auto")
    assert ctx is not None, "Expected wgpu adapter on test host"
    gpu = evaluate_material_graph_wgpu(
        ctx,
        ir,
        world_pos=wpos,
        uv=uv,
        world_normal=wnrm,
        slope=slp,
        height=hgt,
        curvature=curv,
        geo_ao=gao,
        part_seed=pseed,
        flow_map=flow,
        seed=42,
    )
    assert gpu.backend_used.startswith("wgpu:")

    mae_rgb = float(np.mean(np.abs(cpu.base_color - gpu.base_color)))
    mae_a = float(np.mean(np.abs(cpu.alpha - gpu.alpha)))
    mae_r = float(np.mean(np.abs(cpu.roughness - gpu.roughness)))
    mae_em = float(np.mean(np.abs(cpu.emissive - gpu.emissive)))
    assert mae_rgb < 3.0 / 255.0, f"{preset_name}: RGB MAE={mae_rgb:.5f}"
    assert mae_a < 3.0 / 255.0, f"{preset_name}: Alpha MAE={mae_a:.5f}"
    assert mae_r < 3.0 / 255.0, f"{preset_name}: Roughness MAE={mae_r:.5f}"
    assert mae_em < 3.0 / 255.0, f"{preset_name}: Emissive MAE={mae_em:.5f}"


def test_strict_material_rejection_exit_code_3(tmp_path: Path) -> None:
    """Unknown presets and invalid MaterialOverride.graph MUST fail strictly (never silent grey matte!)."""
    bad_graph = AssetGraph(
        name="bad_mat",
        texture_size=256,
        ao_rays=0,
        nodes=[
            NodeSpec(id="b", type="prim.box", params={"size": [1, 1, 1], "base_at_zero": True}),
            NodeSpec(id="p", type="scene.part", params={"name": "b", "material": "unobtanium_plasma"}),
            NodeSpec(id="out", type="scene.output"),
        ],
        edges=[
            EdgeSpec(**{"from": "b:mesh", "to": "p:mesh"}),
            EdgeSpec(**{"from": "p:part", "to": "out:parts"}),
        ],
    )
    with pytest.raises(MaterialGraphError, match="Unknown material preset"):
        run_build(bad_graph, tmp_path / "run1", preview=False, web_viewer=False)

    # Also verify CLI returns Exit Code 3 cleanly!
    gp = tmp_path / "bad.json"
    bad_graph.save(gp)
    runner = CliRunner()
    res = runner.invoke(app, ["build", "--graph", str(gp), "--out", str(tmp_path / "cli_out"), "--no-preview", "--no-web-viewer"])
    assert res.exit_code == 3, f"Expected exit 3, got {res.exit_code}: {res.output}"

    # Verify cycle in custom MaterialOverride.graph is also rejected
    with pytest.raises(MaterialGraphError, match="Cycle"):
        compile_material_graph(
            {
                "nodes": [
                    {"id": "a", "type": "math.op", "params": {"op": "add"}},
                    {"id": "b", "type": "math.op", "params": {"op": "add"}},
                    {"id": "out", "type": "output.principled"},
                ],
                "edges": [
                    {"from": "a:scalar", "to": "b:a"},
                    {"from": "b:scalar", "to": "a:a"},
                    {"from": "a:scalar", "to": "out:roughness"},
                ],
            }
        )


def test_multi_material_glb_glass_emissive_and_custom_graph(tmp_path: Path) -> None:
    """Build a multi-material glass + emissive crystal + custom-shader base asset and verify GLB structure & preview."""
    custom_shader = {
        "nodes": [
            {"id": "pos", "type": "input.world_pos"},
            {"id": "ck", "type": "pattern.checker", "params": {"scale": 6.0}},
            {"id": "col", "type": "color.mix", "params": {"a": "#242830", "b": "#d4a64a"}},
            {"id": "out", "type": "output.principled", "params": {"roughness": 0.25, "metallic": 0.9}},
        ],
        "edges": [
            {"from": "pos:vec3", "to": "ck:coord"},
            {"from": "ck:scalar", "to": "col:t"},
            {"from": "col:rgb", "to": "out:base_color"},
        ],
    }

    ag = AssetGraph(
        name="multi_mat_lantern",
        texture_size=256,
        ao_rays=8,
        nodes=[
            NodeSpec(id="base", type="prim.cylinder", params={"radius": 0.22, "height": 0.08, "base_at_zero": True}),
            NodeSpec(id="crystal", type="prim.sphere", params={"radius": 0.08, "base_at_zero": True}),
            NodeSpec(id="glass", type="prim.cylinder", params={"radius": 0.16, "height": 0.36, "base_at_zero": True}),
            NodeSpec(id="p_base", type="scene.part", params={"name": "base", "material": "custom_gold"}),
            NodeSpec(id="p_crys", type="scene.part", params={"name": "crystal", "material": "glowing_crystal", "translate": [0.0, 0.18, 0.0]}),
            NodeSpec(id="p_glass", type="scene.part", params={"name": "glass", "material": "clear_glass", "translate": [0.0, 0.08, 0.0]}),
            NodeSpec(id="out", type="scene.output"),
        ],
        edges=[
            EdgeSpec(**{"from": "base:mesh", "to": "p_base:mesh"}),
            EdgeSpec(**{"from": "crystal:mesh", "to": "p_crys:mesh"}),
            EdgeSpec(**{"from": "glass:mesh", "to": "p_glass:mesh"}),
            EdgeSpec(**{"from": "p_base:part", "to": "out:parts"}),
            EdgeSpec(**{"from": "p_crys:part", "to": "out:parts"}),
            EdgeSpec(**{"from": "p_glass:part", "to": "out:parts"}),
        ],
        materials={
            "custom_gold": MaterialOverride(preset="gold_metal", graph=custom_shader),
            "clear_glass": MaterialOverride(preset="clear_glass"),
            "glowing_crystal": MaterialOverride(preset="glowing_crystal", params={"emissive_strength": 4.0}),
        },
    )

    res = run_build(ag, tmp_path / "lantern", formats=("glb",), preview=True, sheet=False, web_viewer=True)
    assert res.validation.ok
    glb_p = Path(res.files["glb"])
    gltf = _parse_glb_json(glb_p)

    # Must export 3 distinct glTF materials (opaque custom_gold, transmissive clear_glass, emissive crystal)!
    assert len(gltf["materials"]) == 3
    exts = set(gltf.get("extensionsUsed", []))
    assert "KHR_materials_transmission" in exts
    assert "KHR_materials_ior" in exts
    assert "KHR_materials_emissive_strength" in exts

    alpha_modes = [m.get("alphaMode", "OPAQUE") for m in gltf["materials"]]
    assert "BLEND" in alpha_modes
    assert any("emissiveTexture" in m for m in gltf["materials"])

    # Independent trimesh roundtrip load check
    loaded = trimesh.load(str(glb_p))
    assert len(loaded.geometry) == 3


def test_world_tile_preserves_multiple_materials(tmp_path: Path) -> None:
    """In world_tile mode, EVERY distinct material slot must export as its own glTF material (not dropped!)."""
    ag = AssetGraph(
        name="multi_tile",
        uv_mode=UVMode.WORLD_TILE,
        texture_size=256,
        ao_rays=0,
        nodes=[
            NodeSpec(id="b1", type="prim.box", params={"size": [1.0, 1.0, 1.0], "base_at_zero": True}),
            NodeSpec(id="b2", type="prim.box", params={"size": [0.5, 0.5, 0.5], "base_at_zero": True}),
            NodeSpec(id="p1", type="scene.part", params={"name": "wall", "material": "brick_masonry"}),
            NodeSpec(id="p2", type="scene.part", params={"name": "trim", "material": "gold_metal", "translate": [0.0, 1.0, 0.0]}),
            NodeSpec(id="out", type="scene.output"),
        ],
        edges=[
            EdgeSpec(**{"from": "b1:mesh", "to": "p1:mesh"}),
            EdgeSpec(**{"from": "b2:mesh", "to": "p2:mesh"}),
            EdgeSpec(**{"from": "p1:part", "to": "out:parts"}),
            EdgeSpec(**{"from": "p2:part", "to": "out:parts"}),
        ],
    )
    res = run_build(ag, tmp_path / "tile", formats=("glb",), preview=False, web_viewer=False)
    assert res.validation.ok
    gltf = _parse_glb_json(Path(res.files["glb"]))
    assert len(gltf["materials"]) == 2
    mat_indices = {m["primitives"][0]["material"] for m in gltf["meshes"]}
    assert mat_indices == {0, 1}
