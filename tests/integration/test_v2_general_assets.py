"""Integration tests for AssetForge v2.0 General Assets:
- Procedural Oak & Pine Trees (Space Colonization / Weber-Penn + Murray's Law + EXT_mesh_gpu_instancing leaf cards)
- Hydraulic & Thermal Eroded Multi-Biome Terrain (flow_map + snapped boulders + 16-bit heightmap + splatmap + TRIMESH collider + solid-skirt cave CSG)
- Multi-Material Lantern (forged metal + KHR_materials_transmission glass + KHR_materials_emissive_strength crystal)
- CGA 2-Story Procedural Building (carved window alcoves + glass + mullions + gable roof)
- Hollow Roman Archway & Spiral Stairs (zero UV self-overlap!)
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import trimesh

from assetforge.core.graph import AssetGraph, EdgeSpec, MaterialOverride, NodeSpec
from assetforge.core.registry import registry
from assetforge.core.types import ColliderMode, mat4_rotate_x, mat4_translate
from assetforge.geometry.boolean_ops import boolean_op
from assetforge.geometry.primitives import make_cylinder
from assetforge.geometry.terrain import apply_hydraulic_erosion, generate_heightfield, heightfield_to_mesh
from assetforge.library.catalog import compile_spec_dict
from assetforge.pipeline import bootstrap_engine, run_build

bootstrap_engine()


def _parse_glb_json(path: Path) -> dict:
    raw = path.read_bytes()
    jlen = struct.unpack_from("<I", raw, 12)[0]
    return json.loads(raw[20 : 20 + jlen].decode("utf-8"))


def test_registry_has_12_catalog_props_and_18_materials() -> None:
    assert len(registry.catalog) == 12
    for expected in ("tree", "terrain", "lantern", "building"):
        assert expected in registry.catalog
    assert len(registry.materials) >= 18
    assert len(registry.nodes) >= 75


@pytest.mark.parametrize("species", ["oak", "pine", "dead_gnarled"])
def test_procedural_tree_species_end_to_end(species: str, tmp_path: Path) -> None:
    ag = compile_spec_dict(
        {"prop": "tree", "name": f"test_{species}", "species": species, "texture_size": 256, "seed": 42}
    )
    res = run_build(ag, tmp_path / species, formats=("glb",), preview=True, sheet=False, web_viewer=True)
    assert res.validation.ok, f"{species} failed validation: {res.validation.issues}"
    glb_p = Path(res.files["glb"])
    gltf = _parse_glb_json(glb_p)
    assert glb_p.stat().st_size > 10_000

    if species != "dead_gnarled":
        assert "EXT_mesh_gpu_instancing" in gltf.get("extensionsUsed", [])
        assert any(m.get("alphaMode") == "MASK" and m.get("doubleSided") for m in gltf["materials"])
        assert len(res.scene.instances) == 1
        assert res.scene.instances[0].count >= 50
    else:
        assert len(res.scene.instances) == 0


def test_eroded_terrain_with_snapped_boulders_heightmap_trimesh_and_cave_csg(tmp_path: Path) -> None:
    ag = compile_spec_dict(
        {
            "prop": "terrain",
            "name": "test_alpine",
            "archetype": "alpine",
            "size_m": 16.0,
            "resolution": 65,
            "hydraulic_droplets": 8000,
            "thermal_iterations": 15,
            "boulder_count": 10,
            "texture_size": 256,
            "seed": 19,
        }
    )
    res = run_build(ag, tmp_path / "alpine", formats=("glb",), preview=True, sheet=False, web_viewer=True)
    assert res.validation.ok, f"Terrain failed: {res.validation.issues}"
    assert res.scene.colliders[0].kind == "trimesh"
    assert Path(res.files["heightmap_16bit_png"]).exists()
    assert Path(res.files["splat_map_png"]).exists()
    assert res.scene.metadata.get("flow_map") is not None
    assert float(np.max(res.scene.metadata["flow_map"])) > 0.2

    # Verify solid-skirt terrain supports real watertight CSG cave/tunnel boolean subtraction!
    hf = apply_hydraulic_erosion(generate_heightfield(size_x_m=10.0, size_z_m=10.0, resolution=33, max_height_m=3.0, seed=5), droplets=2000)
    solid_terr = heightfield_to_mesh(hf, solid_skirt=True, skirt_depth_m=1.5)
    assert solid_terr.is_watertight_manifold()
    cave_cyl = make_cylinder(radius=0.6, height=12.0, segments=16).transformed(
        mat4_translate(0.0, 0.3, 0.0) @ mat4_rotate_x(np.pi * 0.5)
    )
    carved = boolean_op(solid_terr, cave_cyl, op="difference")
    assert carved.is_watertight_manifold()


def test_lantern_and_cga_building_and_archway_end_to_end(tmp_path: Path) -> None:
    # 1. Crystal Lantern (3 render classes: opaque metal + BLEND transmissive glass + emissive crystal)
    ag_l = compile_spec_dict({"prop": "lantern", "texture_size": 256})
    res_l = run_build(ag_l, tmp_path / "lantern", formats=("glb",), preview=True, sheet=False, web_viewer=True)
    assert res_l.validation.ok
    gltf_l = _parse_glb_json(Path(res_l.files["glb"]))
    assert len(gltf_l["materials"]) == 3
    assert "KHR_materials_transmission" in gltf_l.get("extensionsUsed", [])
    assert "KHR_materials_emissive_strength" in gltf_l.get("extensionsUsed", [])
    assert len(trimesh.load(res_l.files["glb"], force="scene").geometry) >= 8

    # 2. CGA 2-story Building
    ag_b = compile_spec_dict({"prop": "building", "floors": 2, "texture_size": 256})
    res_b = run_build(ag_b, tmp_path / "building", formats=("glb",), preview=True, sheet=False, web_viewer=True)
    assert res_b.validation.ok, f"Building failed: {res_b.validation.issues}"
    gltf_b = _parse_glb_json(Path(res_b.files["glb"]))
    assert len(gltf_b["materials"]) >= 2  # Opaque architecture + transmissive window glass!
    assert res_b.scene.uv_pixel_overlaps <= 128

    # 3. Carved Roman Archway + Spiral Stairs DAG
    ag_a = AssetGraph(
        name="arch_and_stairs",
        texture_size=256,
        ao_rays=8,
        collider=ColliderMode.TRIMESH,
        nodes=[
            NodeSpec(id="arch", type="arch.arch_opening", params={"style": "roman", "keystone": True}),
            NodeSpec(id="stairs", type="arch.stairs", params={"style": "spiral", "step_count": 10, "handrail": True}),
            NodeSpec(id="p_arch", type="scene.part", params={"name": "archway", "material": "stone"}),
            NodeSpec(id="p_st", type="scene.part", params={"name": "stairs", "material": "aged_wood", "translate": [2.2, 0.0, 0.0]}),
            NodeSpec(id="out", type="scene.output", params={"collider": "trimesh"}),
        ],
        edges=[
            EdgeSpec(**{"from": "arch:mesh", "to": "p_arch:mesh"}),
            EdgeSpec(**{"from": "stairs:mesh", "to": "p_st:mesh"}),
            EdgeSpec(**{"from": "p_arch:part", "to": "out:parts"}),
            EdgeSpec(**{"from": "p_st:part", "to": "out:parts"}),
        ],
    )
    res_a = run_build(ag_a, tmp_path / "arch", formats=("glb",), preview=True, web_viewer=False)
    assert res_a.validation.ok, f"Archway failed: {res_a.validation.issues}"
    assert res_a.scene.uv_pixel_overlaps == 0
