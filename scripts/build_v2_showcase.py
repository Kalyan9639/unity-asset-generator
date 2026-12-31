"""Build AssetForge v2.0 General-Asset Showcase + Re-Run All 5 Stress Tests with Benchmarks."""

from __future__ import annotations

import json
import time
from pathlib import Path

from assetforge.core.graph import AssetGraph, EdgeSpec, MaterialOverride, NodeSpec
from assetforge.core.types import ColliderMode
from assetforge.library.catalog import compile_spec_dict
from assetforge.pipeline import bootstrap_engine, run_build

bootstrap_engine()

OUT_ROOT = Path("showcase_v2")
OUT_ROOT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    jobs: list[tuple[str, AssetGraph]] = [
        # 1. Procedural Oak Tree (Space Colonization + Murray's Law + Instanced MASK Leaf Cards)
        (
            "oak_tree",
            compile_spec_dict(
                {
                    "prop": "tree",
                    "name": "oak_tree",
                    "species": "oak",
                    "height_m": 5.8,
                    "crown_radius_m": 2.4,
                    "trunk_radius_m": 0.25,
                    "leaf_cards_per_tip": 3,
                    "leaf_scale_m": 0.72,
                    "texture_size": 1024,
                    "seed": 42,
                }
            ),
        ),
        # 2. Procedural Pine Tree (Weber-Penn Conifer + Instanced MASK Leaf Cards)
        (
            "pine_tree",
            compile_spec_dict(
                {
                    "prop": "tree",
                    "name": "pine_tree",
                    "species": "pine",
                    "height_m": 6.8,
                    "crown_radius_m": 1.9,
                    "trunk_radius_m": 0.21,
                    "leaf_cards_per_tip": 3,
                    "leaf_scale_m": 0.56,
                    "texture_size": 1024,
                    "seed": 77,
                }
            ),
        ),
        # 3. Eroded Multi-Biome Alpine Terrain (Hydraulic + Thermal Erosion + Snapped Boulders + TRIMESH Collider + 16-bit Heightmap/Splat)
        (
            "alpine_terrain",
            compile_spec_dict(
                {
                    "prop": "terrain",
                    "name": "alpine_terrain",
                    "archetype": "alpine",
                    "size_m": 24.0,
                    "max_height_m": 6.5,
                    "resolution": 129,
                    "hydraulic_droplets": 28000,
                    "thermal_iterations": 35,
                    "boulder_count": 22,
                    "texture_size": 1024,
                    "seed": 42,
                }
            ).model_copy(update={"lod_levels": [1.0, 0.5, 0.25]}),
        ),
        # 4. Multi-Material Crystal Lantern (Forged Iron + KHR_materials_transmission Glass + KHR_materials_emissive_strength Crystal)
        (
            "crystal_lantern",
            compile_spec_dict(
                {
                    "prop": "lantern",
                    "name": "crystal_lantern",
                    "texture_size": 1024,
                    "emissive_strength": 4.5,
                    "seed": 42,
                }
            ),
        ),
        # 5. CGA Procedural 2-Story Brick & Stone Cottage (Carved Windows + Glass + Mullions + Gable Roof + Chimney)
        (
            "stone_cottage",
            compile_spec_dict(
                {
                    "prop": "building",
                    "name": "stone_cottage",
                    "floors": 2,
                    "width_m": 5.6,
                    "depth_m": 4.4,
                    "bays_x": 3,
                    "bays_z": 2,
                    "texture_size": 1024,
                    "seed": 42,
                }
            ),
        ),
        # 6. Hollow Carved Roman Archway (Re-test of Stress Test #3: ZERO UV self-clobbering!)
        (
            "roman_archway",
            AssetGraph(
                name="roman_archway",
                texture_size=1024,
                ao_rays=24,
                collider=ColliderMode.TRIMESH,
                nodes=[
                    NodeSpec(
                        id="arch",
                        type="arch.arch_opening",
                        params={"width_m": 2.4, "height_m": 2.6, "depth_m": 0.72, "opening_width_m": 1.15, "style": "roman", "keystone": True},
                    ),
                    NodeSpec(id="p_arch", type="scene.part", params={"name": "archway", "material": "stone", "smooth_angle_deg": 32.0}),
                    NodeSpec(id="out", type="scene.output", params={"collider": "trimesh"}),
                ],
                edges=[
                    EdgeSpec(**{"from": "arch:mesh", "to": "p_arch:mesh"}),
                    EdgeSpec(**{"from": "p_arch:part", "to": "out:parts"}),
                ],
            ),
        ),
        # 7. Stepped Concave L-Block Bevel + Boolean + Custom Shader (Re-test of Stress Test #3 Bevel->Boolean!)
        (
            "stepped_csg_block",
            AssetGraph(
                name="stepped_csg_block",
                texture_size=1024,
                ao_rays=24,
                collider=ColliderMode.TRIMESH,
                nodes=[
                    NodeSpec(id="base", type="prim.box", params={"size": [1.2, 0.55, 1.0], "base_at_zero": True}),
                    NodeSpec(id="cut", type="topo.loop_cut", params={"axis": "x", "position": 0.0}),
                    NodeSpec(
                        id="step",
                        type="topo.extrude",
                        params={
                            "distance": 0.55,
                            "field": {
                                "type": "math",
                                "op": "mul",
                                "a": {"type": "compare", "source": {"type": "normal", "axis": "y"}, "op": "gt", "threshold": 0.8},
                                "b": {"type": "compare", "source": {"type": "position", "axis": "x"}, "op": "lt", "threshold": 0.0},
                            },
                        },
                    ),
                    NodeSpec(id="bev", type="topo.bevel", params={"width": 0.045, "segments": 2, "angle_min_deg": 40.0}),
                    NodeSpec(id="cyl", type="prim.cylinder", params={"radius": 0.16, "height": 1.6, "segments": 24}),
                    NodeSpec(id="cyl_r", type="xform.trs", params={"rotate_deg": [90.0, 0.0, 0.0], "translate": [0.28, 0.27, 0.0]}),
                    NodeSpec(id="carved", type="boolean.op", params={"op": "difference"}),
                    NodeSpec(id="p", type="scene.part", params={"name": "machined_block", "material": "gold_metal", "smooth_angle_deg": 35.0}),
                    NodeSpec(id="out", type="scene.output", params={"collider": "trimesh"}),
                ],
                edges=[
                    EdgeSpec(**{"from": "base:mesh", "to": "cut:mesh"}),
                    EdgeSpec(**{"from": "cut:mesh", "to": "step:mesh"}),
                    EdgeSpec(**{"from": "step:mesh", "to": "bev:mesh"}),
                    EdgeSpec(**{"from": "cyl:mesh", "to": "cyl_r:mesh"}),
                    EdgeSpec(**{"from": "bev:mesh", "to": "carved:a"}),
                    EdgeSpec(**{"from": "cyl_r:mesh", "to": "carved:b"}),
                    EdgeSpec(**{"from": "carved:mesh", "to": "p:mesh"}),
                    EdgeSpec(**{"from": "p:part", "to": "out:parts"}),
                ],
            ),
        ),
    ]

    import sys

    selected = set(sys.argv[1:])
    bench_path = OUT_ROOT / "v2_benchmarks.json"
    report: dict[str, dict] = {}
    if selected and bench_path.exists():
        report = json.loads(bench_path.read_text(encoding="utf-8"))

    for name, ag in jobs:
        if selected and name not in selected:
            continue
        t0 = time.perf_counter()
        res = run_build(
            ag,
            OUT_ROOT / name,
            formats=("glb",),
            preview=True,
            sheet=True,
            web_viewer=True,
        )
        dt = time.perf_counter() - t0
        s = res.summary_dict()
        s["wall_s"] = round(dt, 2)
        s["glb_kb"] = round(Path(res.files["glb"]).stat().st_size / 1024.0, 1) if "glb" in res.files else 0.0
        report[name] = s
        print(
            f"[{'OK' if res.validation.ok else 'FAIL'}] {name:18s} | "
            f"tris={res.scene.total_triangles:6d} (inst={res.scene.instanced_triangles:6d}) | "
            f"glb={s['glb_kb']:6.1f} KB | surf={res.timings_ms.get('surface_bake_ms', 0):6.0f}ms | "
            f"mat={res.timings_ms.get('material_ms', 0):6.0f}ms | total={dt:5.2f}s | "
            f"uv_ov={res.scene.uv_pixel_overlaps}"
        )

    bench_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
