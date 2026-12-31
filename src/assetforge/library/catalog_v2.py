"""AssetForge v2.0 General-Asset Catalog Builders: tree, terrain, lantern, building.

All 4 builders emit explicit, inspectable AssetGraph v2.0 JSON DAGs compatible with
`--spec`, `--dump-graph`, `--graph`, `--lods`, and `--expand-instances`.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from assetforge.core.graph import AssetGraph, EdgeSpec, MaterialOverride, NodeSpec
from assetforge.core.registry import CatalogDef, registry
from assetforge.core.types import ColliderMode


def _mat_map(slot_map: dict[str, str]) -> dict[str, MaterialOverride]:
    return {slot: MaterialOverride(preset=preset) for slot, preset in slot_map.items()}


# ==============================================================================
# 9. TREE (Space Colonization Oak / Weber-Penn Pine / Dead Gnarled)
# ==============================================================================
class TreeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prop: Literal["tree"] = "tree"
    name: str = "oak_tree"
    species: Literal["oak", "pine", "umbrella", "dead_gnarled"] = "oak"
    height_m: float = Field(5.5, ge=1.8, le=18.0)
    crown_radius_m: float = Field(2.2, ge=0.6, le=7.0)
    trunk_radius_m: float = Field(0.24, ge=0.06, le=0.9)
    leaf_cards_per_tip: int = Field(3, ge=0, le=8)
    leaf_scale_m: float = Field(0.68, ge=0.2, le=1.8)
    bark_material: str = "tree_bark"
    leaf_material: str = "foliage_leaf_card"
    texture_size: int = 1024
    collider: ColliderMode = ColliderMode.CONVEX_HULL
    seed: int = 42


def compile_tree(spec: TreeSpec) -> AssetGraph:
    nodes: list[NodeSpec] = [
        NodeSpec(
            id="tree_gen",
            type="veg.tree_generator",
            params={
                "species": spec.species,
                "height_m": spec.height_m,
                "crown_radius_m": spec.crown_radius_m,
                "trunk_radius_m": spec.trunk_radius_m,
                "leaf_cards_per_tip": 0 if spec.species == "dead_gnarled" else spec.leaf_cards_per_tip,
                "leaf_scale_m": spec.leaf_scale_m,
            },
        ),
        NodeSpec(
            id="p_bark",
            type="scene.part",
            params={"name": "trunk_and_branches", "material": "bark", "role": "bark", "smooth_angle_deg": 55.0},
        ),
        NodeSpec(id="out", type="scene.output", params={"name": spec.name, "collider": spec.collider.value}),
    ]
    edges: list[EdgeSpec] = [
        EdgeSpec(**{"from": "tree_gen:bark_mesh", "to": "p_bark:mesh"}),
        EdgeSpec(**{"from": "p_bark:part", "to": "out:parts"}),
    ]
    mats = {"bark": MaterialOverride(preset=spec.bark_material)}

    if spec.species != "dead_gnarled" and spec.leaf_cards_per_tip > 0:
        nodes.extend(
            [
                NodeSpec(id="leaf_proto", type="veg.leaf_card", params={"width": 1.0, "height": 1.0, "vanes": 3, "bend_amount": 0.14}),
                NodeSpec(
                    id="leaf_inst",
                    type="inst.on_points",
                    params={"name": "foliage_canopy", "material": "foliage", "role": "foliage", "double_sided": True},
                ),
            ]
        )
        edges.extend(
            [
                EdgeSpec(**{"from": "leaf_proto:mesh", "to": "leaf_inst:mesh"}),
                EdgeSpec(**{"from": "tree_gen:leaf_points", "to": "leaf_inst:points"}),
                EdgeSpec(**{"from": "leaf_inst:instances", "to": "out:instances"}),
            ]
        )
        leaf_params = (
            {"base_color": "#2f5c24", "base_color_dark": "#153014", "leaf_count": 11, "serration": 0.14}
            if spec.species == "pine"
            else {"base_color": "#4c8028", "base_color_dark": "#21471a", "leaf_count": 9, "serration": 0.08}
        )
        mats["foliage"] = MaterialOverride(preset=spec.leaf_material, params=leaf_params)

    return AssetGraph(
        name=spec.name,
        seed=spec.seed,
        texture_size=spec.texture_size,
        collider=spec.collider,
        ao_rays=16,
        nodes=nodes,
        edges=edges,
        materials=mats,
        metadata={"catalog_prop": "tree", "spec": spec.model_dump(mode="json")},
    )


# ==============================================================================
# 10. TERRAIN (Hydraulic + Thermal Eroded Multi-Biome Landscape + Snapped Rocks)
# ==============================================================================
class TerrainSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prop: Literal["terrain"] = "terrain"
    name: str = "alpine_terrain"
    archetype: Literal["alpine", "canyon", "island", "rolling_hills"] = "alpine"
    size_m: float = Field(24.0, ge=4.0, le=120.0)
    max_height_m: float = Field(6.2, ge=0.5, le=40.0)
    resolution: int = Field(113, ge=33, le=257)
    hydraulic_droplets: int = Field(24000, ge=0, le=100000)
    thermal_iterations: int = Field(30, ge=0, le=120)
    boulder_count: int = Field(18, ge=0, le=120)
    solid_skirt: bool = True
    terrain_material: str = "terrain_alpine"
    boulder_material: str = "stone"
    texture_size: int = 1024
    collider: ColliderMode = ColliderMode.TRIMESH
    seed: int = 42


def compile_terrain(spec: TerrainSpec) -> AssetGraph:
    nodes: list[NodeSpec] = [
        NodeSpec(
            id="hf_raw",
            type="terrain.heightfield",
            params={
                "size_x_m": spec.size_m,
                "size_z_m": spec.size_m,
                "resolution": spec.resolution,
                "max_height_m": spec.max_height_m,
                "archetype": spec.archetype,
                "seed": spec.seed,
            },
        ),
        NodeSpec(
            id="hf_hyd",
            type="terrain.hydraulic_erosion",
            params={"droplets": spec.hydraulic_droplets, "max_steps": 42, "seed": spec.seed},
        ),
        NodeSpec(
            id="hf_thm",
            type="terrain.thermal_erosion",
            params={"iterations": spec.thermal_iterations, "talus_angle_deg": 40.0, "rate": 0.32},
        ),
        NodeSpec(
            id="terr_mesh",
            type="terrain.to_mesh",
            params={"solid_skirt": spec.solid_skirt, "skirt_depth_m": max(1.0, spec.max_height_m * 0.22)},
        ),
        NodeSpec(
            id="p_terr",
            type="scene.part",
            params={"name": "terrain_surface", "material": "terrain", "role": "terrain", "smooth_angle_deg": 65.0},
        ),
        NodeSpec(id="out", type="scene.output", params={"name": spec.name, "collider": spec.collider.value}),
    ]
    edges: list[EdgeSpec] = [
        EdgeSpec(**{"from": "hf_raw:heightfield", "to": "hf_hyd:heightfield"}),
        EdgeSpec(**{"from": "hf_hyd:heightfield", "to": "hf_thm:heightfield"}),
        EdgeSpec(**{"from": "hf_thm:heightfield", "to": "terr_mesh:heightfield"}),
        EdgeSpec(**{"from": "terr_mesh:mesh", "to": "p_terr:mesh"}),
        EdgeSpec(**{"from": "p_terr:part", "to": "out:parts"}),
        EdgeSpec(**{"from": "terr_mesh:heightfield", "to": "out:heightfield"}),
    ]
    mats = {"terrain": MaterialOverride(preset=spec.terrain_material)}

    if spec.boulder_count > 0:
        nodes.extend(
            [
                NodeSpec(
                    id="rock_proto",
                    type="implicit.rock",
                    params={"size": max(0.55, spec.size_m * 0.038), "irregularity": 0.45, "flatness": 0.32, "resolution": 18, "seed": spec.seed + 7},
                ),
                NodeSpec(
                    id="boulder_pts",
                    type="points.scatter_on_faces",
                    params={
                        "count": spec.boulder_count,
                        "min_spacing": max(1.0, spec.size_m * 0.08),
                        "slope_max_deg": 32.0,
                        "align_normal": True,
                        "normal_blend": 0.55,
                        "scale_min": 0.65,
                        "scale_max": 1.35,
                        "y_min": 0.15,
                    },
                ),
                NodeSpec(
                    id="boulder_snapped",
                    type="points.snap_to_surface",
                    params={"align_normal": True, "normal_blend": 0.5, "offset": -0.06},
                ),
                NodeSpec(
                    id="boulder_inst",
                    type="inst.on_points",
                    params={"name": "terrain_boulders", "material": "boulder", "role": "prop", "smooth_angle_deg": 24.0},
                ),
            ]
        )
        edges.extend(
            [
                EdgeSpec(**{"from": "terr_mesh:mesh", "to": "boulder_pts:mesh"}),
                EdgeSpec(**{"from": "boulder_pts:points", "to": "boulder_snapped:points"}),
                EdgeSpec(**{"from": "terr_mesh:mesh", "to": "boulder_snapped:surface"}),
                EdgeSpec(**{"from": "rock_proto:mesh", "to": "boulder_inst:mesh"}),
                EdgeSpec(**{"from": "boulder_snapped:points", "to": "boulder_inst:points"}),
                EdgeSpec(**{"from": "boulder_inst:instances", "to": "out:instances"}),
            ]
        )
        mats["boulder"] = MaterialOverride(preset=spec.boulder_material)

    return AssetGraph(
        name=spec.name,
        seed=spec.seed,
        texture_size=spec.texture_size,
        collider=spec.collider,
        ao_rays=16,
        max_triangles=250000,
        nodes=nodes,
        edges=edges,
        materials=mats,
        metadata={"catalog_prop": "terrain", "spec": spec.model_dump(mode="json")},
    )


# ==============================================================================
# 11. LANTERN (Multi-Material: Forged Iron + Transmissive Glass + Emissive Core)
# ==============================================================================
class LanternSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prop: Literal["lantern"] = "lantern"
    name: str = "crystal_lantern"
    height_m: float = Field(0.54, ge=0.25, le=1.5)
    width_m: float = Field(0.26, ge=0.12, le=0.8)
    frame_material: str = "rusted_metal"
    glass_material: str = "clear_glass"
    core_material: str = "glowing_crystal"
    emissive_strength: float = Field(4.2, ge=0.5, le=12.0)
    texture_size: int = 1024
    collider: ColliderMode = ColliderMode.BOX
    seed: int = 42


def compile_lantern(spec: LanternSpec) -> AssetGraph:
    w = spec.width_m
    h = spec.height_m
    base_h = h * 0.14
    cage_h = h * 0.56
    cap_h = h * 0.18
    y_cage0 = base_h
    y_cage1 = base_h + cage_h

    nodes: list[NodeSpec] = [
        # Base pedestal + stepped collar
        NodeSpec(id="m_base", type="prim.beveled_box", params={"size": [w, base_h, w], "bevel": 0.014, "segments": 2, "base_at_zero": True}),
        NodeSpec(id="p_base", type="scene.part", params={"name": "lantern_base", "material": "frame", "role": "frame"}),
        # Top stepped roof cap + chimney finial + suspension ring
        NodeSpec(id="m_cap", type="prim.cylinder", params={"radius": w * 0.72, "radius_top": w * 0.24, "height": cap_h, "segments": 8, "base_at_zero": True}),
        NodeSpec(id="p_cap", type="scene.part", params={"name": "lantern_cap", "material": "frame", "role": "frame", "translate": [0.0, y_cage1 - 0.01, 0.0], "rotate_deg": [0.0, 22.5, 0.0]}),
        NodeSpec(id="m_ring", type="prim.torus", params={"major_radius": w * 0.22, "minor_radius": 0.011, "major_segments": 20, "minor_segments": 10}),
        NodeSpec(id="p_ring", type="scene.part", params={"name": "lantern_ring", "material": "frame", "role": "hardware", "translate": [0.0, y_cage1 + cap_h + w * 0.17, 0.0], "rotate_deg": [90.0, 0.0, 0.0]}),
        # Forged iron cradle pedestal mounting the crystal cleanly onto the base
        NodeSpec(id="m_cradle", type="prim.cylinder", params={"radius": w * 0.16, "radius_top": w * 0.08, "height": cage_h * 0.28, "segments": 8, "base_at_zero": True}),
        NodeSpec(id="p_cradle", type="scene.part", params={"name": "crystal_cradle", "material": "frame", "role": "frame", "translate": [0.0, y_cage0 - 0.005, 0.0]}),
        # Luminous faceted crystal core mounted on the cradle inside the lantern!
        NodeSpec(id="m_core", type="implicit.rock", params={"size": w * 0.48, "irregularity": 0.32, "flatness": 0.05, "resolution": 18, "seed": spec.seed + 3}),
        NodeSpec(id="p_core", type="scene.part", params={"name": "luminous_core", "material": "core", "role": "emissive", "translate": [0.0, y_cage0 + cage_h * 0.24, 0.0], "smooth_angle_deg": 18.0}),
        # Transmissive clear glass panes enclosing the glowing crystal!
        NodeSpec(id="m_g0", type="prim.box", params={"size": [w * 0.74, cage_h * 0.94, 0.008]}),
        NodeSpec(id="p_g0", type="scene.part", params={"name": "glass_front", "material": "glass", "role": "glass", "translate": [0.0, y_cage0 + cage_h * 0.5, w * 0.39]}),
        NodeSpec(id="p_g1", type="scene.part", params={"name": "glass_back", "material": "glass", "role": "glass", "translate": [0.0, y_cage0 + cage_h * 0.5, -w * 0.39]}),
        NodeSpec(id="p_g2", type="scene.part", params={"name": "glass_right", "material": "glass", "role": "glass", "translate": [w * 0.39, y_cage0 + cage_h * 0.5, 0.0], "rotate_deg": [0.0, 90.0, 0.0]}),
        NodeSpec(id="p_g3", type="scene.part", params={"name": "glass_left", "material": "glass", "role": "glass", "translate": [-w * 0.39, y_cage0 + cage_h * 0.5, 0.0], "rotate_deg": [0.0, 90.0, 0.0]}),
        NodeSpec(id="out", type="scene.output", params={"name": spec.name, "collider": spec.collider.value}),
    ]
    edges: list[EdgeSpec] = [
        EdgeSpec(**{"from": "m_base:mesh", "to": "p_base:mesh"}),
        EdgeSpec(**{"from": "m_cap:mesh", "to": "p_cap:mesh"}),
        EdgeSpec(**{"from": "m_ring:mesh", "to": "p_ring:mesh"}),
        EdgeSpec(**{"from": "m_cradle:mesh", "to": "p_cradle:mesh"}),
        EdgeSpec(**{"from": "m_core:mesh", "to": "p_core:mesh"}),
        EdgeSpec(**{"from": "m_g0:mesh", "to": "p_g0:mesh"}),
        EdgeSpec(**{"from": "m_g0:mesh", "to": "p_g1:mesh"}),
        EdgeSpec(**{"from": "m_g0:mesh", "to": "p_g2:mesh"}),
        EdgeSpec(**{"from": "m_g0:mesh", "to": "p_g3:mesh"}),
        EdgeSpec(**{"from": "p_base:part", "to": "out:parts"}),
        EdgeSpec(**{"from": "p_cap:part", "to": "out:parts"}),
        EdgeSpec(**{"from": "p_ring:part", "to": "out:parts"}),
        EdgeSpec(**{"from": "p_cradle:part", "to": "out:parts"}),
        EdgeSpec(**{"from": "p_core:part", "to": "out:parts"}),
        EdgeSpec(**{"from": "p_g0:part", "to": "out:parts"}),
        EdgeSpec(**{"from": "p_g1:part", "to": "out:parts"}),
        EdgeSpec(**{"from": "p_g2:part", "to": "out:parts"}),
        EdgeSpec(**{"from": "p_g3:part", "to": "out:parts"}),
    ]

    # 4 corner wrought-iron cage pillars tucked cleanly under the cap eaves
    nodes.append(NodeSpec(id="m_post", type="prim.beveled_box", params={"size": [0.022, cage_h, 0.022], "bevel": 0.004, "segments": 1, "base_at_zero": True}))
    co = w * 0.39
    for ci, (sx, sz) in enumerate([(-co, co), (co, co), (co, -co), (-co, -co)]):
        pid = f"p_post_{ci}"
        nodes.append(NodeSpec(id=pid, type="scene.part", params={"name": f"cage_post_{ci}", "material": "frame", "role": "frame", "translate": [sx, y_cage0 - 0.008, sz]}))
        edges.append(EdgeSpec(**{"from": "m_post:mesh", "to": f"{pid}:mesh"}))
        edges.append(EdgeSpec(**{"from": f"{pid}:part", "to": "out:parts"}))

    return AssetGraph(
        name=spec.name,
        seed=spec.seed,
        texture_size=spec.texture_size,
        collider=spec.collider,
        nodes=nodes,
        edges=edges,
        materials={
            "frame": MaterialOverride(preset=spec.frame_material),
            "glass": MaterialOverride(preset=spec.glass_material),
            "core": MaterialOverride(preset=spec.core_material, params={"emissive_strength": spec.emissive_strength}),
        },
        metadata={"catalog_prop": "lantern", "spec": spec.model_dump(mode="json")},
    )


# ==============================================================================
# 12. BUILDING (CGA Procedural Multi-Story House / Cottage)
# ==============================================================================
class BuildingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prop: Literal["building"] = "building"
    name: str = "stone_cottage"
    width_m: float = Field(5.4, ge=2.8, le=18.0)
    depth_m: float = Field(4.2, ge=2.6, le=14.0)
    floors: int = Field(2, ge=1, le=4)
    floor_height_m: float = Field(2.45, ge=2.0, le=4.0)
    bays_x: int = Field(3, ge=2, le=6)
    bays_z: int = Field(2, ge=1, le=4)
    roof_height_m: float = Field(1.65, ge=0.5, le=4.5)
    chimney: bool = True
    wall_material: str = "brick_masonry"
    plinth_material: str = "stone"
    trim_material: str = "concrete"
    roof_material: str = "aged_wood"
    door_material: str = "clean_wood"
    glass_material: str = "clear_glass"
    texture_size: int = 1024
    collider: ColliderMode = ColliderMode.COMPOUND_BOXES
    seed: int = 42


def compile_building(spec: BuildingSpec) -> AssetGraph:
    nodes: list[NodeSpec] = [
        NodeSpec(
            id="cga",
            type="arch.building",
            params={
                "width_m": spec.width_m,
                "depth_m": spec.depth_m,
                "floors": spec.floors,
                "floor_height_m": spec.floor_height_m,
                "bays_x": spec.bays_x,
                "bays_z": spec.bays_z,
                "roof_height_m": spec.roof_height_m,
                "chimney": spec.chimney,
            },
        ),
        NodeSpec(id="p_walls", type="scene.part", params={"name": "walls", "material": "walls", "role": "walls", "smooth_angle_deg": 25.0}),
        NodeSpec(id="p_plinth", type="scene.part", params={"name": "plinth_chimney", "material": "plinth", "role": "stone", "smooth_angle_deg": 30.0}),
        NodeSpec(id="p_trim", type="scene.part", params={"name": "trim_mullions", "material": "trim", "role": "trim", "smooth_angle_deg": 30.0}),
        NodeSpec(id="p_roof", type="scene.part", params={"name": "roof", "material": "roof", "role": "roof", "smooth_angle_deg": 30.0}),
        NodeSpec(id="p_door", type="scene.part", params={"name": "front_door", "material": "door", "role": "door", "smooth_angle_deg": 30.0}),
        NodeSpec(id="p_glass", type="scene.part", params={"name": "window_glass", "material": "glass", "role": "glass", "smooth_angle_deg": 20.0}),
        NodeSpec(id="out", type="scene.output", params={"name": spec.name, "collider": spec.collider.value}),
    ]
    edges: list[EdgeSpec] = [
        EdgeSpec(**{"from": "cga:walls", "to": "p_walls:mesh"}),
        EdgeSpec(**{"from": "cga:plinth", "to": "p_plinth:mesh"}),
        EdgeSpec(**{"from": "cga:trim", "to": "p_trim:mesh"}),
        EdgeSpec(**{"from": "cga:roof", "to": "p_roof:mesh"}),
        EdgeSpec(**{"from": "cga:door", "to": "p_door:mesh"}),
        EdgeSpec(**{"from": "cga:glass", "to": "p_glass:mesh"}),
        EdgeSpec(**{"from": "p_walls:part", "to": "out:parts"}),
        EdgeSpec(**{"from": "p_plinth:part", "to": "out:parts"}),
        EdgeSpec(**{"from": "p_trim:part", "to": "out:parts"}),
        EdgeSpec(**{"from": "p_roof:part", "to": "out:parts"}),
        EdgeSpec(**{"from": "p_door:part", "to": "out:parts"}),
        EdgeSpec(**{"from": "p_glass:part", "to": "out:parts"}),
    ]
    return AssetGraph(
        name=spec.name,
        seed=spec.seed,
        texture_size=spec.texture_size,
        collider=spec.collider,
        ao_rays=16,
        nodes=nodes,
        edges=edges,
        materials=_mat_map(
            {
                "walls": spec.wall_material,
                "plinth": spec.plinth_material,
                "trim": spec.trim_material,
                "roof": spec.roof_material,
                "door": spec.door_material,
                "glass": spec.glass_material,
            }
        ),
        metadata={"catalog_prop": "building", "spec": spec.model_dump(mode="json")},
    )


def register_v2_catalog() -> None:
    registry.register_catalog(
        CatalogDef(
            "tree",
            "Organic branching tree (Space Colonization oak/umbrella/gnarled or Weber-Penn pine) with Murray's Law tapering, furrowed bark, and GPU-instanced MASK leaf cards.",
            TreeSpec,
            compile_tree,
            ("tree_bark", "foliage_leaf_card"),
            TreeSpec().model_dump(mode="json"),
        )
    )
    registry.register_catalog(
        CatalogDef(
            "terrain",
            "Hydraulic & thermal eroded multi-biome terrain chunk with flow-map splatting, surface-snapped boulders, watertight skirt, 16-bit heightmap, and concave TRIMESH collider.",
            TerrainSpec,
            compile_terrain,
            ("terrain_alpine", "stone"),
            TerrainSpec().model_dump(mode="json"),
        )
    )
    registry.register_catalog(
        CatalogDef(
            "lantern",
            "Multi-material forged metal lantern with KHR_materials_transmission glass panes and KHR_materials_emissive_strength glowing crystal core.",
            LanternSpec,
            compile_lantern,
            ("rusted_metal", "clear_glass", "glowing_crystal"),
            LanternSpec().model_dump(mode="json"),
        )
    )
    registry.register_catalog(
        CatalogDef(
            "building",
            "CGA shape-grammar procedural multi-story building with carved recessed window bays, glass panes, mullions, stone plinth, chimney, and gable roof.",
            BuildingSpec,
            compile_building,
            ("brick_masonry", "stone", "concrete", "aged_wood", "clean_wood", "clear_glass"),
            BuildingSpec().model_dump(mode="json"),
        )
    )
