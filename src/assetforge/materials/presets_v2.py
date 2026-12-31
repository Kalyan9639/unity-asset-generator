"""8 New AssetForge v2.0 Procedural PBR Presets authored directly as compiled MaterialGraph DAGs.

Presets:
- Organic:       tree_bark, foliage_leaf_card (MASK), terrain_alpine (4-biome height+slope+flow)
- Optical/FX:    clear_glass (BLEND+transmission), water_surface (BLEND+transmission), glowing_crystal (emissive)
- Architectural: gold_metal, brick_masonry
"""

from __future__ import annotations

from typing import Any


def make_tree_bark_graph(params: dict[str, Any] | None = None) -> dict[str, Any]:
    p = params or {}
    c_dark = p.get("base_color_dark", "#2d2016")
    c_mid = p.get("base_color", "#56402c")
    c_moss = p.get("accent_color", "#3d5428")
    su = float(p.get("scale_u", 44.0))
    sv = float(p.get("scale_v", 9.0))
    moss_amt = float(p.get("moss_amount", 0.35))
    return {
        "nodes": [
            {"id": "uv", "type": "input.uv"},
            {"id": "pos", "type": "input.world_pos"},
            {"id": "h", "type": "input.height"},
            {"id": "ao", "type": "input.geo_ao"},
            {"id": "furrow", "type": "pattern.bark_furrows", "params": {"scale_u": su, "scale_v": sv}},
            {"id": "n_hi", "type": "noise.fbm", "params": {"scale": 14.0, "octaves": 3, "normalize01": True}},
            {"id": "bark_c", "type": "color.mix", "params": {"a": c_dark, "b": c_mid}},
            {"id": "h_inv", "type": "math.smoothstep", "params": {"edge0": 0.42, "edge1": 0.0}},
            {"id": "moss_n", "type": "noise.fbm", "params": {"scale": 3.5, "octaves": 3, "normalize01": True}},
            {"id": "m1", "type": "math.op", "params": {"op": "mul"}},
            {"id": "m2", "type": "math.op", "params": {"op": "mul", "b": moss_amt}},
            {"id": "col", "type": "color.mix", "params": {"b": c_moss}},
            {"id": "rgh", "type": "math.map_range", "params": {"from_min": 0.0, "from_max": 1.0, "to_min": 0.96, "to_max": 0.78}},
            {"id": "h_mix", "type": "math.op", "params": {"op": "mul", "b": 0.85}},
            {"id": "out", "type": "output.principled", "params": {"normal_strength": 3.2, "metallic": 0.0}},
        ],
        "edges": [
            {"from": "uv:vec2", "to": "furrow:uv"},
            {"from": "pos:vec3", "to": "furrow:coord"},
            {"from": "pos:vec3", "to": "n_hi:coord"},
            {"from": "furrow:scalar", "to": "bark_c:t"},
            {"from": "h:scalar", "to": "h_inv:x"},
            {"from": "pos:vec3", "to": "moss_n:coord"},
            {"from": "h_inv:scalar", "to": "m1:a"},
            {"from": "moss_n:scalar", "to": "m1:b"},
            {"from": "m1:scalar", "to": "m2:a"},
            {"from": "bark_c:rgb", "to": "col:a"},
            {"from": "m2:scalar", "to": "col:t"},
            {"from": "furrow:scalar", "to": "rgh:x"},
            {"from": "furrow:scalar", "to": "h_mix:a"},
            {"from": "col:rgb", "to": "out:base_color"},
            {"from": "rgh:scalar", "to": "out:roughness"},
            {"from": "h_mix:scalar", "to": "out:height"},
        ],
    }


def make_foliage_leaf_card_graph(params: dict[str, Any] | None = None) -> dict[str, Any]:
    p = params or {}
    c_dark = p.get("base_color_dark", "#21471a")
    c_light = p.get("base_color", "#4c8028")
    c_stem = p.get("accent_color", "#4a3622")
    leaf_count = int(p.get("leaf_count", 9))
    serration = float(p.get("serration", 0.08))
    return {
        "nodes": [
            {"id": "uv", "type": "input.uv"},
            {"id": "card", "type": "pattern.leaf_cluster_card", "params": {"leaf_count": leaf_count, "serration": serration}},
            {"id": "leaf_col", "type": "color.mix", "params": {"a": c_dark, "b": c_light}},
            {"id": "final_col", "type": "color.mix", "params": {"b": c_stem}},
            {"id": "rgh", "type": "math.map_range", "params": {"from_min": 0.0, "from_max": 1.0, "to_min": 0.62, "to_max": 0.44}},
            {
                "id": "out",
                "type": "output.principled",
                "params": {
                    "alpha_mode": "MASK",
                    "alpha_cutoff": 0.45,
                    "double_sided": True,
                    "normal_strength": 1.6,
                    "metallic": 0.0,
                },
            },
        ],
        "edges": [
            {"from": "uv:vec2", "to": "card:uv"},
            {"from": "card:tint", "to": "leaf_col:t"},
            {"from": "leaf_col:rgb", "to": "final_col:a"},
            {"from": "card:stem", "to": "final_col:t"},
            {"from": "card:vein", "to": "rgh:x"},
            {"from": "final_col:rgb", "to": "out:base_color"},
            {"from": "card:alpha", "to": "out:alpha"},
            {"from": "rgh:scalar", "to": "out:roughness"},
            {"from": "card:vein", "to": "out:height"},
        ],
    }


def make_terrain_alpine_graph(params: dict[str, Any] | None = None) -> dict[str, Any]:
    p = params or {}
    c_grass_a = p.get("grass_color", "#365928")
    c_grass_b = p.get("grass_color_light", "#5c7d36")
    c_dirt = p.get("dirt_color", "#5e4a35")
    c_rock_a = p.get("rock_color_dark", "#44423f")
    c_rock_b = p.get("rock_color", "#77736b")
    c_snow = p.get("snow_color", "#eef3f8")
    snow_h = float(p.get("snow_height", 0.66))
    cliff_slope = float(p.get("cliff_slope", 0.24))
    return {
        "nodes": [
            {"id": "pos", "type": "input.world_pos"},
            {"id": "slp", "type": "input.slope"},
            {"id": "h", "type": "input.height"},
            {"id": "flow", "type": "input.flow_map"},
            {"id": "n_lo", "type": "noise.fbm", "params": {"scale": 0.45, "octaves": 4, "normalize01": True}},
            {"id": "n_hi", "type": "noise.fbm", "params": {"scale": 2.6, "octaves": 3, "normalize01": True}},
            {"id": "rid", "type": "noise.ridged", "params": {"scale": 1.1, "octaves": 4, "sharpness": 1.7}},
            # Grass biome base
            {"id": "c_grs", "type": "color.mix", "params": {"a": c_grass_a, "b": c_grass_b}},
            # Dirt/riverbed along flow_map + low valleys
            {"id": "flow_m", "type": "math.smoothstep", "params": {"edge0": 0.14, "edge1": 0.55}},
            {"id": "c_gd", "type": "color.mix", "params": {"b": c_dirt}},
            # Steep cliff rock driven by slope + noise breakup
            {"id": "slp_jit", "type": "math.op", "params": {"op": "mul", "b": 0.08}},
            {"id": "slp_s", "type": "math.op", "params": {"op": "add"}},
            {"id": "rock_m", "type": "math.smoothstep", "params": {"edge0": cliff_slope, "edge1": cliff_slope + 0.22}},
            {"id": "c_rk", "type": "color.mix", "params": {"a": c_rock_a, "b": c_rock_b}},
            {"id": "c_gdr", "type": "color.mix"},
            # Snow on high altitude gentle slopes
            {"id": "h_jit", "type": "math.op", "params": {"op": "mul", "b": 0.12}},
            {"id": "h_s", "type": "math.op", "params": {"op": "add"}},
            {"id": "sn_h", "type": "math.smoothstep", "params": {"edge0": snow_h, "edge1": snow_h + 0.18}},
            {"id": "sn_flat", "type": "math.smoothstep", "params": {"edge0": 0.48, "edge1": 0.18}},
            {"id": "sn_m", "type": "math.op", "params": {"op": "mul"}},
            {"id": "c_fin", "type": "color.mix", "params": {"b": c_snow}},
            # Roughness: snow slightly glossy (0.58), grass/rock matte (0.86)
            {"id": "rgh", "type": "math.map_range", "params": {"from_min": 0.0, "from_max": 1.0, "to_min": 0.88, "to_max": 0.56}},
            {"id": "h_out", "type": "math.op", "params": {"op": "mul", "b": 0.65}},
            {"id": "h_sum", "type": "math.op", "params": {"op": "add"}},
            {"id": "out", "type": "output.principled", "params": {"normal_strength": 2.4, "metallic": 0.0}},
        ],
        "edges": [
            {"from": "pos:vec3", "to": "n_lo:coord"},
            {"from": "pos:vec3", "to": "n_hi:coord"},
            {"from": "pos:vec3", "to": "rid:coord"},
            {"from": "n_lo:scalar", "to": "c_grs:t"},
            {"from": "flow:scalar", "to": "flow_m:x"},
            {"from": "c_grs:rgb", "to": "c_gd:a"},
            {"from": "flow_m:scalar", "to": "c_gd:t"},
            {"from": "n_lo:scalar", "to": "slp_jit:a"},
            {"from": "slp:scalar", "to": "slp_s:a"},
            {"from": "slp_jit:scalar", "to": "slp_s:b"},
            {"from": "slp_s:scalar", "to": "rock_m:x"},
            {"from": "rid:scalar", "to": "c_rk:t"},
            {"from": "c_gd:rgb", "to": "c_gdr:a"},
            {"from": "c_rk:rgb", "to": "c_gdr:b"},
            {"from": "rock_m:scalar", "to": "c_gdr:t"},
            {"from": "n_lo:scalar", "to": "h_jit:a"},
            {"from": "h:scalar", "to": "h_s:a"},
            {"from": "h_jit:scalar", "to": "h_s:b"},
            {"from": "h_s:scalar", "to": "sn_h:x"},
            {"from": "slp:scalar", "to": "sn_flat:x"},
            {"from": "sn_h:scalar", "to": "sn_m:a"},
            {"from": "sn_flat:scalar", "to": "sn_m:b"},
            {"from": "c_gdr:rgb", "to": "c_fin:a"},
            {"from": "sn_m:scalar", "to": "c_fin:t"},
            {"from": "sn_m:scalar", "to": "rgh:x"},
            {"from": "rid:scalar", "to": "h_out:a"},
            {"from": "h_out:scalar", "to": "h_sum:a"},
            {"from": "n_hi:scalar", "to": "h_sum:b"},
            {"from": "c_fin:rgb", "to": "out:base_color"},
            {"from": "rgh:scalar", "to": "out:roughness"},
            {"from": "h_sum:scalar", "to": "out:height"},
        ],
    }


def make_clear_glass_graph(params: dict[str, Any] | None = None) -> dict[str, Any]:
    p = params or {}
    tint = p.get("base_color", "#dff2f5")
    alpha = float(p.get("alpha", 0.24))
    rough = float(p.get("roughness", 0.06))
    trans = float(p.get("transmission", 0.92))
    ior = float(p.get("ior", 1.5))
    return {
        "nodes": [
            {"id": "pos", "type": "input.world_pos"},
            {"id": "n", "type": "noise.fbm", "params": {"scale": 6.0, "octaves": 2, "normalize01": True}},
            {"id": "rgh", "type": "math.map_range", "params": {"from_min": 0.0, "from_max": 1.0, "to_min": rough, "to_max": min(rough + 0.05, 0.4)}},
            {"id": "h", "type": "math.map_range", "params": {"from_min": 0.0, "from_max": 1.0, "to_min": 0.48, "to_max": 0.52}},
            {
                "id": "out",
                "type": "output.principled",
                "params": {
                    "base_color": tint,
                    "alpha": alpha,
                    "metallic": 0.0,
                    "alpha_mode": "BLEND",
                    "double_sided": True,
                    "transmission": trans,
                    "ior": ior,
                    "normal_strength": 0.25,
                },
            },
        ],
        "edges": [
            {"from": "pos:vec3", "to": "n:coord"},
            {"from": "n:scalar", "to": "rgh:x"},
            {"from": "n:scalar", "to": "h:x"},
            {"from": "rgh:scalar", "to": "out:roughness"},
            {"from": "h:scalar", "to": "out:height"},
        ],
    }


def make_water_surface_graph(params: dict[str, Any] | None = None) -> dict[str, Any]:
    p = params or {}
    c_deep = p.get("base_color_dark", "#103a4c")
    c_shal = p.get("base_color", "#2b7a8c")
    alpha = float(p.get("alpha", 0.62))
    return {
        "nodes": [
            {"id": "pos", "type": "input.world_pos"},
            {"id": "w1", "type": "noise.fbm", "params": {"scale": 4.2, "octaves": 4, "normalize01": True}},
            {"id": "w2", "type": "noise.ridged", "params": {"scale": 8.5, "octaves": 3, "sharpness": 1.4}},
            {"id": "col", "type": "color.mix", "params": {"a": c_deep, "b": c_shal}},
            {"id": "h", "type": "math.op", "params": {"op": "mul", "b": 0.65}},
            {
                "id": "out",
                "type": "output.principled",
                "params": {
                    "alpha": alpha,
                    "roughness": 0.07,
                    "metallic": 0.0,
                    "alpha_mode": "BLEND",
                    "double_sided": True,
                    "transmission": 0.85,
                    "ior": 1.333,
                    "normal_strength": 1.8,
                },
            },
        ],
        "edges": [
            {"from": "pos:vec3", "to": "w1:coord"},
            {"from": "pos:vec3", "to": "w2:coord"},
            {"from": "w1:scalar", "to": "col:t"},
            {"from": "w2:scalar", "to": "h:a"},
            {"from": "col:rgb", "to": "out:base_color"},
            {"from": "h:scalar", "to": "out:height"},
        ],
    }


def make_glowing_crystal_graph(params: dict[str, Any] | None = None) -> dict[str, Any]:
    p = params or {}
    c_deep = p.get("base_color_dark", "#0b5c42")
    c_bright = p.get("base_color", "#2df2a0")
    c_emit = p.get("emissive_color", "#3bffb0")
    strength = float(p.get("emissive_strength", 3.5))
    return {
        "nodes": [
            {"id": "pos", "type": "input.world_pos"},
            {"id": "curv", "type": "input.curvature"},
            {"id": "wor", "type": "noise.worley", "params": {"scale": 7.5}},
            {"id": "bc", "type": "color.mix", "params": {"a": c_deep, "b": c_bright}},
            {"id": "em_t", "type": "math.map_range", "params": {"from_min": -0.2, "from_max": 0.8, "to_min": 0.45, "to_max": 1.0}},
            {"id": "em_col", "type": "color.mix", "params": {"a": c_deep, "b": c_emit}},
            {
                "id": "out",
                "type": "output.principled",
                "params": {
                    "roughness": 0.14,
                    "metallic": 0.05,
                    "emissive_strength": strength,
                    "normal_strength": 1.6,
                },
            },
        ],
        "edges": [
            {"from": "pos:vec3", "to": "wor:coord"},
            {"from": "wor:cell", "to": "bc:t"},
            {"from": "curv:scalar", "to": "em_t:x"},
            {"from": "em_t:scalar", "to": "em_col:t"},
            {"from": "bc:rgb", "to": "out:base_color"},
            {"from": "em_col:rgb", "to": "out:emissive_color"},
            {"from": "wor:edge", "to": "out:height"},
        ],
    }


def make_gold_metal_graph(params: dict[str, Any] | None = None) -> dict[str, Any]:
    p = params or {}
    c_gold = p.get("base_color", "#e2b54c")
    c_dark = p.get("base_color_dark", "#8c6522")
    rough = float(p.get("roughness", 0.22))
    return {
        "nodes": [
            {"id": "pos", "type": "input.world_pos"},
            {"id": "ao", "type": "input.geo_ao"},
            {"id": "n", "type": "noise.fbm", "params": {"scale": 14.0, "octaves": 3, "normalize01": True}},
            {"id": "patina", "type": "math.smoothstep", "params": {"edge0": 0.85, "edge1": 0.35}},
            {"id": "col", "type": "color.mix", "params": {"a": c_gold, "b": c_dark}},
            {"id": "rgh", "type": "math.map_range", "params": {"from_min": 0.0, "from_max": 1.0, "to_min": rough, "to_max": min(rough + 0.35, 0.85)}},
            {"id": "out", "type": "output.principled", "params": {"metallic": 0.96, "normal_strength": 0.9}},
        ],
        "edges": [
            {"from": "pos:vec3", "to": "n:coord"},
            {"from": "ao:scalar", "to": "patina:x"},
            {"from": "patina:scalar", "to": "col:t"},
            {"from": "patina:scalar", "to": "rgh:x"},
            {"from": "col:rgb", "to": "out:base_color"},
            {"from": "rgh:scalar", "to": "out:roughness"},
            {"from": "n:scalar", "to": "out:height"},
        ],
    }


def make_brick_masonry_graph(params: dict[str, Any] | None = None) -> dict[str, Any]:
    p = params or {}
    c_brick_a = p.get("base_color", "#8f4532")
    c_brick_b = p.get("base_color_dark", "#612c20")
    c_mortar = p.get("accent_color", "#aba59a")
    sx = float(p.get("scale_x", 2.4))
    sy = float(p.get("scale_y", 5.2))
    return {
        "nodes": [
            {"id": "pos", "type": "input.world_pos"},
            {"id": "br", "type": "pattern.brick", "params": {"scale_x": sx, "scale_y": sy, "mortar_width": 0.07}},
            {"id": "n", "type": "noise.fbm", "params": {"scale": 12.0, "octaves": 3, "normalize01": True}},
            {"id": "b_col", "type": "color.mix", "params": {"a": c_brick_b, "b": c_brick_a}},
            {"id": "col", "type": "color.mix", "params": {"a": c_mortar}},
            {"id": "rgh", "type": "math.map_range", "params": {"from_min": 0.0, "from_max": 1.0, "to_min": 0.94, "to_max": 0.78}},
            {"id": "h1", "type": "math.op", "params": {"op": "mul", "b": 0.75}},
            {"id": "h2", "type": "math.op", "params": {"op": "mul", "b": 0.25}},
            {"id": "h_fin", "type": "math.op", "params": {"op": "add"}},
            {"id": "out", "type": "output.principled", "params": {"metallic": 0.0, "normal_strength": 3.0}},
        ],
        "edges": [
            {"from": "pos:vec3", "to": "br:coord"},
            {"from": "pos:vec3", "to": "n:coord"},
            {"from": "br:cell", "to": "b_col:t"},
            {"from": "b_col:rgb", "to": "col:b"},
            {"from": "br:brick", "to": "col:t"},
            {"from": "br:brick", "to": "rgh:x"},
            {"from": "br:brick", "to": "h1:a"},
            {"from": "n:scalar", "to": "h2:a"},
            {"from": "h1:scalar", "to": "h_fin:a"},
            {"from": "h2:scalar", "to": "h_fin:b"},
            {"from": "col:rgb", "to": "out:base_color"},
            {"from": "rgh:scalar", "to": "out:roughness"},
            {"from": "h_fin:scalar", "to": "out:height"},
        ],
    }


GRAPH_PRESET_FACTORIES = {
    "tree_bark": (
        make_tree_bark_graph,
        "UV-aligned furrowed tree bark with moss in crevices and natural wood roughness.",
        {"base_color": "#56402c", "base_color_dark": "#2d2016", "accent_color": "#3d5428", "scale_u": 16.0, "scale_v": 3.2, "moss_amount": 0.35},
    ),
    "foliage_leaf_card": (
        make_foliage_leaf_card_graph,
        "Procedural botanical leaf cluster card (alphaMode=MASK, doubleSided) with stem and veins.",
        {"base_color": "#4c8028", "base_color_dark": "#21471a", "accent_color": "#4a3622", "leaf_count": 9, "serration": 0.08},
    ),
    "terrain_alpine": (
        make_terrain_alpine_graph,
        "4-biome alpine landscape shader splatting grass, riverbed dirt/flow, cliff rock, and snowcap.",
        {"grass_color": "#365928", "grass_color_light": "#5c7d36", "dirt_color": "#5e4a35", "rock_color": "#77736b", "rock_color_dark": "#44423f", "snow_color": "#eef3f8", "snow_height": 0.66, "cliff_slope": 0.24},
    ),
    "clear_glass": (
        make_clear_glass_graph,
        "Physical transparent architectural/lantern glass (alphaMode=BLEND, KHR_materials_transmission, IOR 1.5).",
        {"base_color": "#dff2f5", "alpha": 0.24, "roughness": 0.06, "transmission": 0.92, "ior": 1.5},
    ),
    "water_surface": (
        make_water_surface_graph,
        "Translucent rippled water surface (alphaMode=BLEND, KHR_materials_transmission, IOR 1.333).",
        {"base_color": "#2b7a8c", "base_color_dark": "#103a4c", "alpha": 0.62},
    ),
    "glowing_crystal": (
        make_glowing_crystal_graph,
        "Faceted glowing crystal with Worley facets, emissiveTexture, and KHR_materials_emissive_strength.",
        {"base_color": "#2df2a0", "base_color_dark": "#0b5c42", "emissive_color": "#3bffb0", "emissive_strength": 3.5},
    ),
    "gold_metal": (
        make_gold_metal_graph,
        "Burnished metallic gold with crevice patina.",
        {"base_color": "#e2b54c", "base_color_dark": "#8c6522", "roughness": 0.22},
    ),
    "brick_masonry": (
        make_brick_masonry_graph,
        "Staggered brick masonry with per-brick color shift and recessed lime mortar.",
        {"base_color": "#8f4532", "base_color_dark": "#612c20", "accent_color": "#aba59a", "scale_x": 2.4, "scale_y": 5.2},
    ),
}
