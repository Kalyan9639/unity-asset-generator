"""10 grounded realistic procedural PBR MaterialGraphs (seamless 3D world-space + 2D tileable).

Presets:
- Wood:   aged_wood, clean_wood, painted_wood
- Stone:  stone, concrete
- Metal:  rusted_metal, brushed_metal, painted_metal
- Soft:   leather, fabric

Each preset blends layered masks driven by real 3D world coordinates (eliminating UV seam
breaks across bevels!), baked geometric AO, dihedral edge curvature (paint chipping / edge
wear), height above ground (dirt / grime), and per-part deterministic seed tint variation.
"""

from __future__ import annotations

import numpy as np

from assetforge.baking.dilation import dilate_rgba_or_float
from assetforge.baking.surface_baker import SurfaceBuffers
from assetforge.compute.wgpu_context import get_wgpu_context
from assetforge.core.graph import MaterialOverride
from assetforge.core.registry import MaterialDef, registry
from assetforge.materials.graph import (
    CompiledMaterialIR,
    MaterialEvalResult,
    MaterialGraphError,
    compile_material_graph,
    evaluate_material_graph_cpu,
)
from assetforge.materials.noise_ops import (
    cavity_from_height,
    eval_noise_3d_wgpu_or_cpu,
    fbm_2d_tile,
    mix_rgb,
    normal_from_height,
    srgb_hex_or_rgb,
    value_noise_2d_tile,
    worley_2d_tile,
)
from assetforge.materials.pbr import MaterialBundle, PBRTextureSet
from assetforge.materials.presets_v2 import GRAPH_PRESET_FACTORIES
from assetforge.materials.wgsl_codegen import evaluate_material_graph_wgpu
from assetforge.scene.scene import CompiledScene


def _part_jitter(part_id: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic per-part float in [-1, 1] for plank/book/stave color variety."""
    h = (part_id.astype(np.uint32) * np.uint32(2654435761)) ^ np.uint32(seed & 0xFFFFFFFF)
    h = (h ^ (h >> np.uint32(15))) * np.uint32(2246822519)
    h = h ^ (h >> np.uint32(13))
    return (h.astype(np.float32) * (2.0 / 4294967296.0) - 1.0).astype(np.float32)


def _eval_preset_3d(
    preset: str,
    params: dict,
    world_pos: np.ndarray,
    height_norm: np.ndarray,
    curvature: np.ndarray,
    geo_ao: np.ndarray,
    part_id: np.ndarray,
    fbm_lo: np.ndarray,
    wor_lo: np.ndarray,
    rid_lo: np.ndarray,
    fbm_hi: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a grounded realistic PBR preset over N surface texels.

    Returns (albedo_srgb (N,3), roughness (N,), metallic (N,), height (N,)) in [0, 1].
    """
    n = world_pos.shape[0]
    wear = float(params.get("wear_amount", 0.45))
    dirt = float(params.get("dirt_amount", 0.35))
    rough_scale = float(params.get("roughness_scale", 1.0))
    grain_scale = float(params.get("grain_scale", 1.0))
    p_tint = _part_jitter(part_id, seed)

    # Geometry-aware masks
    convex_edge = np.clip((curvature - 0.12) * 2.1, 0.0, 1.0)
    concave_crevice = np.clip((-curvature - 0.05) * 2.4, 0.0, 1.0)
    ao_crevice = np.clip((0.88 - geo_ao) * 1.9, 0.0, 1.0)
    ground_dirt = np.clip((0.42 - height_norm) * 2.4, 0.0, 1.0)
    noise01 = np.clip(fbm_lo * 0.5 + 0.5, 0.0, 1.0)
    noise_hi01 = np.clip(fbm_hi * 0.5 + 0.5, 0.0, 1.0)
    dirt_mask = np.clip((ground_dirt * 0.72 + ao_crevice * 0.65 + concave_crevice * 0.5) * dirt * (0.65 + 0.55 * noise01), 0.0, 0.92)
    edge_wear = np.clip(convex_edge * wear * (0.5 + 0.8 * noise_hi01), 0.0, 0.9)

    dirt_col = np.array([0.14, 0.11, 0.08], dtype=np.float32)

    if preset in ("aged_wood", "clean_wood", "painted_wood"):
        # Anisotropic stretched timber grain (elongated along X/Z, fine fibers across cross-grain)
        # Mild warp prevents unrealistic "marbled camo" swirls and reads as real saw-cut oak/pine planks.
        px = (world_pos[:, 0] * 0.42 + world_pos[:, 2] * 0.36 + p_tint * 0.5) * (5.2 * grain_scale)
        py = (world_pos[:, 1] + p_tint * 0.3) * (16.5 * grain_scale)
        ring_arg = py * 0.72 + fbm_lo * 0.78 + np.sin(px * 1.1) * 0.22
        rings = np.clip(np.sin(ring_arg * 3.14159) * 0.5 + 0.5, 0.0, 1.0)
        # Sharp narrow late-wood growth lines give authentic oak texture
        ring_lines = np.power(rings, 0.65)
        fibers = np.clip(np.sin((py * 3.8 + fbm_hi * 0.85) * 3.14159) * 0.5 + 0.5, 0.0, 1.0)
        wood_h = np.clip(ring_lines * 0.48 + fibers * 0.24 + noise_hi01 * 0.28, 0.0, 1.0)

        if preset == "aged_wood":
            c_dark = srgb_hex_or_rgb(params.get("base_color_dark", "#3e2818"))
            c_light = srgb_hex_or_rgb(params.get("base_color", "#6b472b"))
            c_wear = srgb_hex_or_rgb(params.get("accent_color", "#947454"))
            albedo = mix_rgb(c_dark, c_light, ring_lines * 0.62 + fibers * 0.38)
            albedo = np.clip(albedo * (1.0 + p_tint[:, None] * 0.14), 0.0, 1.0)
            albedo = mix_rgb(albedo, c_wear, edge_wear * 0.65)
            albedo = mix_rgb(albedo, dirt_col, dirt_mask * 0.78)
            rough = np.clip((0.74 + (1.0 - ring_lines) * 0.14 + dirt_mask * 0.10 - edge_wear * 0.10) * rough_scale, 0.38, 0.98)
            metal = np.zeros(n, dtype=np.float32)
        elif preset == "clean_wood":
            c_dark = srgb_hex_or_rgb(params.get("base_color_dark", "#6e4626"))
            c_light = srgb_hex_or_rgb(params.get("base_color", "#9c6d41"))
            albedo = mix_rgb(c_dark, c_light, ring_lines * 0.65 + fibers * 0.35)
            albedo = np.clip(albedo * (1.0 + p_tint[:, None] * 0.09), 0.0, 1.0)
            albedo = mix_rgb(albedo, dirt_col, dirt_mask * 0.32)
            rough = np.clip((0.46 + (1.0 - ring_lines) * 0.14 + dirt_mask * 0.14) * rough_scale, 0.25, 0.92)
            metal = np.zeros(n, dtype=np.float32)
        else:  # painted_wood
            c_wood = srgb_hex_or_rgb(params.get("accent_color", "#6e492c"))
            c_paint = srgb_hex_or_rgb(params.get("base_color", "#456353"))
            chip = np.clip((edge_wear * 1.1 + (noise_hi01 - 0.76) * 2.1 * wear), 0.0, 1.0)
            wood_col = mix_rgb(c_wood * 0.72, c_wood * 1.12, ring_lines)
            albedo = mix_rgb(c_paint * (1.0 + p_tint[:, None] * 0.05), wood_col, chip)
            albedo = mix_rgb(albedo, dirt_col, dirt_mask * 0.65)
            rough = np.clip((0.48 + chip * 0.32 + dirt_mask * 0.14) * rough_scale, 0.28, 0.95)
            metal = np.zeros(n, dtype=np.float32)
        return np.clip(albedo, 0.0, 1.0), rough, metal, wood_h

    if preset in ("rusted_metal", "brushed_metal", "painted_metal"):
        if preset == "rusted_metal":
            c_iron = srgb_hex_or_rgb(params.get("base_color", "#45484d"))
            c_rust_dark = srgb_hex_or_rgb(params.get("accent_color", "#4d2312"))
            c_rust_bright = np.array([0.52, 0.23, 0.09], dtype=np.float32)
            rust_field = np.clip((noise01 * 0.65 + (1.0 - wor_lo) * 0.35 + ao_crevice * 0.45 + ground_dirt * 0.35) * (0.45 + wear * 0.9) - 0.35, 0.0, 1.0)
            rust_col = mix_rgb(c_rust_dark, c_rust_bright, noise_hi01)
            albedo = mix_rgb(c_iron, rust_col, rust_field)
            albedo = mix_rgb(albedo, c_iron * 1.38, edge_wear * (1.0 - rust_field * 0.5) * 0.55)
            albedo = mix_rgb(albedo, dirt_col, dirt_mask * 0.35)
            metal = np.clip((1.0 - rust_field * 0.92) * 0.92, 0.0, 0.98)
            rough = np.clip((0.36 + rust_field * 0.54 + dirt_mask * 0.12 - edge_wear * 0.12) * rough_scale, 0.18, 0.97)
            h = np.clip(0.5 + fbm_hi * 0.15 + rust_field * 0.35, 0.0, 1.0)
            return np.clip(albedo, 0.0, 1.0), rough, metal, h
        if preset == "brushed_metal":
            c_base = srgb_hex_or_rgb(params.get("base_color", "#9aa0a8"))
            streaks = np.clip(np.sin((world_pos[:, 0] * 140.0 + world_pos[:, 2] * 90.0 + fbm_hi * 2.5)) * 0.5 + 0.5, 0.0, 1.0)
            albedo = np.clip(c_base[None, :] * (0.90 + streaks[:, None] * 0.16), 0.0, 1.0)
            albedo = mix_rgb(albedo, dirt_col, dirt_mask * 0.3)
            metal = np.full(n, 0.94, dtype=np.float32) * (1.0 - dirt_mask * 0.6)
            rough = np.clip((0.26 + streaks * 0.14 + dirt_mask * 0.35) * rough_scale, 0.15, 0.85)
            h = np.clip(0.5 + streaks * 0.25 + fbm_hi * 0.1, 0.0, 1.0)
            return np.clip(albedo, 0.0, 1.0), rough, metal, h
        # painted_metal
        c_paint = srgb_hex_or_rgb(params.get("base_color", "#3b5166"))
        c_bare = srgb_hex_or_rgb(params.get("accent_color", "#8f959c"))
        chip = np.clip(edge_wear * 1.2 + (noise_hi01 - 0.78) * 2.5 * wear, 0.0, 1.0)
        albedo = mix_rgb(c_paint, c_bare, chip)
        albedo = mix_rgb(albedo, dirt_col, dirt_mask * 0.55)
        metal = np.clip(chip * 0.92, 0.0, 0.95)
        rough = np.clip((0.36 - chip * 0.12 + dirt_mask * 0.28) * rough_scale, 0.18, 0.92)
        h = np.clip(0.65 - chip * 0.3 + fbm_hi * 0.08, 0.0, 1.0)
        return np.clip(albedo, 0.0, 1.0), rough, metal, h

    if preset in ("stone", "concrete"):
        if preset == "stone":
            c_dark = srgb_hex_or_rgb(params.get("base_color_dark", "#3e3d3a"))
            c_light = srgb_hex_or_rgb(params.get("base_color", "#7a776f"))
            c_moss = srgb_hex_or_rgb(params.get("accent_color", "#3f522d"))
            strata = np.clip(np.sin((world_pos[:, 1] * 12.0 + fbm_lo * 2.1) * 3.14159) * 0.5 + 0.5, 0.0, 1.0)
            # Natural layered limestone/granite breakup (no dark Worley F1 polka-dots!)
            mineral_vein = np.clip(1.0 - np.abs(fbm_lo * 2.8), 0.0, 1.0)
            stone_h = np.clip(rid_lo * 0.48 + (1.0 - np.clip(wor_lo, 0.0, 1.0)) * 0.14 + noise_hi01 * 0.38, 0.0, 1.0)
            albedo = mix_rgb(c_dark, c_light, stone_h * 0.72 + strata * 0.28)
            albedo = mix_rgb(albedo, c_dark * 0.72, mineral_vein * 0.24)
            moss_mask = np.clip((1.0 - height_norm * 1.15) * (ao_crevice * 0.9 + concave_crevice * 0.7) * max(dirt, 0.25) * 1.35 * noise01, 0.0, 0.72)
            albedo = mix_rgb(albedo, c_moss, moss_mask)
            albedo = mix_rgb(albedo, c_light * 1.28, edge_wear * 0.55)
            albedo = mix_rgb(albedo, dirt_col, dirt_mask * 0.45)
            rough = np.clip((0.78 + (1.0 - stone_h) * 0.14 + dirt_mask * 0.08) * rough_scale, 0.52, 0.98)
            metal = np.zeros(n, dtype=np.float32)
            return np.clip(albedo, 0.0, 1.0), rough, metal, stone_h
        # concrete
        c_base = srgb_hex_or_rgb(params.get("base_color", "#84827d"))
        pits = np.clip((0.28 - noise_hi01) * 3.5, 0.0, 1.0)
        albedo = mix_rgb(c_base * 0.78, c_base * 1.08, noise01 * 0.7 + rid_lo * 0.3)
        albedo = mix_rgb(albedo, c_base * 0.55, pits * 0.6)
        albedo = mix_rgb(albedo, dirt_col, dirt_mask * 0.58)
        rough = np.clip((0.78 + pits * 0.14 + dirt_mask * 0.1) * rough_scale, 0.55, 0.98)
        metal = np.zeros(n, dtype=np.float32)
        h = np.clip(0.55 + fbm_hi * 0.18 - pits * 0.25, 0.0, 1.0)
        return np.clip(albedo, 0.0, 1.0), rough, metal, h

    if preset == "leather":
        # Optional multi-hue book/leather palette variation driven deterministically per part_id
        c_base = srgb_hex_or_rgb(params.get("base_color", "#4f2c1a"))
        c_wear = srgb_hex_or_rgb(params.get("accent_color", "#855233"))
        if params.get("vary_palette", False):
            palette = np.array(
                [
                    [0.36, 0.14, 0.12],  # antique burgundy
                    [0.14, 0.24, 0.17],  # deep forest green
                    [0.15, 0.20, 0.32],  # muted navy
                    [0.44, 0.29, 0.14],  # saddle tan
                    [0.29, 0.19, 0.14],  # dark umber
                    [0.46, 0.38, 0.20],  # faded ochre
                ],
                dtype=np.float32,
            )
            c_part = palette[np.mod(part_id, len(palette))]
            albedo_base = c_part
        else:
            albedo_base = c_base
        pebble = np.clip(1.0 - wor_lo * 1.25, 0.0, 1.0)
        albedo = mix_rgb(albedo_base * 0.85, albedo_base * 1.15, noise01 * 0.6 + pebble * 0.4)
        albedo = mix_rgb(albedo, c_wear, edge_wear * 0.45)
        albedo = mix_rgb(albedo, dirt_col, dirt_mask * 0.42)
        rough = np.clip((0.52 + (1.0 - pebble) * 0.20 - edge_wear * 0.15 + dirt_mask * 0.12) * rough_scale, 0.28, 0.92)
        metal = np.zeros(n, dtype=np.float32)
        h = np.clip(pebble * 0.65 + noise_hi01 * 0.35, 0.0, 1.0)
        return np.clip(albedo, 0.0, 1.0), rough, metal, h

    if preset == "fabric":
        c_base = srgb_hex_or_rgb(params.get("base_color", "#5f5a4f"))
        c_alt = srgb_hex_or_rgb(params.get("accent_color", "#777062"))
        wx = np.sin((world_pos[:, 0] + world_pos[:, 2]) * 180.0 * grain_scale) * 0.5 + 0.5
        wy = np.sin((world_pos[:, 1] + world_pos[:, 2] * 0.7) * 180.0 * grain_scale) * 0.5 + 0.5
        weave = np.clip((wx * 0.5 + wy * 0.5), 0.0, 1.0)
        albedo = mix_rgb(c_base, c_alt, weave * 0.6 + noise01 * 0.4)
        albedo = np.clip(albedo * (1.0 + p_tint[:, None] * 0.12), 0.0, 1.0)
        albedo = mix_rgb(albedo, dirt_col, dirt_mask * 0.42)
        rough = np.clip((0.86 + (1.0 - weave) * 0.10) * rough_scale, 0.65, 0.99)
        metal = np.zeros(n, dtype=np.float32)
        h = np.clip(weave * 0.7 + noise_hi01 * 0.3, 0.0, 1.0)
        return np.clip(albedo, 0.0, 1.0), rough, metal, h

    # Fallback neutral matte stone
    c_base = srgb_hex_or_rgb(params.get("base_color", "#7f7f7f"))
    albedo = mix_rgb(c_base * 0.85, c_base * 1.1, noise01)
    albedo = mix_rgb(albedo, dirt_col, dirt_mask * 0.5)
    return albedo, np.full(n, 0.75, dtype=np.float32), np.zeros(n, dtype=np.float32), noise01


def _resolve_material_spec(
    slot: str,
    overrides: dict[str, MaterialOverride],
    *,
    strict: bool = True,
) -> tuple[str, dict, CompiledMaterialIR | None]:
    """Resolve a material slot to (preset_name, merged_params, optional CompiledMaterialIR).

    Raises MaterialGraphError when `strict=True` and the preset is unknown or custom graph is invalid.
    """
    ov = overrides.get(slot)
    if ov is not None and ov.graph is not None:
        ir = compile_material_graph(ov.graph)
        return f"custom:{slot}", dict(ov.params), ir

    preset = ov.preset if ov is not None else slot
    if preset in GRAPH_PRESET_FACTORIES:
        factory, _desc, defaults = GRAPH_PRESET_FACTORIES[preset]
        merged = dict(defaults)
        if ov is not None:
            merged.update(ov.params)
        ir = compile_material_graph(factory(merged))
        return preset, merged, ir

    if preset in registry.materials:
        mdef = registry.materials[preset]
        merged = dict(mdef.default_params)
        if ov is not None:
            merged.update(ov.params)
        return preset, merged, None

    if strict:
        known = sorted(set(registry.materials.keys()) | set(GRAPH_PRESET_FACTORIES.keys()))
        raise MaterialGraphError(
            f"Unknown material preset {preset!r} for slot {slot!r}. "
            f"Provide a valid preset ({', '.join(known)}) or define `materials.{slot}.graph`."
        )
    fallback = "aged_wood"
    merged = dict(registry.materials[fallback].default_params) if fallback in registry.materials else {}
    return fallback, merged, None


def _eval_compiled_ir(
    ir: CompiledMaterialIR,
    *,
    world_pos: np.ndarray,
    uv: np.ndarray,
    world_normal: np.ndarray,
    slope: np.ndarray,
    height: np.ndarray,
    curvature: np.ndarray,
    geo_ao: np.ndarray,
    part_seed: np.ndarray,
    flow_map: np.ndarray | None,
    backend: str,
    seed: int,
) -> MaterialEvalResult:
    ctx = get_wgpu_context(backend)
    if ctx is not None:
        try:
            return evaluate_material_graph_wgpu(
                ctx,
                ir,
                world_pos=world_pos,
                uv=uv,
                world_normal=world_normal,
                slope=slope,
                height=height,
                curvature=curvature,
                geo_ao=geo_ao,
                part_seed=part_seed,
                flow_map=flow_map,
                seed=seed,
            )
        except Exception:
            pass
    return evaluate_material_graph_cpu(
        ir,
        world_pos=world_pos,
        uv=uv,
        world_normal=world_normal,
        slope=slope,
        height=height,
        curvature=curvature,
        geo_ao=geo_ao,
        part_seed=part_seed,
        flow_map=flow_map,
        seed=seed,
    )


def _is_special_render_class(ir: CompiledMaterialIR | None) -> bool:
    if ir is None:
        return False
    return (
        ir.alpha_mode != "OPAQUE"
        or ir.double_sided
        or ir.transmission > 0.0
        or ir.emissive_strength > 0.0
    )


def _bake_single_ir_atlas(
    name: str,
    ir: CompiledMaterialIR,
    surface: SurfaceBuffers,
    part_ids: list[int],
    *,
    padding_px: int = 12,
    backend: str = "auto",
    seed: int = 42,
) -> PBRTextureSet:
    """Bake one dedicated material (MASK, BLEND/glass, emissive, etc.) on the scene's surface buffers."""
    h = w = surface.size
    cov = surface.coverage & np.isin(surface.part_id, part_ids)
    if not np.any(cov):
        cov = surface.coverage
    ys, xs = np.nonzero(cov)
    n_occ = len(ys)

    albedo_img = np.zeros((h, w, 3), dtype=np.float32)
    alpha_img = np.zeros((h, w), dtype=np.float32) if ir.alpha_mode != "OPAQUE" else np.ones((h, w), dtype=np.float32)
    rough_img = np.full((h, w), 0.65, dtype=np.float32)
    metal_img = np.zeros((h, w), dtype=np.float32)
    height_img = np.full((h, w), 0.5, dtype=np.float32)
    emissive_img = np.zeros((h, w, 3), dtype=np.float32)
    backend_used = surface.backend_used

    if n_occ > 0:
        uv_g = surface.uv_coords if surface.uv_coords is not None else np.zeros((h, w, 2), dtype=np.float32)
        slp_g = surface.slope if surface.slope is not None else np.clip(1.0 - np.clip(surface.world_normal[:, :, 1], 0.0, 1.0), 0.0, 1.0)
        flow_v = surface.flow_map[ys, xs] if surface.flow_map is not None else None
        pseed = _part_jitter(surface.part_id[ys, xs], seed)

        ev = _eval_compiled_ir(
            ir,
            world_pos=surface.world_pos[ys, xs],
            uv=uv_g[ys, xs],
            world_normal=surface.world_normal[ys, xs],
            slope=slp_g[ys, xs],
            height=surface.height[ys, xs],
            curvature=surface.curvature[ys, xs],
            geo_ao=surface.geo_ao[ys, xs],
            part_seed=pseed,
            flow_map=flow_v,
            backend=backend,
            seed=seed,
        )
        backend_used = ev.backend_used
        albedo_img[ys, xs] = ev.base_color
        alpha_img[ys, xs] = ev.alpha
        rough_img[ys, xs] = ev.roughness
        metal_img[ys, xs] = ev.metallic
        height_img[ys, xs] = ev.height
        emissive_img[ys, xs] = ev.emissive

    # For MASK/BLEND alpha-cutout cards, dilate RGB/Normal/ORM from opaque foreground pixels so mip edges stay green/colored (no black halo!)
    color_mask = (cov & (alpha_img > 0.1)) if ir.alpha_mode == "MASK" else cov
    if not np.any(color_mask):
        color_mask = cov
    jfa = surface.jfa_seeds if np.array_equal(color_mask, surface.coverage) else None

    h_dil = dilate_rgba_or_float(height_img, color_mask, iterations=max(4, padding_px), jfa_seeds=jfa, backend=backend)
    micro_ao = cavity_from_height(h_dil, radius=2)
    geo_ao_dil = dilate_rgba_or_float(surface.geo_ao, color_mask, iterations=max(4, padding_px), jfa_seeds=jfa, backend=backend)
    combined_ao = np.clip(geo_ao_dil * micro_ao, 0.12, 1.0)
    normal_u8 = normal_from_height(h_dil, strength=ir.normal_strength, wrap=False)
    normal_u8 = dilate_rgba_or_float(normal_u8, color_mask, iterations=max(4, padding_px), jfa_seeds=jfa, backend=backend)

    alb_rgb_u8 = np.clip(np.round(albedo_img * 255.0), 0, 255).astype(np.uint8)
    alb_rgb_u8 = dilate_rgba_or_float(alb_rgb_u8, color_mask, iterations=max(4, padding_px), jfa_seeds=jfa, backend=backend)
    if ir.alpha_mode != "OPAQUE":
        a_u8 = np.clip(np.round(alpha_img * 255.0), 0, 255).astype(np.uint8)
        if ir.alpha_mode == "BLEND":
            a_u8 = dilate_rgba_or_float(a_u8, cov, iterations=max(4, padding_px), jfa_seeds=jfa, backend=backend)
        base_out = np.concatenate([alb_rgb_u8, a_u8[:, :, None]], axis=2)
    else:
        base_out = alb_rgb_u8

    orm_u8 = np.clip(np.round(np.stack([combined_ao, rough_img, metal_img], axis=2) * 255.0), 0, 255).astype(np.uint8)
    orm_u8 = dilate_rgba_or_float(orm_u8, color_mask, iterations=max(4, padding_px), jfa_seeds=jfa, backend=backend)

    em_u8 = None
    if ir.emissive_strength > 0.0 and np.any(emissive_img > 1e-4):
        em_u8 = np.clip(np.round(emissive_img * 255.0), 0, 255).astype(np.uint8)
        em_u8 = dilate_rgba_or_float(em_u8, color_mask, iterations=max(4, padding_px), jfa_seeds=jfa, backend=backend)

    return PBRTextureSet(
        size=h,
        base_color=base_out,
        orm=orm_u8,
        normal=normal_u8,
        height=h_dil.astype(np.float32),
        backend_used=backend_used,
        name=name,
        emissive=em_u8,
        alpha_mode=ir.alpha_mode,
        alpha_cutoff=ir.alpha_cutoff,
        double_sided=ir.double_sided,
        emissive_strength=ir.emissive_strength if em_u8 is not None else 0.0,
        transmission_factor=ir.transmission,
        ior=ir.ior,
    )


def bake_material_card_standalone(
    slot: str,
    material_overrides: dict[str, MaterialOverride],
    *,
    size: int = 512,
    backend: str = "auto",
    seed: int = 42,
    strict: bool = True,
) -> PBRTextureSet:
    """Bake a standalone 2D UV [0, 1]^2 PBR texture set (ideal for instanced foliage leaf cards or world_tile)."""
    preset, params, ir = _resolve_material_spec(slot, material_overrides, strict=strict)
    if ir is None:
        return bake_tileable_material(preset, size=size, params=params, seed=seed, strict=strict)

    u = (np.arange(size, dtype=np.float32) + 0.5) / float(size)
    v = 1.0 - (np.arange(size, dtype=np.float32) + 0.5) / float(size)
    gu, gv = np.meshgrid(u, v)
    uv = np.stack([gu, gv], axis=-1).reshape(-1, 2)
    n = size * size
    # Doubly-periodic torus coordinates for seamless tiling on world-pos driven graphs
    wpos = np.stack(
        [
            np.sin(uv[:, 0] * (2.0 * np.pi)) * 0.35,
            np.sin(uv[:, 1] * (2.0 * np.pi)) * 0.35,
            (np.cos(uv[:, 0] * (2.0 * np.pi)) + np.cos(uv[:, 1] * (2.0 * np.pi))) * 0.25,
        ],
        axis=1,
    ).astype(np.float32)
    wnrm = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (n, 1))
    ev = _eval_compiled_ir(
        ir,
        world_pos=wpos,
        uv=uv,
        world_normal=wnrm,
        slope=np.zeros(n, dtype=np.float32),
        height=np.full(n, 0.55, dtype=np.float32),
        curvature=np.zeros(n, dtype=np.float32),
        geo_ao=np.ones(n, dtype=np.float32),
        part_seed=np.zeros(n, dtype=np.float32),
        flow_map=np.zeros(n, dtype=np.float32),
        backend=backend,
        seed=seed,
    )
    alb = ev.base_color.reshape(size, size, 3)
    alp = ev.alpha.reshape(size, size)
    rgh = ev.roughness.reshape(size, size)
    met = ev.metallic.reshape(size, size)
    hgt = ev.height.reshape(size, size)
    emi = ev.emissive.reshape(size, size, 3)

    if ir.alpha_mode == "MASK":
        fg = alp > 0.1
        alb_u8 = np.clip(np.round(alb * 255.0), 0, 255).astype(np.uint8)
        alb_u8 = dilate_rgba_or_float(alb_u8, fg, iterations=12, backend=backend)
        h_dil = dilate_rgba_or_float(hgt, fg, iterations=12, backend=backend)
        a_u8 = np.clip(np.round(alp * 255.0), 0, 255).astype(np.uint8)
        base_out = np.concatenate([alb_u8, a_u8[:, :, None]], axis=2)
        nrm_u8 = normal_from_height(h_dil, strength=ir.normal_strength, wrap=False)
        nrm_u8 = dilate_rgba_or_float(nrm_u8, fg, iterations=12, backend=backend)
        ao_img = cavity_from_height(h_dil, radius=2)
        orm_u8 = np.clip(np.round(np.stack([ao_img, rgh, met], axis=2) * 255.0), 0, 255).astype(np.uint8)
        orm_u8 = dilate_rgba_or_float(orm_u8, fg, iterations=12, backend=backend)
    else:
        alb_u8 = np.clip(np.round(alb * 255.0), 0, 255).astype(np.uint8)
        if ir.alpha_mode == "BLEND":
            a_u8 = np.clip(np.round(alp * 255.0), 0, 255).astype(np.uint8)
            base_out = np.concatenate([alb_u8, a_u8[:, :, None]], axis=2)
        else:
            base_out = alb_u8
        h_dil = hgt
        ao_img = cavity_from_height(h_dil, radius=2)
        nrm_u8 = normal_from_height(h_dil, strength=ir.normal_strength, wrap=(ir.alpha_mode == "OPAQUE"))
        orm_u8 = np.clip(np.round(np.stack([ao_img, rgh, met], axis=2) * 255.0), 0, 255).astype(np.uint8)

    em_u8 = None
    if ir.emissive_strength > 0.0 and np.any(emi > 1e-4):
        em_u8 = np.clip(np.round(emi * 255.0), 0, 255).astype(np.uint8)

    return PBRTextureSet(
        size=size,
        base_color=base_out,
        orm=orm_u8,
        normal=nrm_u8,
        height=h_dil.astype(np.float32),
        backend_used=ev.backend_used,
        name=slot,
        emissive=em_u8,
        alpha_mode=ir.alpha_mode,
        alpha_cutoff=ir.alpha_cutoff,
        double_sided=ir.double_sided,
        emissive_strength=ir.emissive_strength if em_u8 is not None else 0.0,
        transmission_factor=ir.transmission,
        ior=ir.ior,
        wrap_repeat=(ir.alpha_mode == "OPAQUE"),
    )


def bake_scene_material_atlas(
    scene: CompiledScene,
    surface: SurfaceBuffers,
    material_overrides: dict[str, MaterialOverride],
    *,
    padding_px: int = 12,
    backend: str = "auto",
    seed: int = 42,
    strict: bool = True,
    slots_filter: set[str] | None = None,
) -> PBRTextureSet:
    """Synthesize a unified opaque atlas PBRTextureSet across selected parts using baked 3D G-Buffer + GeoAO."""
    h = w = surface.size
    pid_to_slot = {cp.part_id: cp.material_slot for cp in scene.parts}
    if slots_filter is not None:
        keep_pids = [cp.part_id for cp in scene.parts if cp.material_slot in slots_filter]
        cov = surface.coverage & np.isin(surface.part_id, keep_pids)
    else:
        cov = surface.coverage
    ys, xs = np.nonzero(cov)
    n_occ = len(ys)

    albedo_img = np.full((h, w, 3), 0.32, dtype=np.float32)
    rough_img = np.full((h, w), 0.75, dtype=np.float32)
    metal_img = np.zeros((h, w), dtype=np.float32)
    height_img = np.full((h, w), 0.5, dtype=np.float32)

    backend_used = surface.backend_used
    if n_occ > 0:
        wpos = surface.world_pos[ys, xs]
        wnrm = surface.world_normal[ys, xs]
        hnorm = surface.height[ys, xs]
        curv = surface.curvature[ys, xs]
        gao = surface.geo_ao[ys, xs]
        pids = surface.part_id[ys, xs]
        uv_g = surface.uv_coords[ys, xs] if surface.uv_coords is not None else np.zeros((n_occ, 2), dtype=np.float32)
        slp = surface.slope[ys, xs] if surface.slope is not None else np.clip(1.0 - np.clip(wnrm[:, 1], 0.0, 1.0), 0.0, 1.0)
        flow_v = surface.flow_map[ys, xs] if surface.flow_map is not None else None

        # Pre-resolve every active slot strictly upfront
        slot_groups: dict[str, list[int]] = {}
        for p_id in np.unique(pids):
            slot = pid_to_slot.get(int(p_id), "aged_wood")
            slot_groups.setdefault(slot, []).append(int(p_id))

        resolved_slots = {
            slot: _resolve_material_spec(slot, material_overrides, strict=strict)
            for slot in slot_groups
        }

        needs_classic_noise = any(ir is None for _, _, ir in resolved_slots.values())
        fbm_lo = wor_lo = rid_lo = fbm_hi = None
        if needs_classic_noise:
            ctx = get_wgpu_context(backend)
            fbm_lo, wor_lo, rid_lo, n_back = eval_noise_3d_wgpu_or_cpu(ctx, wpos, scale=4.2, octaves=4, seed=seed)
            fbm_hi, _wor_hi, _rid_hi, _ = eval_noise_3d_wgpu_or_cpu(ctx, wpos, scale=18.5, octaves=3, seed=seed + 557)
            if "wgpu" in n_back and "wgpu" not in backend_used:
                backend_used = n_back

        occ_alb = np.zeros((n_occ, 3), dtype=np.float32)
        occ_rgh = np.full(n_occ, 0.75, dtype=np.float32)
        occ_met = np.zeros(n_occ, dtype=np.float32)
        occ_hgt = np.full(n_occ, 0.5, dtype=np.float32)

        for slot, p_list in slot_groups.items():
            mask = np.isin(pids, p_list)
            preset, params, ir = resolved_slots[slot]
            if ir is not None:
                ev = _eval_compiled_ir(
                    ir,
                    world_pos=wpos[mask],
                    uv=uv_g[mask],
                    world_normal=wnrm[mask],
                    slope=slp[mask],
                    height=hnorm[mask],
                    curvature=curv[mask],
                    geo_ao=gao[mask],
                    part_seed=_part_jitter(pids[mask], seed),
                    flow_map=flow_v[mask] if flow_v is not None else None,
                    backend=backend,
                    seed=seed,
                )
                occ_alb[mask] = ev.base_color
                occ_rgh[mask] = ev.roughness
                occ_met[mask] = ev.metallic
                occ_hgt[mask] = ev.height
                if "wgpu" in ev.backend_used and "wgpu" not in backend_used:
                    backend_used = ev.backend_used
            else:
                assert fbm_lo is not None and wor_lo is not None and rid_lo is not None and fbm_hi is not None
                a, r, m, hv = _eval_preset_3d(
                    preset=preset,
                    params=params,
                    world_pos=wpos[mask],
                    height_norm=hnorm[mask],
                    curvature=curv[mask],
                    geo_ao=gao[mask],
                    part_id=pids[mask],
                    fbm_lo=fbm_lo[mask],
                    wor_lo=wor_lo[mask],
                    rid_lo=rid_lo[mask],
                    fbm_hi=fbm_hi[mask],
                    seed=seed,
                )
                occ_alb[mask] = a
                occ_rgh[mask] = r
                occ_met[mask] = m
                occ_hgt[mask] = hv

        albedo_img[ys, xs] = occ_alb
        rough_img[ys, xs] = occ_rgh
        metal_img[ys, xs] = occ_met
        height_img[ys, xs] = occ_hgt

    # Compute micro cavity from synthesized height and combine with real 3D geometric AO
    jfa = surface.jfa_seeds if slots_filter is None else None
    height_dilated = dilate_rgba_or_float(height_img, cov, iterations=max(4, padding_px), jfa_seeds=jfa, backend=backend)
    micro_ao = cavity_from_height(height_dilated, radius=2)
    geo_ao_dil = dilate_rgba_or_float(surface.geo_ao, cov, iterations=max(4, padding_px), jfa_seeds=jfa, backend=backend)
    combined_ao = np.clip(geo_ao_dil * micro_ao, 0.05, 1.0)

    normal_u8 = normal_from_height(height_dilated, strength=2.6, wrap=False)
    normal_u8 = dilate_rgba_or_float(normal_u8, cov, iterations=max(4, padding_px), jfa_seeds=jfa, backend=backend)

    alb_u8 = np.clip(np.round(albedo_img * 255.0), 0, 255).astype(np.uint8)
    alb_u8 = dilate_rgba_or_float(alb_u8, cov, iterations=max(4, padding_px), jfa_seeds=jfa, backend=backend)

    orm_f = np.stack([combined_ao, rough_img, metal_img], axis=2)
    orm_u8 = np.clip(np.round(orm_f * 255.0), 0, 255).astype(np.uint8)
    orm_u8 = dilate_rgba_or_float(orm_u8, cov, iterations=max(4, padding_px), jfa_seeds=jfa, backend=backend)

    return PBRTextureSet(
        size=h,
        base_color=alb_u8,
        orm=orm_u8,
        normal=normal_u8,
        height=height_dilated.astype(np.float32),
        backend_used=backend_used,
        name=f"{scene.name}_opaque",
    )


def bake_scene_materials(
    scene: CompiledScene,
    surface: SurfaceBuffers | None,
    material_overrides: dict[str, MaterialOverride],
    *,
    texture_size: int = 1024,
    padding_px: int = 12,
    backend: str = "auto",
    seed: int = 42,
    strict: bool = True,
) -> MaterialBundle:
    """Multi-material scene baker supporting OPAQUE atlases, MASK/BLEND/Emissive classes, instances, and multi-material world_tile."""
    # Collect all slots from parts AND compiled instances
    part_slots = [cp.material_slot for cp in scene.parts]
    inst_list = getattr(scene, "instances", [])
    inst_slots = [ci.material_slot for ci in inst_list]
    all_slots = sorted(set(part_slots) | set(inst_slots))
    if not all_slots:
        all_slots = ["aged_wood"]

    # Validate & resolve EVERY referenced slot strictly upfront!
    resolved: dict[str, tuple[str, dict, CompiledMaterialIR | None]] = {
        s: _resolve_material_spec(s, material_overrides, strict=strict)
        for s in all_slots
    }

    materials: list[PBRTextureSet] = []
    slot_to_mat: dict[str, int] = {}
    inst_to_mat: dict[str, int] = {}

    if surface is None:
        # World-tile mode: EVERY distinct material slot gets its own seamless tileable PBRTextureSet!
        for s in all_slots:
            tex = bake_material_card_standalone(
                s,
                material_overrides,
                size=texture_size,
                backend=backend,
                seed=seed,
                strict=strict,
            )
            tex.name = s
            slot_to_mat[s] = len(materials)
            materials.append(tex)
    else:
        # Partition part slots into unified OPAQUE atlas vs dedicated special render classes
        opaque_slots: set[str] = set()
        special_slots: list[str] = []
        for s in sorted(set(part_slots)):
            _p, _par, ir = resolved[s]
            if _is_special_render_class(ir):
                special_slots.append(s)
            else:
                opaque_slots.add(s)

        if opaque_slots:
            opaque_tex = bake_scene_material_atlas(
                scene,
                surface,
                material_overrides,
                padding_px=padding_px,
                backend=backend,
                seed=seed,
                strict=strict,
                slots_filter=opaque_slots if special_slots else None,
            )
            mat_i = len(materials)
            materials.append(opaque_tex)
            for s in opaque_slots:
                slot_to_mat[s] = mat_i

        for s in special_slots:
            _p, _par, ir = resolved[s]
            assert ir is not None
            pids = [cp.part_id for cp in scene.parts if cp.material_slot == s]
            spec_tex = _bake_single_ir_atlas(
                s,
                ir,
                surface,
                pids,
                padding_px=padding_px,
                backend=backend,
                seed=seed,
            )
            slot_to_mat[s] = len(materials)
            materials.append(spec_tex)

    # Bake dedicated high-density prototype textures for any InstanceCollections
    inst_cache: dict[str, int] = {}
    for ci in inst_list:
        s = ci.material_slot
        if s in inst_cache:
            inst_to_mat[ci.name] = inst_cache[s]
            continue
        proto_size = min(texture_size, 512)
        tex = bake_material_card_standalone(
            s,
            material_overrides,
            size=proto_size,
            backend=backend,
            seed=seed,
            strict=strict,
        )
        tex.name = f"inst_{s}"
        idx = len(materials)
        materials.append(tex)
        inst_cache[s] = idx
        inst_to_mat[ci.name] = idx
        if s not in slot_to_mat:
            slot_to_mat[s] = idx

    used_backend = next((m.backend_used for m in materials if "wgpu" in m.backend_used), materials[0].backend_used if materials else "cpu")
    return MaterialBundle(
        materials=materials,
        slot_to_mat_index=slot_to_mat,
        instance_to_mat_index=inst_to_mat,
        backend_used=used_backend,
    )


def bake_tileable_material(
    preset: str,
    size: int = 512,
    params: dict | None = None,
    seed: int = 42,
    strict: bool = False,
) -> PBRTextureSet:
    """Generate a strictly seamless wrapped-lattice 2D tileable PBR material (for world_tile mode)."""
    if preset in GRAPH_PRESET_FACTORIES:
        return bake_material_card_standalone(
            preset,
            {preset: MaterialOverride(preset=preset, params=dict(params or {}))},
            size=size,
            backend="auto",
            seed=seed,
            strict=strict,
        )
    if strict and preset not in registry.materials:
        raise MaterialGraphError(f"Unknown material preset {preset!r}")

    p = dict(params or {})
    if preset in registry.materials:
        merged = dict(registry.materials[preset].default_params)
        merged.update(p)
        p = merged

    # Tileable wrapped noise layers (all border derivatives match cleanly!)
    f_lo = fbm_2d_tile(size, 4, 4, octaves=4, seed=seed) * 2.0 - 1.0
    f_hi = fbm_2d_tile(size, 12, 12, octaves=3, seed=seed + 71) * 2.0 - 1.0
    w_f1, _w_edge = worley_2d_tile(size, cells=8, seed=seed + 193)
    rid = 1.0 - np.abs(f_lo)

    # Strictly doubly-periodic (torus-mapped) synthetic world coords: f(0,y)==f(1,y) and f(x,0)==f(x,1)
    xs = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    gx, gy = np.meshgrid(xs, xs)
    fake_pos = np.stack(
        [
            np.sin(gx * (2.0 * np.pi)) * 0.35,
            np.sin(gy * (2.0 * np.pi)) * 0.35,
            (np.cos(gx * (2.0 * np.pi)) + np.cos(gy * (2.0 * np.pi))) * 0.25,
        ],
        axis=2,
    ).reshape(-1, 3)

    n = size * size
    alb, rgh, met, hgt = _eval_preset_3d(
        preset=preset,
        params=p,
        world_pos=fake_pos,
        height_norm=np.full(n, 0.55, dtype=np.float32),
        curvature=np.zeros(n, dtype=np.float32),
        geo_ao=np.ones(n, dtype=np.float32),
        part_id=np.ones(n, dtype=np.int32),
        fbm_lo=f_lo.ravel(),
        wor_lo=w_f1.ravel(),
        rid_lo=rid.ravel(),
        fbm_hi=f_hi.ravel(),
        seed=seed,
    )
    h_img = hgt.reshape(size, size)
    ao_img = cavity_from_height(h_img, radius=2)
    nrm_u8 = normal_from_height(h_img, strength=2.4, wrap=True)
    alb_u8 = np.clip(np.round(alb.reshape(size, size, 3) * 255.0), 0, 255).astype(np.uint8)
    orm_u8 = np.clip(
        np.round(np.stack([ao_img, rgh.reshape(size, size), met.reshape(size, size)], axis=2) * 255.0),
        0,
        255,
    ).astype(np.uint8)
    return PBRTextureSet(size=size, base_color=alb_u8, orm=orm_u8, normal=nrm_u8, height=h_img, backend_used="cpu-tile")


_DEFAULT_MATERIALS = [
    MaterialDef("aged_wood", "Weathered timber with grain rings, plank variation, edge wear, and crevice dirt.", {"base_color": "#6e492c", "base_color_dark": "#3a2516", "accent_color": "#947353", "wear_amount": 0.45, "dirt_amount": 0.38, "roughness_scale": 1.0, "grain_scale": 1.0}, bake_tileable_material),
    MaterialDef("clean_wood", "Finished warm hardwood for furniture (tables, chairs, bookshelves).", {"base_color": "#a57243", "base_color_dark": "#6d4525", "wear_amount": 0.25, "dirt_amount": 0.16, "roughness_scale": 0.95, "grain_scale": 1.0}, bake_tileable_material),
    MaterialDef("painted_wood", "Painted timber with worn/chipped edges exposing raw wood underneath.", {"base_color": "#4c6b5a", "accent_color": "#6b472b", "wear_amount": 0.55, "dirt_amount": 0.32, "roughness_scale": 1.0, "grain_scale": 1.0}, bake_tileable_material),
    MaterialDef("stone", "Natural carved/fractured stone with strata, cellular pitting, and crevice moss.", {"base_color": "#7c7972", "base_color_dark": "#484744", "accent_color": "#435232", "wear_amount": 0.40, "dirt_amount": 0.36, "roughness_scale": 1.0}, bake_tileable_material),
    MaterialDef("concrete", "Poured matte concrete with subtle air pits and base grime.", {"base_color": "#84827d", "wear_amount": 0.30, "dirt_amount": 0.35, "roughness_scale": 1.0}, bake_tileable_material),
    MaterialDef("rusted_metal", "Aged wrought iron with orange-brown rust patches in crevices and worn bright edges.", {"base_color": "#46494e", "accent_color": "#542712", "wear_amount": 0.55, "dirt_amount": 0.30, "roughness_scale": 1.0}, bake_tileable_material),
    MaterialDef("brushed_metal", "Directional satin brushed steel/aluminum.", {"base_color": "#9aa0a8", "wear_amount": 0.25, "dirt_amount": 0.18, "roughness_scale": 1.0}, bake_tileable_material),
    MaterialDef("painted_metal", "Powder-coated/painted metal with chipped bare-metal edge wear.", {"base_color": "#3b5166", "accent_color": "#8f959c", "wear_amount": 0.55, "dirt_amount": 0.28, "roughness_scale": 1.0}, bake_tileable_material),
    MaterialDef("leather", "Pebbled saddle leather with burnished worn edges.", {"base_color": "#54301d", "accent_color": "#8a5636", "wear_amount": 0.48, "dirt_amount": 0.26, "roughness_scale": 1.0}, bake_tileable_material),
    MaterialDef("fabric", "Woven matte linen/upholstery fabric.", {"base_color": "#696052", "accent_color": "#807563", "wear_amount": 0.25, "dirt_amount": 0.20, "roughness_scale": 1.0, "grain_scale": 1.0}, bake_tileable_material),
] + [
    MaterialDef(name, desc, dict(defaults), bake_tileable_material)
    for name, (_fn, desc, defaults) in GRAPH_PRESET_FACTORIES.items()
]


def register_default_materials() -> None:
    for m in _DEFAULT_MATERIALS:
        registry.register_material(m)
