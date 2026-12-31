"""Unit tests for PBR materials: tileability, normal +Y, ORM packing, dilation, wgpu vs cpu parity."""

from __future__ import annotations

import numpy as np

from assetforge.baking.dilation import dilate_rgba_or_float
from assetforge.baking.surface_baker import bake_surface_buffers
from assetforge.core.registry import registry
from assetforge.geometry.primitives import make_beveled_box
from assetforge.materials.library import bake_scene_material_atlas, bake_tileable_material
from assetforge.pipeline import bootstrap_engine
from assetforge.scene.scene import Part, Scene, compile_scene

bootstrap_engine()


def test_all_10_tileable_materials_ranges_normals_and_tileability() -> None:
    assert len(registry.materials) >= 18
    classic_10 = [
        "aged_wood", "clean_wood", "painted_wood", "stone", "concrete",
        "rusted_metal", "brushed_metal", "painted_metal", "leather", "fabric",
    ]
    for preset in classic_10:
        assert preset in registry.materials
        tex = bake_tileable_material(preset, size=256, seed=42)
        assert tex.base_color.shape == (256, 256, 3)
        assert tex.orm.shape == (256, 256, 3)
        assert tex.normal.shape == (256, 256, 3)
        assert tex.base_color.dtype == np.uint8
        assert np.all(np.isfinite(tex.height))

        # OpenGL +Y tangent-space normal must point outward (Z/B channel > 128)
        assert float(np.mean(tex.normal[:, :, 2])) > 200.0
        assert float(np.min(tex.normal[:, :, 2])) > 128.0

        # Seamless wrap check: left/right & top/bottom height delta should match interior delta scale
        h = tex.height
        seam_x = float(np.mean(np.abs(h[:, 0] - h[:, -1])))
        interior_x = float(np.mean(np.abs(h[:, 128] - h[:, 127])))
        seam_y = float(np.mean(np.abs(h[0, :] - h[-1, :])))
        interior_y = float(np.mean(np.abs(h[128, :] - h[127, :])))
        assert seam_x < max(interior_x * 3.5, 0.12), f"{preset} horizontal seam discontinuity"
        assert seam_y < max(interior_y * 3.5, 0.12), f"{preset} vertical seam discontinuity"

        # Metallic check: metals have metallic channel > 0.25 on mean or max
        if preset in ("rusted_metal", "brushed_metal"):
            assert float(np.max(tex.orm[:, :, 2])) > 100.0
        elif preset in ("aged_wood", "clean_wood", "stone", "concrete", "fabric", "leather"):
            assert float(np.max(tex.orm[:, :, 2])) == 0.0


def test_dilation_expands_island_coverage() -> None:
    mask = np.zeros((64, 64), dtype=bool)
    mask[24:40, 24:40] = True
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[mask] = [180, 120, 60]
    dil = dilate_rgba_or_float(img, mask, iterations=8)
    # 6 pixels outside original island must now be filled (no black gutter seam!)
    assert dil[18, 32].tolist() == [180, 120, 60]
    assert dil[45, 32].tolist() == [180, 120, 60]


def test_wgpu_and_cpu_backend_parity() -> None:
    sc = Scene(
        name="parity_box",
        parts=[
            Part(name="body", mesh=make_beveled_box((0.6, 0.6, 0.6), bevel=0.03, segments=1, base_at_zero=True), material_slot="aged_wood"),
        ],
    )
    cs = compile_scene(sc, texture_size=256, padding_px=6)

    surf_gpu = bake_surface_buffers(cs, size=256, ao_rays=16, backend="wgpu", seed=42)
    surf_cpu = bake_surface_buffers(cs, size=256, ao_rays=16, backend="cpu", seed=42)
    occ = surf_gpu.coverage
    ao_diff = float(np.mean(np.abs(surf_gpu.geo_ao[occ] - surf_cpu.geo_ao[occ])))
    assert ao_diff < 0.12, f"AO parity gap too large: {ao_diff}"

    tex_gpu = bake_scene_material_atlas(cs, surf_gpu, {}, padding_px=6, backend="wgpu", seed=42)
    tex_cpu = bake_scene_material_atlas(cs, surf_cpu, {}, padding_px=6, backend="cpu", seed=42)
    alb_diff = float(np.mean(np.abs(tex_gpu.base_color.astype(np.float32) - tex_cpu.base_color.astype(np.float32))))
    assert alb_diff < 8.0, f"BaseColor parity gap too large: {alb_diff}"
    # Verify wgpu actually used a WebGPU adapter on this machine
    assert surf_gpu.backend_used.startswith("wgpu:")
