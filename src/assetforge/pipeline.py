"""End-to-end AssetForge execution pipeline orchestrating Cook -> Compile -> Validate -> Bake -> Export -> Preview."""

from __future__ import annotations

import json
import time
import tracemalloc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from assetforge.baking.surface_baker import bake_surface_buffers
from assetforge.core.cooker import CookCache, Cooker
from assetforge.core.graph import AssetGraph
from assetforge.core.types import UVMode
from assetforge.exporters.glb import export_colliders_glb, export_glb
from assetforge.exporters.obj import export_obj
from assetforge.geometry.decimate import decimate_render_mesh
from assetforge.library.catalog import register_default_catalog
from assetforge.library.parts import register_default_parts
from assetforge.materials.library import (
    bake_scene_material_atlas,
    bake_scene_materials,
    bake_tileable_material,
    register_default_materials,
)
from assetforge.nodes.register_all import register_all_nodes
from assetforge.preview.renderer import render_contact_sheet, render_hero_preview
from assetforge.preview.web_viewer import write_standalone_web_viewer
from assetforge.scene.scene import CompiledInstanceCollection, CompiledPart, CompiledScene, Scene, compile_scene
from assetforge.scene.validator import ValidationReport, validate_compiled_scene

_BOOTSTRAPPED = False


def bootstrap_engine() -> None:
    """Register all nodes, materials, parts, and catalog subgraphs exactly once."""
    global _BOOTSTRAPPED
    if _BOOTSTRAPPED:
        return
    register_default_materials()
    register_default_parts()
    register_all_nodes()
    register_default_catalog()
    _BOOTSTRAPPED = True


@dataclass
class BuildResult:
    name: str
    out_dir: Path
    scene: CompiledScene
    validation: ValidationReport
    geometry_hash: str
    files: dict[str, str] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    peak_memory_mb: float = 0.0
    bake_backend: str = "cpu"
    preview_backend: str = "cpu"

    def summary_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.validation.ok,
            "geometry_hash": self.geometry_hash,
            "triangles": self.scene.total_triangles,
            "vertices": self.scene.total_vertices,
            "parts": len(self.scene.parts),
            "colliders": len(self.scene.colliders),
            "bake_backend": self.bake_backend,
            "preview_backend": self.preview_backend,
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()},
            "files": self.files,
            "validation": self.validation.to_dict(),
        }


def run_build(
    graph: AssetGraph,
    out_dir: Path,
    *,
    formats: tuple[str, ...] = ("glb",),
    texture_size: int | None = None,
    seed: int | None = None,
    backend: str = "auto",
    preview: bool = True,
    sheet: bool = False,
    web_viewer: bool = True,
    cache: CookCache | None = None,
    dry_run_validate_only: bool = False,
) -> BuildResult:
    """Execute the full AssetForge pipeline for an AssetGraph DAG."""
    bootstrap_engine()
    if texture_size is not None or seed is not None:
        updates: dict[str, Any] = {}
        if texture_size is not None:
            updates["texture_size"] = texture_size
        if seed is not None:
            updates["seed"] = seed
        graph = graph.model_copy(update=updates)

    timings: dict[str, float] = {}
    t_total = time.perf_counter()

    # 1. Cook DAG
    t0 = time.perf_counter()
    cooker = Cooker(cache=cache)
    cook_res = cooker.cook(graph)
    raw_scene = cook_res.output
    if not isinstance(raw_scene, Scene):
        raise ValueError(f"Graph output node must produce a Scene, got {type(raw_scene).__name__}")
    timings["cook_ms"] = (time.perf_counter() - t0) * 1000.0

    # 2. Compile Tier-1 -> Tier-2 RenderMesh + UV Atlas + Colliders
    t0 = time.perf_counter()
    compiled = compile_scene(
        raw_scene,
        texture_size=graph.texture_size,
        padding_px=graph.padding_px,
        uv_unwrapper=graph.uv_unwrapper,
    )
    timings["compile_uv_ms"] = (time.perf_counter() - t0) * 1000.0

    # 3. Validate pre-export gates
    report = validate_compiled_scene(
        compiled,
        max_triangles=graph.max_triangles,
        requested_spatial_bake=(graph.uv_mode == UVMode.UNIQUE_ATLAS),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}

    # Always write recipe graph + cook trace
    recipe_path = out_dir / "recipe_graph.json"
    graph.save(recipe_path)
    files["recipe_graph"] = str(recipe_path)
    trace_path = out_dir / "cook_trace.json"
    trace_path.write_text(json.dumps(cook_res.trace_to_dict(), indent=2), encoding="utf-8")
    files["cook_trace"] = str(trace_path)

    if dry_run_validate_only or not report.ok:
        timings["total_ms"] = (time.perf_counter() - t_total) * 1000.0
        return BuildResult(
            name=compiled.name,
            out_dir=out_dir,
            scene=compiled,
            validation=report,
            geometry_hash=compiled.geometry_hash(),
            files=files,
            timings_ms=timings,
        )

    # 4. Bake 3D Surface G-Buffer + BVH Geometric AO + Synthesize Multi-Material PBR Bundle
    tracemalloc.start()
    t0 = time.perf_counter()
    if graph.uv_mode == UVMode.UNIQUE_ATLAS:
        surf = bake_surface_buffers(
            compiled,
            size=graph.texture_size,
            ao_rays=graph.ao_rays,
            backend=backend,
            seed=graph.seed,
            padding_px=graph.padding_px,
        )
        timings["surface_bake_ms"] = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        tex_bundle = bake_scene_materials(
            compiled,
            surf,
            graph.materials,
            texture_size=graph.texture_size,
            padding_px=graph.padding_px,
            backend=backend,
            seed=graph.seed,
            strict=graph.strict_materials,
        )
        timings["material_ms"] = (time.perf_counter() - t1) * 1000.0
    else:
        # Multi-material world-tile seamless swatches (every distinct slot gets its own tileable PBR set!)
        tex_bundle = bake_scene_materials(
            compiled,
            None,
            graph.materials,
            texture_size=graph.texture_size,
            padding_px=graph.padding_px,
            backend=backend,
            seed=graph.seed,
            strict=graph.strict_materials,
        )
        timings["surface_bake_ms"] = 0.0
        timings["material_ms"] = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # 5. Export GLB / OBJ / Colliders / PNGs
    t0 = time.perf_counter()
    glb_path = None
    fmts = {f.strip().lower() for f in formats}
    if "glb" in fmts:
        glb_path = export_glb(
            compiled,
            tex_bundle,
            out_dir / f"{compiled.name}.glb",
            expand_instances=graph.expand_instances,
        )
        files["glb"] = str(glb_path)
        # Optional multi-LOD GLB generation sharing LOD0 PBR textures via seam-preserving QEM
        if graph.lod_levels:
            for lod_i, ratio in enumerate(graph.lod_levels):
                if ratio >= 0.999:
                    lod_scene = compiled
                else:
                    dec_parts = [
                        CompiledPart(
                            name=cp.name,
                            part_id=cp.part_id,
                            role=cp.role,
                            material_slot=cp.material_slot,
                            mesh=decimate_render_mesh(cp.mesh, target_ratio=ratio, min_triangles=8),
                            bounds=cp.bounds,
                        )
                        for cp in compiled.parts
                    ]
                    dec_insts = []
                    for ci in compiled.instances:
                        # Thin dense foliage/prop instances smoothly across LODs while preserving silhouette
                        keep_n = max(1, int(round(ci.count * max(ratio, 0.25))))
                        step = max(1, ci.count // keep_n)
                        sub_xforms = ci.transforms[::step][:keep_n]
                        dec_insts.append(
                            CompiledInstanceCollection(
                                name=ci.name,
                                material_slot=ci.material_slot,
                                prototype_mesh=decimate_render_mesh(ci.prototype_mesh, target_ratio=max(ratio, 0.5), min_triangles=4),
                                transforms=sub_xforms,
                                bounds=ci.bounds,
                                double_sided=ci.double_sided,
                                role=ci.role,
                            )
                        )
                    lod_scene = CompiledScene(
                        name=f"{compiled.name}_LOD{lod_i}",
                        parts=dec_parts,
                        colliders=[],
                        uv_mode=compiled.uv_mode,
                        uv_stats=compiled.uv_stats,
                        uv_overlap_count=compiled.uv_overlap_count,
                        uv_pixel_overlaps=compiled.uv_pixel_overlaps,
                        bounds=compiled.bounds,
                        material_slots=compiled.material_slots,
                        metadata=dict(compiled.metadata, lod_index=lod_i, lod_ratio=ratio),
                        instances=dec_insts,
                    )
                lod_p = export_glb(
                    lod_scene,
                    tex_bundle,
                    out_dir / f"{compiled.name}_LOD{lod_i}.glb",
                    expand_instances=graph.expand_instances,
                )
                files[f"glb_lod{lod_i}"] = str(lod_p)
    if compiled.colliders:
        col_glb = export_colliders_glb(compiled.name, compiled.colliders, out_dir / f"{compiled.name}_colliders.glb")
        if col_glb:
            files["colliders_glb"] = str(col_glb)
        col_json = out_dir / f"{compiled.name}_colliders.json"
        col_json.write_text(json.dumps([c.to_metadata() for c in compiled.colliders], indent=2), encoding="utf-8")
        files["colliders_json"] = str(col_json)
    if "obj" in fmts:
        obj_p, mtl_p = export_obj(compiled, tex_bundle.primary, out_dir)
        files["obj"] = str(obj_p)
        files["mtl"] = str(mtl_p)
    if "png" in fmts or "textures" in fmts:
        p_paths = tex_bundle.save_pngs(out_dir / "textures", prefix=compiled.name)
        for k, v in p_paths.items():
            files[f"tex_{k}"] = str(v)
    # Export 16-bit heightmap & 4-biome RGBA splat map whenever a terrain HeightField is present
    hf_obj = compiled.metadata.get("heightfield") if isinstance(compiled.metadata, dict) else None
    if hf_obj is not None and hasattr(hf_obj, "export_heightmap_16bit_png"):
        hm_p = hf_obj.export_heightmap_16bit_png(out_dir / f"{compiled.name}_heightmap_16bit.png")
        sp_p = hf_obj.export_splat_map_png(out_dir / f"{compiled.name}_splat_map.png")
        files["heightmap_16bit_png"] = str(hm_p)
        files["splat_map_png"] = str(sp_p)
    timings["export_ms"] = (time.perf_counter() - t0) * 1000.0

    # 6. Previews & Lightweight Offline WebGL2 JS Viewer
    prev_backend = "none"
    t0 = time.perf_counter()
    if preview:
        prev_p, prev_backend = render_hero_preview(compiled, tex_bundle, out_dir / "preview.png", size=768, backend=backend)
        files["preview_png"] = str(prev_p)
    if sheet:
        sh_p, sh_b = render_contact_sheet(compiled, tex_bundle, out_dir / "contact_sheet.png", tile_size=768, backend=backend)
        files["contact_sheet_png"] = str(sh_p)
        prev_backend = sh_b
    if web_viewer and glb_path is not None:
        vh = write_standalone_web_viewer(glb_path, out_dir / "viewer.html")
        files["web_viewer_html"] = str(vh)
    timings["preview_ms"] = (time.perf_counter() - t0) * 1000.0
    timings["total_ms"] = (time.perf_counter() - t_total) * 1000.0

    result = BuildResult(
        name=compiled.name,
        out_dir=out_dir,
        scene=compiled,
        validation=report,
        geometry_hash=compiled.geometry_hash(),
        files=files,
        timings_ms=timings,
        peak_memory_mb=peak_bytes / (1024.0 * 1024.0),
        bake_backend=tex_bundle.backend_used,
        preview_backend=prev_backend,
    )
    manifest_p = out_dir / "manifest.json"
    manifest_p.write_text(json.dumps(result.summary_dict(), indent=2), encoding="utf-8")
    files["manifest"] = str(manifest_p)
    return result
