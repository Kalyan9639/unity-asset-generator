# AssetForge v2.0

**AssetForge** is a zero-GPL, deterministic **general-purpose procedural 3D game asset engine** in Python 3.12 (`uv`), modeled after the architectural pillars of Blender (`BMesh` + `Geometry Nodes` + `Repeat Zones` + `Depsgraph`), Houdini (`SOPs` + `PointCloud` + heightfields + attributes + lazy cooking), and Substance Designer (compiled `MaterialGraph` → WGSL ShaderGen).

- **General Procedural Assets (Not Just Rigid Furniture):** Generates botanical **trees** (Space Colonization + Weber-Penn + Murray's Law + instanced `MASK` foliage cards), hydraulically & thermally eroded **multi-biome terrains** (with 16-bit heightmaps, 4-biome RGBA splatmaps, surface-snapped boulders, `TRIMESH` colliders, and `LOD0`/`LOD1`/`LOD2`), **CGA procedural architecture** (buildings, carved Roman/Gothic arches, stairs, roofs), **translucent & emissive multi-material props** (`KHR_materials_transmission`, `KHR_materials_ior`, `KHR_materials_emissive_strength`), sharp-edged **Dual Contouring SDF volumes**, and classic hard-surface props.
- **No Grok / LLM API required in Phase 1:** Control AssetForge directly via raw **Node-Graph JSON (`--graph`, `schema_version: "2.0"`)** with reusable `subgraphs`, `graph.repeat`, and inline `MaterialGraph` shaders — or via **Parametric Catalog Spec JSON (`--spec`)**.
- **Hardware-friendly:** Runs GPU MRT G-buffer rasterization, WGSL Jump Flood Algorithm (JFA) UV dilation, BVH raycast Geometric AO, compiled `MaterialGraph` WGSL shaders, and 3-pass GGX PBR previews on **Intel integrated graphics (`wgpu:D3D12` / `Vulkan`)** with zero NVIDIA/CUDA requirement, plus a deterministic **pure-NumPy CPU fallback** (`--backend cpu`).
- **Unity (`glTFast`) & Web/JS ready:** Outputs spec-compliant multi-material `.glb` (glTF 2.0 binary) with `EXT_mesh_gpu_instancing` (or `--expand-instances` for legacy viewers), shared `ORM` (`R=AO, G=Roughness, B=Metallic`), `OPAQUE`/`MASK`/`BLEND` alpha modes, `emissiveTexture`, `TEXCOORD_1`, OpenGL `+Y` tangent-space normals, orthogonal `VEC4` tangents, companion `*_colliders.glb` (`box`, `compound_boxes`, `convex_hull`, `trimesh`, `heightfield`), seam-preserving QEM `--lods`, `2×2` debug contact sheets, a native `wgpu` viewer, and a **zero-CDN offline HTML/WebGL2 JavaScript viewer (`viewer.html`)**.

---

## Quick Start

```powershell
# 1. Check Python, wgpu Intel iGPU/WARP adapters, and registered engine nodes
uv run assetforge doctor

# 2. List all 12 catalog props, 18 PBR materials, 10 parts, and 86 DAG nodes (add --json for schemas)
uv run assetforge catalog

# 3. Build any catalog prop from JSON spec (GLB + colliders + 2x2 contact sheet + viewer.html)
uv run assetforge build --spec examples/crate_spec.json --out ./showcase/crate --sheet

# 4. Build with multi-LOD QEM exports (LOD0/LOD1/LOD2) or expanded instances for legacy viewers
uv run assetforge build --spec examples/crate_spec.json --out ./out/crate_lods --lods 1.0,0.5,0.25 --sheet
uv run assetforge build --graph my_tree_graph.json --out ./out/tree --expand-instances --sheet

# 5. Expand any catalog --spec into an editable raw Node-Graph DAG JSON (schema_version 2.0)
uv run assetforge dump-graph --spec examples/crate_spec.json --out ./crate_graph.json

# 6. Build an arbitrary custom procedural asset from raw Node-Graph JSON
uv run assetforge build --graph examples/custom_pedestal_graph.json --out ./showcase/pedestal_custom --sheet

# 7. Generate deterministic seed variants sharing the content-hash cook cache
uv run assetforge batch --spec examples/crate_spec.json --variants 5 --out ./out/crates

# 8. Dry-run schema, DAG type checks, and geometry/UV validation gates (no texture bake)
uv run assetforge validate --graph examples/custom_pedestal_graph.json

# 9. Inspect an exported .glb in the lightweight offline JS/WebGL2 browser viewer (or native wgpu window)
uv run assetforge view ./showcase_v2/oak_tree/oak_tree.glb --web
uv run assetforge view ./showcase_v2/alpine_terrain/alpine_terrain.glb
```

### CLI Exit Codes
| Code | Meaning |
| :--- | :--- |
| `0` | Success |
| `2` | Unknown catalog prop or DAG node type |
| `3` | Invalid JSON syntax, missing file, unknown material, or `MaterialGraph` / parameter schema error |
| `4` | Graph error (cycle, socket mismatch, missing input) or validation gate failure (`UV_SELF_OVERLAP`, `UV_BAKE_CONFLICT`, etc.) |
| `5` | Compute, preview, or export error |

---

## Core Architecture (v2.0)

1. **Core Runtime (`src/assetforge/core/`):**
   - Standalone PCG32 RNG with hash-keyed named sub-streams.
   - Versioned JSON `AssetGraph` IR (`schema_version: "2.0"` with transparent `1.0 → 2.0` auto-upgrade) supporting reusable **`subgraphs`**, `graph.call`, and bounded **`graph.repeat`** (`1..64` iterations with safe AST `$var` parameter expressions).
   - First-class `SocketType` dataflow (`MESH`, `CURVE`, `PROFILE2D`, `FIELD`, `POINT_CLOUD`, `HEIGHTFIELD`, `SDF_VOLUME`, `INSTANCE`, `PART`, `SCENE`).
   - Lazy domain-evaluated `Field` AST (`position`, `normal`, `slope`, `noise3d`, `ridged`, `voronoi`, `distance`, `math`, `mix`, `smoothstep`, `map_range`, `ramp`, `compare`) and pull-based topological `Cooker` with cycle detection, dead-branch pruning, content-hash caching, and `cook_trace.json`.
2. **General Geometry, Vegetation, Terrain & Architecture Kernel (`src/assetforge/geometry/`):**
   - **Topology (`topology_ops.py`, `curves.py`, `decimate.py`):** Partial-manifold `BoundVert`/`VMesh` `bevel_edges` with local per-edge clamping (watertight on concave L-corners and partial edge selections), `solidify`, `loft_profiles`, `bridge_edge_loops`, `smooth_laplacian`, tapered arbitrary-profile sweeps (`curve.profile_2d` + `curve.sweep`), watertight CSG booleans via Apache-2.0 `manifold3d`, and Garland-Heckbert seam-preserving QEM LOD decimation (`topo.decimate_lod`).
   - **Composable Implicit SDFs (`implicit_ops.py`):** Composable `SDFVolume` AST (`sdf.sphere`, `sdf.box`, `sdf.capsule`, `sdf.torus`, `sdf.cylinder`, `sdf.plane`, `sdf.op` union/diff/intersect + smooth variants, `sdf.displace`, `sdf.transform`) extracted via **Hermite 3×3 QEF Dual Contouring** (`sdf.to_mesh`) or Marching Tetrahedra.
   - **Vegetation (`vegetation.py`):** Space Colonization (`oak`, `umbrella`, `dead_gnarled`) + Weber-Penn (`pine`) recursive branch skeletons, Murray's Law tapering + root flare, arc-length UV bark skinning (`lock_uv_rot`), and 3-vane arched foliage leaf-card geometry (`veg.leaf_card`).
   - **Eroded Terrains (`terrain.py`, `erosion.wgsl`):** `HeightField` generator (`alpine`, `canyon`, `island`, `rolling_hills`), thermal talus slippage + hydraulic droplet erosion with flow accumulation map, watertight solid-skirt mesh conversion with `TEXCOORD_1` macro UVs, and **16-bit PNG heightmap + 4-biome RGBA splatmap** export.
   - **CGA Architecture (`architecture.py`):** Roman & Gothic carved archways (`arch.arch_opening`), straight/spiral stairs (`arch.stairs`), gable/hip roofs (`arch.roof`), and multi-story facade-grammar buildings (`arch.building`).
   - **Points & Colliders (`distribute_ops.py`, `colliders.py`):** Bridson Poisson-disk 2D, area-weighted face scattering, BVH raycast `points.snap_to_surface`, `inst.on_points`, and `box` / `compound_boxes` / `convex_hull` / `trimesh` / `heightfield` colliders.
3. **Zero-Clobber UVs, GPU MRT Baking & Compiled `MaterialGraph` (`uv_ops.py`, `baking/`, `materials/`):**
   - Connected-Component `smart_uv_project`, MIT **`xatlas`** (`xatlas==0.0.11`) conformal unwrapping (`uv_unwrapper="auto"` auto-repairs any intra-chart overlap), directional `lock_uv_rot`, and pixel-level `UV_SELF_OVERLAP` validation.
   - **GPU MRT UV G-Buffer (`bake_gbuffer.wgsl`)** rendering `world_pos`, `world_normal`, `height`, `curvature`, `slope`, `flow_map`, and `part_id` directly on Intel UHD (`< 1 s` for 51,200 triangles @ `1024²`), paired with **WGSL Jump Flood Algorithm (`jfa_dilation.wgsl`)** for $O(\log R)$ island padding.
   - **Compiled `MaterialGraph` ShaderGen (`materials/graph.py`, `wgsl_codegen.py`):** 28+ SSA shader ops compiled directly to fused WGSL compute shaders with bit-identical NumPy CPU fallback (`< 3/255` MAE). Strict material validation rejects typos/invalid graphs with CLI exit code `3`.
4. **Catalog & Materials (`src/assetforge/library/`, `materials/presets_v2.py`):**
   - **12 Catalog Props:** `crate`, `barrel`, `table`, `chair`, `chest`, `bookshelf`, `door`, `rock`, **`tree`**, **`terrain`**, **`lantern`**, **`building`**.
   - **18 PBR Materials:** 10 classic tileable presets + 8 compiled `MaterialGraph` presets (`tree_bark`, `foliage_leaf_card`, `terrain_alpine`, `clear_glass`, `water_surface`, `glowing_crystal`, `gold_metal`, `brick_masonry`).
   - **86 Registered DAG Nodes** & **10 Reusable Parts**.

---

## Unity (`glTFast`) & Web/JS Integration Notes

- **Units & Axes:** Right-handed, **Y-up**, 1 unit = 1 meter, asset rests on `Y = 0` centered at `(0, 0, 0)`.
- **Multi-Material glTF 2.0:** Partitioned primitives per material slot supporting `OPAQUE`, `MASK` (`alphaCutoff`, `doubleSided`), `BLEND` (`KHR_materials_transmission` + `KHR_materials_ior`), `emissiveTexture` (`KHR_materials_emissive_strength`), `TEXCOORD_1`, and `EXT_mesh_gpu_instancing` (auto-enabled for clouds `> 32` instances; pass `--expand-instances` to bake flat meshes).
- **Offline WebGL2 Viewer (`viewer.html`):** Zero-CDN single-file viewer supporting multi-material glTF 2.0, `MASK`/`BLEND`/emissive shaders, and hardware `gl.drawElementsInstanced` rendering directly from the embedded `.glb`.
- **Zero-GPL License Policy:** Strictly permissive stack (MIT / Apache-2.0 / BSD / Zlib). See [LICENSE-THIRD-PARTY.md](LICENSE-THIRD-PARTY.md).

---

## Measured Benchmarks (Intel(R) UHD Graphics, `1024×1024` PBR)

*(Full JSON log in `showcase_v2/v2_benchmarks.json` — includes GLB, colliders, 2×2 contact sheet, and offline `viewer.html`.)*

| Asset | Tris (Instanced) | GLB Size | Surface Bake | Material | Total | `uv_ov` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `oak_tree` (345 leaf cards) | 3,744 (7,872) | 2,252 KB | 16.1 s | 4.9 s | 28.2 s | 8 |
| `pine_tree` (1,145 leaf cards) | 9,840 (23,568) | 1,838 KB | 2.8 s | 4.4 s | 18.3 s | 30 |
| `alpine_terrain` (129² + 3 LODs + height/splat) | 36,344 (79,184) | 3,926 KB | 6.3 s | 3.2 s | 81.5 s | 0 |
| `crystal_lantern` (glass + emissive) | 3,284 | 1,225 KB | 3.3 s | 14.4 s | 24.8 s | 0 |
| `stone_cottage` (CGA 2-story) | 3,594 | 1,987 KB | 2.4 s | 10.8 s | 20.0 s | 0 |
| `roman_archway` (hollow CSG arch) | 392 | 1,943 KB | 2.4 s | 18.6 s | 30.6 s | 0 |
| `stepped_csg_block` (L-bevel → bool → gold) | 268 | 1,045 KB | 2.0 s | 1.2 s | 9.5 s | 0 |

---

## Running Tests

```powershell
uv run pytest -v
```
*(69/69 unit & integration tests passing with zero warnings.)*

---

## Scope & Next Phase

- **Current Scope:** Static and modular 3D game assets (props, vegetation, terrains, architecture, crystals/glass, hard-surface CSG/SDF). Skeletal character rigging, skinning weights, and keyframe animation are outside v2.0 scope.
- **Deferred to Phase 2:** Grok API natural-language-to-JSON parser + schema-enforced tool loop, and optional Nuitka / Rust PyO3 hot-kernel packaging.

---

## License

- **AssetForge Engine:** Proprietary / Source-Available Non-Commercial — all rights reserved. See [LICENSE](LICENSE). Commercial use (including selling generated assets/games or hosting as a service) is prohibited without a separate paid Commercial License Agreement.
- **Third-Party Dependencies:** Strictly permissive, zero-GPL. See [LICENSE-THIRD-PARTY.md](LICENSE-THIRD-PARTY.md).
