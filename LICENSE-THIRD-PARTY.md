# Third-Party Open-Source License Inventory

This project (AssetForge) uses strictly **permissive, zero-GPL** runtime and development dependencies so the core engine can be distributed commercially as closed-source software while honoring attribution obligations.

## Runtime Dependencies

| Package | License | Purpose |
| :--- | :--- | :--- |
| `numpy` | BSD-3-Clause | Contiguous SoA geometry buffers, linear algebra, CPU compute fallback |
| `pydantic` | MIT | Versioned JSON DAG, parameter spec, and schema validation |
| `typer` | MIT | CLI framework (`build`, `dump-graph`, `batch`, `validate`, `catalog`, `view`, `doctor`) |
| `rich` | MIT | Structured terminal output and diagnostics |
| `pillow` | HPND / MIT-CMU | PNG/texture encoding and image I/O |
| `wgpu` (`wgpu-native`) | BSD-2-Clause / Apache-2.0 / MIT | Headless DX12/Vulkan compute shaders, PBR preview, and interactive viewer (Intel iGPU / WARP / AMD / NVIDIA) |
| `manifold3d` | Apache-2.0 | Guaranteed-manifold 3D CSG boolean operations (`union`, `difference`, `intersection`) |
| `xatlas` | MIT | Production LSCM UV charting and non-overlapping UV atlas parameterization for arbitrary booleans & organic meshes |
| `xxhash` | BSD-2-Clause | Deterministic fast content hashing for cook cache and PCG32 sub-stream derivation |
| `rendercanvas` | BSD-2-Clause | Cross-platform canvas abstraction for `assetforge view` |
| `glfw` | zlib/libpng | Native windowing backend for `assetforge view` |

## Development / Test Dependencies (not shipped in runtime)

| Package | License | Purpose |
| :--- | :--- | :--- |
| `pytest` | MIT | Automated unit, integration, and golden hash regression test suite |
| `trimesh` | MIT | Independent validation & roundtrip loading of exported `.glb` and `.obj` files |

## Build Tooling

| Package | License | Purpose |
| :--- | :--- | :--- |
| `hatchling` | MIT | PEP 517 Python wheel/editable package builder |

## Explicit Non-Dependencies

- No Blender (`bpy`) or GPL-licensed code is imported, linked, or copied anywhere in AssetForge.
- No `pymeshlab` (GPLv3), `assimp` FBX exporter, or AI/ML mesh generation libraries are used.
