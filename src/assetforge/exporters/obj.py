"""Wavefront OBJ + MTL fallback exporter with standalone PBR PNG references."""

from __future__ import annotations

from pathlib import Path

from assetforge.materials.pbr import PBRTextureSet
from assetforge.scene.scene import CompiledScene


def export_obj(scene: CompiledScene, textures: PBRTextureSet, out_dir: Path) -> tuple[Path, Path]:
    """Write `<name>.obj`, `<name>.mtl`, and standalone PNG maps into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_paths = textures.save_pngs(out_dir, prefix=scene.name)
    obj_path = out_dir / f"{scene.name}.obj"
    mtl_path = out_dir / f"{scene.name}.mtl"
    mat_name = f"{scene.name}_mat"

    mtl_lines = [
        "# Exported by AssetForge 0.1.0 (OBJ/MTL fallback; prefer .glb for full glTF 2.0 PBR)",
        f"newmtl {mat_name}",
        "Ka 1.000 1.000 1.000",
        "Kd 1.000 1.000 1.000",
        "Ks 0.250 0.250 0.250",
        "Ns 64.0",
        "illum 2",
        f"map_Kd {tex_paths['base_color'].name}",
        f"map_Bump -bm 1.0 {tex_paths['normal'].name}",
        f"map_Pr {tex_paths['roughness'].name}",
        f"map_Pm {tex_paths['metallic'].name}",
        "",
    ]
    mtl_path.write_text("\n".join(mtl_lines), encoding="utf-8")

    lines = [
        "# Exported by AssetForge 0.1.0",
        f"mtllib {mtl_path.name}",
    ]
    v_off = 1
    for cp in scene.parts:
        rm = cp.mesh
        if rm.num_vertices == 0 or rm.num_triangles == 0:
            continue
        lines.append(f"o {cp.name}")
        lines.append(f"usemtl {mat_name}")
        for p in rm.positions:
            lines.append(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
        for uv in rm.uvs:
            lines.append(f"vt {uv[0]:.6f} {uv[1]:.6f}")
        for n in rm.normals:
            lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
        for tri in rm.indices:
            a, b, c = int(tri[0]) + v_off, int(tri[1]) + v_off, int(tri[2]) + v_off
            lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
        v_off += rm.num_vertices

    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return obj_path, mtl_path
