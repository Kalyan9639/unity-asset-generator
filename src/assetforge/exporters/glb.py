"""From-scratch spec-compliant glTF 2.0 binary (.glb) writer (AssetForge v2.0).

Canonical space: Right-handed, Y-up, 1 unit = 1 meter, base-center pivot at (0, 0, 0).
- Supports multi-material scenes (`MaterialBundle` or single `PBRTextureSet`).
- Emits `alphaMode: OPAQUE | MASK | BLEND`, `doubleSided`, `emissiveTexture` +
  `KHR_materials_emissive_strength`, `KHR_materials_transmission`, `KHR_materials_ior`,
  optional `TEXCOORD_1` detail UVs, and `EXT_mesh_gpu_instancing` (with `--expand-instances` option).
- Reuses each material's single ORM image across BOTH `metallicRoughnessTexture` and `occlusionTexture`.
- Keeps collider meshes cleanly in a companion `*_colliders.glb` + `extras.colliders` metadata.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from assetforge.core.types import mat4_to_gltf_trs
from assetforge.geometry.colliders import ColliderShape
from assetforge.materials.pbr import MaterialBundle, PBRTextureSet
from assetforge.scene.scene import CompiledScene

_GLB_MAGIC = 0x46546C67  # b"glTF"
_GLB_VERSION = 2
_CHUNK_JSON = 0x4E4F534A  # b"JSON"
_CHUNK_BIN = 0x004E4942  # b"BIN\x00"


class _BinBuilder:
    def __init__(self) -> None:
        self.buf = bytearray()
        self.buffer_views: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []

    def _align4(self) -> None:
        rem = len(self.buf) % 4
        if rem:
            self.buf.extend(b"\x00" * (4 - rem))

    def append_bytes(self, data: bytes, *, target: int | None = None) -> int:
        self._align4()
        offset = len(self.buf)
        self.buf.extend(data)
        bv: dict[str, Any] = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(data),
        }
        if target is not None:
            bv["target"] = target
        idx = len(self.buffer_views)
        self.buffer_views.append(bv)
        return idx

    def append_accessor(
        self,
        arr: np.ndarray,
        *,
        comp_type: int,
        acc_type: str,
        target: int | None = 34962,
        include_minmax: bool = True,
    ) -> int:
        arr_c = np.ascontiguousarray(arr)
        bv_idx = self.append_bytes(arr_c.tobytes(), target=target)
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(arr_c.shape[0]),
            "type": acc_type,
        }
        if include_minmax and arr_c.size > 0:
            if arr_c.ndim == 1:
                acc["min"] = [float(np.min(arr_c))]
                acc["max"] = [float(np.max(arr_c))]
            else:
                acc["min"] = [float(x) for x in np.min(arr_c, axis=0)]
                acc["max"] = [float(x) for x in np.max(arr_c, axis=0)]
        idx = len(self.accessors)
        self.accessors.append(acc)
        return idx


def _write_glb_file(out_path: Path, gltf_json: dict[str, Any], bin_data: bytes) -> Path:
    json_bytes = json.dumps(gltf_json, separators=(",", ":")).encode("utf-8")
    pad_j = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * pad_j

    pad_b = (4 - (len(bin_data) % 4)) % 4
    bin_padded = bin_data + (b"\x00" * pad_b)

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_padded)
    header = struct.pack("<III", _GLB_MAGIC, _GLB_VERSION, total_len)
    chunk0 = struct.pack("<II", len(json_bytes), _CHUNK_JSON) + json_bytes
    chunk1 = struct.pack("<II", len(bin_padded), _CHUNK_BIN) + bin_padded

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + chunk0 + chunk1)
    return out_path


def _add_mesh_primitive(
    bb: _BinBuilder,
    meshes_json: list[dict[str, Any]],
    name: str,
    rm: Any,
    material_idx: int,
) -> int:
    acc_pos = bb.append_accessor(rm.positions.astype(np.float32), comp_type=5126, acc_type="VEC3", target=34962)
    acc_nrm = bb.append_accessor(rm.normals.astype(np.float32), comp_type=5126, acc_type="VEC3", target=34962)
    acc_tan = bb.append_accessor(rm.tangents.astype(np.float32), comp_type=5126, acc_type="VEC4", target=34962)
    acc_uv0 = bb.append_accessor(rm.uvs.astype(np.float32), comp_type=5126, acc_type="VEC2", target=34962)
    acc_idx = bb.append_accessor(rm.indices.reshape(-1).astype(np.uint32), comp_type=5125, acc_type="SCALAR", target=34963)

    attrs: dict[str, int] = {
        "POSITION": acc_pos,
        "NORMAL": acc_nrm,
        "TANGENT": acc_tan,
        "TEXCOORD_0": acc_uv0,
    }
    uv1 = rm.vert_attrs.get("uv1")
    if uv1 is not None and len(uv1) == rm.num_vertices:
        attrs["TEXCOORD_1"] = bb.append_accessor(uv1.astype(np.float32), comp_type=5126, acc_type="VEC2", target=34962)

    m_idx = len(meshes_json)
    meshes_json.append(
        {
            "name": name,
            "primitives": [
                {
                    "attributes": attrs,
                    "indices": acc_idx,
                    "material": int(material_idx),
                    "mode": 4,  # TRIANGLES
                }
            ],
        }
    )
    return m_idx


def export_glb(
    scene: CompiledScene,
    textures: PBRTextureSet | MaterialBundle,
    out_path: Path,
    *,
    double_sided: bool = False,
    expand_instances: bool = False,
    instancing_threshold: int = 32,
) -> Path:
    """Export a compiled scene + multi-material PBR bundle as a spec-compliant glTF 2.0 `.glb`."""
    bundle = (
        textures
        if isinstance(textures, MaterialBundle)
        else MaterialBundle.from_single(textures, scene.material_slots)
    )

    bb = _BinBuilder()
    extensions_used: set[str] = set()

    # Two standard samplers: 0 = CLAMP_TO_EDGE (unique_atlas), 1 = REPEAT (world_tile)
    samplers = [
        {"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071},
        {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497},
    ]

    images: list[dict[str, Any]] = []
    textures_json: list[dict[str, Any]] = []
    materials_json: list[dict[str, Any]] = []

    for mi, mat in enumerate(bundle.materials):
        pngs = mat.to_png_bytes()
        samp_idx = 1 if (mat.wrap_repeat or scene.uv_mode.value == "world_tile") else 0

        bv_alb = bb.append_bytes(pngs["base_color"])
        bv_orm = bb.append_bytes(pngs["orm"])
        bv_nrm = bb.append_bytes(pngs["normal"])

        img_alb = len(images)
        images.append({"bufferView": bv_alb, "mimeType": "image/png", "name": f"{mat.name}_base_color"})
        img_orm = len(images)
        images.append({"bufferView": bv_orm, "mimeType": "image/png", "name": f"{mat.name}_orm"})
        img_nrm = len(images)
        images.append({"bufferView": bv_nrm, "mimeType": "image/png", "name": f"{mat.name}_normal"})

        tex_alb = len(textures_json)
        textures_json.append({"sampler": samp_idx, "source": img_alb, "name": f"{mat.name}_base_color"})
        tex_orm = len(textures_json)
        textures_json.append({"sampler": samp_idx, "source": img_orm, "name": f"{mat.name}_orm"})
        tex_nrm = len(textures_json)
        textures_json.append({"sampler": samp_idx, "source": img_nrm, "name": f"{mat.name}_normal"})

        mat_def: dict[str, Any] = {
            "name": mat.name or f"{scene.name}_mat_{mi}",
            "doubleSided": bool(double_sided or mat.double_sided),
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": tex_alb},
                "metallicRoughnessTexture": {"index": tex_orm},
                "metallicFactor": 1.0,
                "roughnessFactor": 1.0,
            },
            "normalTexture": {"index": tex_nrm, "scale": 1.0},
            "occlusionTexture": {"index": tex_orm, "strength": 1.0},
        }

        if mat.alpha_mode == "MASK":
            mat_def["alphaMode"] = "MASK"
            mat_def["alphaCutoff"] = float(mat.alpha_cutoff)
        elif mat.alpha_mode == "BLEND":
            mat_def["alphaMode"] = "BLEND"

        mat_exts: dict[str, Any] = {}
        if mat.has_emissive and "emissive" in pngs:
            bv_em = bb.append_bytes(pngs["emissive"])
            img_em = len(images)
            images.append({"bufferView": bv_em, "mimeType": "image/png", "name": f"{mat.name}_emissive"})
            tex_em = len(textures_json)
            textures_json.append({"sampler": samp_idx, "source": img_em, "name": f"{mat.name}_emissive"})
            mat_def["emissiveTexture"] = {"index": tex_em}
            mat_def["emissiveFactor"] = [1.0, 1.0, 1.0]
            if mat.emissive_strength > 1.0 + 1e-4:
                mat_exts["KHR_materials_emissive_strength"] = {
                    "emissiveStrength": float(mat.emissive_strength)
                }
                extensions_used.add("KHR_materials_emissive_strength")

        if mat.transmission_factor > 1e-4:
            mat_exts["KHR_materials_transmission"] = {
                "transmissionFactor": float(np.clip(mat.transmission_factor, 0.0, 1.0))
            }
            extensions_used.add("KHR_materials_transmission")
            mat_exts["KHR_materials_ior"] = {"ior": float(mat.ior)}
            extensions_used.add("KHR_materials_ior")

        if mat_exts:
            mat_def["extensions"] = mat_exts

        materials_json.append(mat_def)

    meshes_json: list[dict[str, Any]] = []
    nodes_json: list[dict[str, Any]] = [{"name": scene.name, "children": []}]
    root_children: list[int] = []

    # Export regular Parts
    for cp in scene.parts:
        rm = cp.mesh
        if rm.num_vertices == 0 or rm.num_triangles == 0:
            continue
        mat_idx = bundle.material_index_for_part(cp.name, cp.material_slot)
        m_idx = _add_mesh_primitive(bb, meshes_json, cp.name, rm, mat_idx)
        n_idx = len(nodes_json)
        nodes_json.append(
            {
                "name": cp.name,
                "mesh": m_idx,
                "extras": {"material_slot": cp.material_slot, "role": cp.role},
            }
        )
        root_children.append(n_idx)

    # Export Compiled InstanceCollections (GPU instancing via EXT_mesh_gpu_instancing or expanded child nodes)
    for ci in getattr(scene, "instances", []):
        rm = ci.prototype_mesh
        count = int(ci.transforms.shape[0])
        if rm.num_vertices == 0 or rm.num_triangles == 0 or count == 0:
            continue
        mat_idx = bundle.material_index_for_instance(ci.name, ci.material_slot)
        m_idx = _add_mesh_primitive(bb, meshes_json, f"{ci.name}_proto", rm, mat_idx)

        use_gpu_inst = (not expand_instances) and (count > int(instancing_threshold) or count >= 1)
        # User approved default: EXT_mesh_gpu_instancing for >32 instances, shared-mesh child nodes for <=32
        use_gpu_inst = (not expand_instances) and (count > int(instancing_threshold))

        if use_gpu_inst:
            trans = np.zeros((count, 3), dtype=np.float32)
            rots = np.zeros((count, 4), dtype=np.float32)
            scls = np.zeros((count, 3), dtype=np.float32)
            for k in range(count):
                t_v, q_v, s_v = mat4_to_gltf_trs(ci.transforms[k])
                trans[k] = t_v
                rots[k] = q_v
                scls[k] = s_v
            acc_t = bb.append_accessor(trans, comp_type=5126, acc_type="VEC3", target=None)
            acc_r = bb.append_accessor(rots, comp_type=5126, acc_type="VEC4", target=None)
            acc_s = bb.append_accessor(scls, comp_type=5126, acc_type="VEC3", target=None)
            extensions_used.add("EXT_mesh_gpu_instancing")
            n_idx = len(nodes_json)
            nodes_json.append(
                {
                    "name": ci.name,
                    "mesh": m_idx,
                    "extensions": {
                        "EXT_mesh_gpu_instancing": {
                            "attributes": {
                                "TRANSLATION": acc_t,
                                "ROTATION": acc_r,
                                "SCALE": acc_s,
                            }
                        }
                    },
                    "extras": {"material_slot": ci.material_slot, "role": ci.role, "instance_count": count},
                }
            )
            root_children.append(n_idx)
        else:
            # Shared prototype mesh referenced by N lightweight transform child nodes
            grp_idx = len(nodes_json)
            grp_children: list[int] = []
            nodes_json.append({"name": ci.name, "children": grp_children})
            for k in range(count):
                t_v, q_v, s_v = mat4_to_gltf_trs(ci.transforms[k])
                c_idx = len(nodes_json)
                nodes_json.append(
                    {
                        "name": f"{ci.name}_{k:04d}",
                        "mesh": m_idx,
                        "translation": t_v,
                        "rotation": q_v,
                        "scale": s_v,
                    }
                )
                grp_children.append(c_idx)
            root_children.append(grp_idx)

    nodes_json[0]["children"] = root_children
    nodes_json[0]["extras"] = {
        "assetforge_version": "2.0.0",
        "uv_mode": scene.uv_mode.value,
        "bounds_m": scene.bounds.to_dict(),
        "geometry_hash": scene.geometry_hash(),
        "material_count": len(materials_json),
        "instance_collections": len(getattr(scene, "instances", [])),
        "unity_gltfast_note": "1 unit = 1m, Y-up, base-center pivot (0,0,0), ORM shared occlusion/metallicRoughness, glTFast extensions.",
        "colliders": [c.to_metadata() for c in scene.colliders],
    }

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "AssetForge 2.0.0"},
        "scene": 0,
        "scenes": [{"name": scene.name, "nodes": [0]}],
        "nodes": nodes_json,
        "meshes": meshes_json,
        "materials": materials_json,
        "textures": textures_json,
        "samplers": samplers,
        "images": images,
        "accessors": bb.accessors,
        "bufferViews": bb.buffer_views,
        "buffers": [{"byteLength": len(bb.buf)}],
    }
    if extensions_used:
        gltf["extensionsUsed"] = sorted(extensions_used)
    return _write_glb_file(out_path, gltf, bytes(bb.buf))


def export_colliders_glb(asset_name: str, colliders: list[ColliderShape], out_path: Path) -> Path | None:
    """Export companion collision-only GLB (`COL_<asset>_00` nodes) for Unity/Unreal/Godot physics import."""
    if not colliders:
        return None
    bb = _BinBuilder()
    meshes_json: list[dict[str, Any]] = []
    nodes_json: list[dict[str, Any]] = [{"name": f"{asset_name}_colliders", "children": []}]
    for col in colliders:
        rm = col.mesh
        if rm.num_vertices == 0 or rm.num_triangles == 0:
            continue
        acc_pos = bb.append_accessor(rm.positions.astype(np.float32), comp_type=5126, acc_type="VEC3", target=34962)
        acc_nrm = bb.append_accessor(rm.normals.astype(np.float32), comp_type=5126, acc_type="VEC3", target=34962)
        acc_idx = bb.append_accessor(rm.indices.reshape(-1).astype(np.uint32), comp_type=5125, acc_type="SCALAR", target=34963)
        m_idx = len(meshes_json)
        meshes_json.append(
            {
                "name": col.name,
                "primitives": [{"attributes": {"POSITION": acc_pos, "NORMAL": acc_nrm}, "indices": acc_idx, "mode": 4}],
            }
        )
        n_idx = len(nodes_json)
        nodes_json.append({"name": col.name, "mesh": m_idx, "extras": {"collider_kind": col.kind}})
        nodes_json[0]["children"].append(n_idx)

    if not meshes_json:
        return None

    gltf = {
        "asset": {"version": "2.0", "generator": "AssetForge 2.0.0"},
        "scene": 0,
        "scenes": [{"name": f"{asset_name}_colliders", "nodes": [0]}],
        "nodes": nodes_json,
        "meshes": meshes_json,
        "accessors": bb.accessors,
        "bufferViews": bb.buffer_views,
        "buffers": [{"byteLength": len(bb.buf)}],
    }
    return _write_glb_file(out_path, gltf, bytes(bb.buf))
