"""Scene graph carrying named Parts, transforms, material slots, and compiled assets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import xxhash

from assetforge.core.types import (
    Bounds,
    ColliderMode,
    InstanceCollection,
    Mat4,
    UVMode,
    mat4_identity,
    mat4_translate,
    transform_points,
)
from assetforge.geometry.colliders import ColliderShape, generate_colliders
from assetforge.geometry.editable_mesh import EditableMesh
from assetforge.geometry.render_mesh import RenderMesh, compile_render_mesh
from assetforge.geometry.uv_ops import (
    apply_world_tile_uvs,
    box_project_uvs,
    check_uv_chart_overlaps,
    check_uv_pixel_overlaps,
    pack_meshes_uv_atlas,
    smart_uv_project,
    unwrap_xatlas,
)


@dataclass
class Part:
    """Single named geometric part bound to one material slot."""

    name: str
    mesh: EditableMesh
    material_slot: str = "default"
    transform: Mat4 = field(default_factory=mat4_identity)
    role: str = "body"
    role_id: int = 0
    smooth_angle_deg: float = 40.0

    def world_mesh(self) -> EditableMesh:
        return self.mesh.transformed(self.transform)

    def copy(self) -> Part:
        return Part(
            name=self.name,
            mesh=self.mesh.copy(),
            material_slot=self.material_slot,
            transform=self.transform.copy(),
            role=self.role,
            role_id=self.role_id,
            smooth_angle_deg=self.smooth_angle_deg,
        )


@dataclass
class Scene:
    """Tier-1 Scene assembled by the DAG cook engine prior to UV packing & compilation."""

    name: str
    parts: list[Part]
    uv_mode: UVMode = UVMode.UNIQUE_ATLAS
    tile_size_m: float = 1.0
    collider_mode: ColliderMode = ColliderMode.BOX
    metadata: dict[str, Any] = field(default_factory=dict)
    instances: list[InstanceCollection] = field(default_factory=list)

    def world_bounds(self) -> Bounds:
        items = [p.world_mesh().bounds() for p in self.parts if p.mesh.num_vertices > 0]
        for ic in self.instances:
            if ic.count > 0 and ic.prototype_mesh.num_vertices > 0:
                pb = ic.prototype_mesh.bounds()
                corners = np.array(
                    [
                        [pb.min_pt[0], pb.min_pt[1], pb.min_pt[2]],
                        [pb.max_pt[0], pb.min_pt[1], pb.min_pt[2]],
                        [pb.min_pt[0], pb.max_pt[1], pb.min_pt[2]],
                        [pb.max_pt[0], pb.max_pt[1], pb.min_pt[2]],
                        [pb.min_pt[0], pb.min_pt[1], pb.max_pt[2]],
                        [pb.max_pt[0], pb.min_pt[1], pb.max_pt[2]],
                        [pb.min_pt[0], pb.max_pt[1], pb.max_pt[2]],
                        [pb.max_pt[0], pb.max_pt[1], pb.max_pt[2]],
                    ],
                    dtype=np.float32,
                )
                R = ic.transforms[:, :3, :3].astype(np.float32)
                T = ic.transforms[:, :3, 3].astype(np.float32)
                pts = (np.einsum("cij,vj->cvi", R, corners) + T[:, None, :]).reshape(-1, 3)
                items.append(Bounds.from_points(pts))
        return Bounds.merge(items)

    def recenter_base_pivot(self) -> Scene:
        """Shift all parts and instance clouds so root base-center rests cleanly at (0, 0, 0) Y-up."""
        b = self.world_bounds()
        bc = b.base_center
        shift = mat4_translate(-float(bc[0]), -float(bc[1]), -float(bc[2]))
        for p in self.parts:
            p.transform = (shift @ p.transform).astype(np.float32)
        for ic in self.instances:
            if ic.count > 0:
                ic.transforms = ic.transforms.copy()
                ic.transforms[:, 0, 3] -= float(bc[0])
                ic.transforms[:, 1, 3] -= float(bc[1])
                ic.transforms[:, 2, 3] -= float(bc[2])
        return self


@dataclass
class CompiledPart:
    """Tier-2 compiled part ready for baking, rendering, validation, and export."""

    name: str
    part_id: int
    role: str
    material_slot: str
    mesh: RenderMesh  # World-space (baked transforms, base-center pivot at origin)
    bounds: Bounds


@dataclass
class CompiledInstanceCollection:
    """Tier-2 compiled instanced prototype mesh + (N, 4, 4) world transforms."""

    name: str
    material_slot: str
    prototype_mesh: RenderMesh
    transforms: np.ndarray  # float32 (N, 4, 4)
    bounds: Bounds
    double_sided: bool = False
    role: str = "instance"

    @property
    def count(self) -> int:
        return int(self.transforms.shape[0])


@dataclass
class CompiledScene:
    """Final compiled geometry scene + compiled instance clouds + atlas stats + auto-colliders."""

    name: str
    parts: list[CompiledPart]
    colliders: list[ColliderShape]
    uv_mode: UVMode
    uv_stats: dict[str, float]
    uv_overlap_count: int
    uv_pixel_overlaps: int = 0
    bounds: Bounds = field(default_factory=lambda: Bounds.from_points(np.zeros((0, 3), dtype=np.float32)))
    material_slots: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    instances: list[CompiledInstanceCollection] = field(default_factory=list)

    @property
    def total_vertices(self) -> int:
        return sum(p.mesh.num_vertices for p in self.parts) + sum(
            ci.prototype_mesh.num_vertices for ci in self.instances
        )

    @property
    def total_triangles(self) -> int:
        return sum(p.mesh.num_triangles for p in self.parts) + sum(
            ci.prototype_mesh.num_triangles for ci in self.instances
        )

    @property
    def instanced_triangles(self) -> int:
        return sum(p.mesh.num_triangles for p in self.parts) + sum(
            ci.prototype_mesh.num_triangles * ci.count for ci in self.instances
        )

    def geometry_hash(self) -> str:
        """Deterministic hash across all parts & instances' compiled geometry."""
        h = xxhash.xxh64()
        h.update(self.name.encode("utf-8"))
        for p in sorted(self.parts, key=lambda x: x.name):
            h.update(p.name.encode("utf-8"))
            h.update(p.material_slot.encode("utf-8"))
            h.update(p.mesh.content_hash().encode("utf-8"))
        for ci in sorted(self.instances, key=lambda x: x.name):
            h.update(ci.name.encode("utf-8"))
            h.update(ci.material_slot.encode("utf-8"))
            h.update(ci.prototype_mesh.content_hash().encode("utf-8"))
            h.update(np.round(ci.transforms, 4).astype(np.float32).tobytes())
        return h.hexdigest()

    def combined_world_triangles(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Concatenate all parts' world-space positions, normals, and triangle indices."""
        pos_list = []
        nrm_list = []
        idx_list = []
        off = 0
        for p in self.parts:
            if p.mesh.num_triangles == 0:
                continue
            pos_list.append(p.mesh.positions)
            nrm_list.append(p.mesh.normals)
            idx_list.append(p.mesh.indices + np.uint32(off))
            off += p.mesh.num_vertices
        if not pos_list:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.uint32),
            )
        return (
            np.concatenate(pos_list, axis=0),
            np.concatenate(nrm_list, axis=0),
            np.concatenate(idx_list, axis=0),
        )


def compile_scene(
    scene: Scene,
    *,
    texture_size: int = 1024,
    padding_px: int = 12,
    auto_recenter_pivot: bool = True,
    uv_unwrapper: str = "auto",
) -> CompiledScene:
    """Bake transforms, assign/pack dual-mode UVs, compile RenderMeshes, and generate colliders."""
    # Clone and recenter base-center pivot to (0, 0, 0)
    work_scene = Scene(
        name=scene.name,
        parts=[p.copy() for p in scene.parts if p.mesh.num_vertices > 0 and p.mesh.num_faces > 0],
        uv_mode=scene.uv_mode,
        tile_size_m=scene.tile_size_m,
        collider_mode=scene.collider_mode,
        metadata=dict(scene.metadata),
        instances=[
            InstanceCollection(
                name=ic.name,
                prototype_mesh=ic.prototype_mesh.copy(),
                material_slot=ic.material_slot,
                transforms=ic.transforms.copy(),
                smooth_angle_deg=ic.smooth_angle_deg,
                double_sided=ic.double_sided,
                role=ic.role,
            )
            for ic in getattr(scene, "instances", [])
            if ic.count > 0 and ic.prototype_mesh.num_vertices > 0 and ic.prototype_mesh.num_faces > 0
        ],
    )
    if auto_recenter_pivot and (work_scene.parts or work_scene.instances):
        work_scene.recenter_base_pivot()

    mode_uv = str(uv_unwrapper).lower()
    # Bake transforms into world-space EditableMeshes (guarantees exact world-space curvature & UVs)
    world_meshes: list[EditableMesh] = []
    for p in work_scene.parts:
        wm = p.world_mesh()
        if mode_uv == "xatlas":
            wm = unwrap_xatlas(wm, texture_size=texture_size, padding_px=padding_px)
        elif mode_uv == "smart":
            wm = smart_uv_project(wm, angle_limit_deg=50.0, tile_size_m=work_scene.tile_size_m)
        elif not wm.corner_uvs or len(wm.corner_uvs) != wm.num_faces:
            wm = smart_uv_project(wm, angle_limit_deg=50.0, tile_size_m=work_scene.tile_size_m)
        world_meshes.append(wm)

    # Dual-mode UV stage
    if work_scene.uv_mode == UVMode.UNIQUE_ATLAS:
        packed_meshes, uv_stats = pack_meshes_uv_atlas(
            world_meshes,
            texture_size=texture_size,
            padding_px=padding_px,
        )
        overlap_count = check_uv_chart_overlaps(packed_meshes)
    else:
        packed_meshes = [apply_world_tile_uvs(m, tile_size_m=work_scene.tile_size_m) for m in world_meshes]
        uv_stats = {"coverage": 0.0, "chart_count": len(packed_meshes), "tile_size_m": work_scene.tile_size_m}
        overlap_count = -1  # Not applicable in tiling mode

    compiled_parts: list[CompiledPart] = []
    for idx, (p, em) in enumerate(zip(work_scene.parts, packed_meshes)):
        rm = compile_render_mesh(
            em,
            smooth_angle_deg=p.smooth_angle_deg,
            part_id=idx + 1,
            role_id=p.role_id,
        )
        compiled_parts.append(
            CompiledPart(
                name=p.name,
                part_id=idx + 1,
                role=p.role,
                material_slot=p.material_slot,
                mesh=rm,
                bounds=rm.bounds(),
            )
        )

    # In unique_atlas + auto mode, detect intra-chart pixel self-overlap and auto-repair via xatlas!
    pixel_overlaps = 0
    if work_scene.uv_mode == UVMode.UNIQUE_ATLAS:
        pixel_overlaps = check_uv_pixel_overlaps(
            [(cp.mesh.uvs, cp.mesh.indices) for cp in compiled_parts],
            grid_size=256,
        )
        if mode_uv == "auto" and pixel_overlaps > 24:
            # Find which parts self-overlap and cleanly unwrap them with MIT xatlas LSCM
            repaired = False
            for pi, (cp, wm) in enumerate(zip(compiled_parts, world_meshes)):
                part_ov = check_uv_pixel_overlaps([(cp.mesh.uvs, cp.mesh.indices)], grid_size=256)
                if part_ov > 16 and wm.num_faces <= 20000:
                    world_meshes[pi] = unwrap_xatlas(wm, texture_size=texture_size, padding_px=padding_px)
                    repaired = True
            if repaired:
                packed_meshes, uv_stats = pack_meshes_uv_atlas(
                    world_meshes,
                    texture_size=texture_size,
                    padding_px=padding_px,
                )
                overlap_count = check_uv_chart_overlaps(packed_meshes)
                compiled_parts = []
                for idx, (p, em) in enumerate(zip(work_scene.parts, packed_meshes)):
                    rm = compile_render_mesh(
                        em,
                        smooth_angle_deg=p.smooth_angle_deg,
                        part_id=idx + 1,
                        role_id=p.role_id,
                    )
                    compiled_parts.append(
                        CompiledPart(
                            name=p.name,
                            part_id=idx + 1,
                            role=p.role,
                            material_slot=p.material_slot,
                            mesh=rm,
                            bounds=rm.bounds(),
                        )
                    )
                pixel_overlaps = check_uv_pixel_overlaps(
                    [(cp.mesh.uvs, cp.mesh.indices) for cp in compiled_parts],
                    grid_size=256,
                )

    # Compile lightweight InstanceCollection prototypes (keeping full crisp [0,1]^2 card/prototype UVs!)
    compiled_instances: list[CompiledInstanceCollection] = []
    inst_bounds_list: list[Bounds] = []
    for ic in work_scene.instances:
        pm = ic.prototype_mesh
        if not pm.corner_uvs or len(pm.corner_uvs) != pm.num_faces:
            pm = smart_uv_project(pm, angle_limit_deg=50.0, tile_size_m=work_scene.tile_size_m)
            packed_p, _ = pack_meshes_uv_atlas([pm], texture_size=min(texture_size, 512), padding_px=6)
            pm = packed_p[0]
        else:
            # Check if prototype UVs already live inside [0, 1]^2 (e.g. botanical leaf card); if not, pack!
            all_u = [u for f_uv in pm.corner_uvs for u, _ in f_uv]
            all_v = [v for f_uv in pm.corner_uvs for _, v in f_uv]
            if all_u and (min(all_u) < -1e-3 or max(all_u) > 1.0 + 1e-3 or min(all_v) < -1e-3 or max(all_v) > 1.0 + 1e-3):
                packed_p, _ = pack_meshes_uv_atlas([pm], texture_size=min(texture_size, 512), padding_px=6)
                pm = packed_p[0]
        rm_proto = compile_render_mesh(pm, smooth_angle_deg=ic.smooth_angle_deg, part_id=0, role_id=0)
        # Compute world bounds across all instance transforms
        pb = rm_proto.bounds()
        corners = np.array(
            [
                [pb.min_pt[0], pb.min_pt[1], pb.min_pt[2]],
                [pb.max_pt[0], pb.min_pt[1], pb.min_pt[2]],
                [pb.min_pt[0], pb.max_pt[1], pb.min_pt[2]],
                [pb.max_pt[0], pb.max_pt[1], pb.min_pt[2]],
                [pb.min_pt[0], pb.min_pt[1], pb.max_pt[2]],
                [pb.max_pt[0], pb.min_pt[1], pb.max_pt[2]],
                [pb.min_pt[0], pb.max_pt[1], pb.max_pt[2]],
                [pb.max_pt[0], pb.max_pt[1], pb.max_pt[2]],
            ],
            dtype=np.float32,
        )
        R = ic.transforms[:, :3, :3].astype(np.float32)
        T = ic.transforms[:, :3, 3].astype(np.float32)
        wpts = (np.einsum("cij,vj->cvi", R, corners) + T[:, None, :]).reshape(-1, 3)
        ib = Bounds.from_points(wpts)
        inst_bounds_list.append(ib)
        compiled_instances.append(
            CompiledInstanceCollection(
                name=ic.name,
                material_slot=ic.material_slot,
                prototype_mesh=rm_proto,
                transforms=ic.transforms.astype(np.float32, copy=True),
                bounds=ib,
                double_sided=ic.double_sided,
                role=ic.role,
            )
        )

    bounds = Bounds.merge([cp.bounds for cp in compiled_parts] + inst_bounds_list)
    colliders = generate_colliders(
        work_scene.name,
        [(cp.name, cp.mesh) for cp in compiled_parts],
        work_scene.collider_mode,
        metadata=work_scene.metadata,
    )
    mat_slots = sorted({cp.material_slot for cp in compiled_parts} | {ci.material_slot for ci in compiled_instances})

    return CompiledScene(
        name=work_scene.name,
        parts=compiled_parts,
        colliders=colliders,
        uv_mode=work_scene.uv_mode,
        uv_stats=uv_stats,
        uv_overlap_count=overlap_count,
        uv_pixel_overlaps=pixel_overlaps,
        bounds=bounds,
        material_slots=mat_slots,
        metadata=dict(work_scene.metadata),
        instances=compiled_instances,
    )
