"""Headless wgpu-py multi-material Cook-Torrance GGX PBR preview renderer + 2x2 debug contact sheet.

Produces:
- `preview.png` (768x768 3/4 hero PBR render)
- `contact_sheet.png` (1536x1536 2x2 QA grid: Hero 3/4, Back 3/4, Front Ortho, Clay GeoAO + Wireframe)
Supports multi-material OPAQUE, MASK (alpha-cutout foliage), BLEND (transmissive glass/water),
emissive radiance, and instanced collections — plus clean CPU rasterizer fallback.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import wgpu
from PIL import Image, ImageDraw

from assetforge.compute.wgpu_context import WgpuContext, get_wgpu_context
from assetforge.core.types import (
    mat4_look_at,
    mat4_ortho_wgpu,
    mat4_perspective_wgpu,
    transform_points,
    transform_vectors,
)
from assetforge.materials.pbr import MaterialBundle, PBRTextureSet
from assetforge.scene.scene import CompiledScene

logger = logging.getLogger(__name__)


@dataclass
class _MaterialDrawBatch:
    mat_index: int
    material: PBRTextureSet
    verts: np.ndarray  # float32 (V, 12): pos3, nrm3, tan4, uv2
    tris: np.ndarray  # uint32 (T, 3)
    edges: np.ndarray  # uint32 (E, 2)


def _build_material_batches(
    scene: CompiledScene,
    bundle: MaterialBundle,
) -> list[_MaterialDrawBatch]:
    """Group all scene parts AND instanced collections by material index into GPU draw batches."""
    per_mat: dict[int, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], int]] = {}

    def _append_geom(mat_idx: int, pos: np.ndarray, nrm: np.ndarray, tan: np.ndarray, uv: np.ndarray, idx: np.ndarray) -> None:
        if len(pos) == 0 or len(idx) == 0:
            return
        if mat_idx not in per_mat:
            per_mat[mat_idx] = ([], [], [], [], [], 0)
        pl, nl, tl, ul, il, off = per_mat[mat_idx]
        pl.append(pos.astype(np.float32, copy=False))
        nl.append(nrm.astype(np.float32, copy=False))
        tl.append(tan.astype(np.float32, copy=False))
        ul.append(uv.astype(np.float32, copy=False))
        il.append(idx.astype(np.uint32, copy=False) + np.uint32(off))
        per_mat[mat_idx] = (pl, nl, tl, ul, il, off + len(pos))

    for cp in scene.parts:
        m = cp.mesh
        if m.num_vertices == 0 or m.num_triangles == 0:
            continue
        mi = bundle.material_index_for_part(cp.name, cp.material_slot)
        _append_geom(mi, m.positions, m.normals, m.tangents, m.uvs, m.indices)

    # Expand instanced prototypes into draw batches for accurate preview rendering
    for ci in getattr(scene, "instances", []):
        m = ci.prototype_mesh
        if m.num_vertices == 0 or m.num_triangles == 0 or len(ci.transforms) == 0:
            continue
        mi = bundle.material_index_for_instance(ci.name, ci.material_slot)
        nv = m.num_vertices
        nt = m.num_triangles
        count = int(ci.transforms.shape[0])
        # Vectorized batch transform over all instances!
        # pos: (C, V, 3) = einsum('cij,vj->cvi', R, pos) + T[:, None, :]
        R = ci.transforms[:, :3, :3].astype(np.float32)  # (C, 3, 3)
        T = ci.transforms[:, :3, 3].astype(np.float32)  # (C, 3)
        all_pos = (np.einsum("cij,vj->cvi", R, m.positions) + T[:, None, :]).reshape(-1, 3)
        # Normal transform (for uniform/rigid scales R is accurate enough after re-normalize)
        raw_nrm = np.einsum("cij,vj->cvi", R, m.normals).reshape(-1, 3)
        nl = np.linalg.norm(raw_nrm, axis=1, keepdims=True)
        all_nrm = (raw_nrm / np.where(nl > 1e-6, nl, 1.0)).astype(np.float32)
        raw_tan = np.einsum("cij,vj->cvi", R, m.tangents[:, :3]).reshape(-1, 3)
        tl = np.linalg.norm(raw_tan, axis=1, keepdims=True)
        tan_xyz = (raw_tan / np.where(tl > 1e-6, tl, 1.0)).astype(np.float32)
        tan_w = np.tile(m.tangents[:, 3:4], (count, 1))
        all_tan = np.concatenate([tan_xyz, tan_w], axis=1).astype(np.float32)
        all_uv = np.tile(m.uvs, (count, 1)).astype(np.float32)
        offsets = (np.arange(count, dtype=np.uint32) * np.uint32(nv))[:, None, None]
        all_idx = (m.indices[None, :, :].astype(np.uint32) + offsets).reshape(-1, 3)
        _append_geom(mi, all_pos, all_nrm, all_tan, all_uv, all_idx)

    batches: list[_MaterialDrawBatch] = []
    for mi, (pl, nl, tl, ul, il, _off) in sorted(per_mat.items()):
        mat = bundle.materials[min(mi, len(bundle.materials) - 1)]
        verts = np.concatenate(
            [
                np.concatenate(pl, axis=0),
                np.concatenate(nl, axis=0),
                np.concatenate(tl, axis=0),
                np.concatenate(ul, axis=0),
            ],
            axis=1,
        ).astype(np.float32)
        tris = np.concatenate(il, axis=0).astype(np.uint32)
        # Skip massive edge arrays on foliage cards for crisp wireframe tile
        if mat.alpha_mode == "MASK" and len(tris) > 4000:
            edges = np.zeros((0, 2), dtype=np.uint32)
        else:
            edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0).astype(np.uint32)
        batches.append(_MaterialDrawBatch(mat_index=mi, material=mat, verts=verts, tris=tris, edges=edges))

    # Strict draw order: OPAQUE (0) -> MASK (1) -> BLEND (2)
    order_map = {"OPAQUE": 0, "MASK": 1, "BLEND": 2}
    batches.sort(key=lambda b: (order_map.get(b.material.alpha_mode, 0), b.mat_index))
    return batches


def _make_rgba_tex(device: wgpu.GPUDevice, arr_u8: np.ndarray, fmt: str = "rgba8unorm") -> wgpu.GPUTexture:
    h, w, c = arr_u8.shape
    if c == 4:
        rgba = np.ascontiguousarray(arr_u8, dtype=np.uint8)
    else:
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[:, :, :3] = arr_u8
        rgba[:, :, 3] = 255
    tex = device.create_texture(
        size=(w, h, 1),
        dimension="2d",
        format=fmt,
        usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
    )
    device.queue.write_texture(
        {"texture": tex, "mip_level": 0, "origin": (0, 0, 0)},
        rgba.tobytes(),
        {"bytes_per_row": w * 4, "rows_per_image": h},
        (w, h, 1),
    )
    return tex


def _render_view_wgpu(
    ctx: WgpuContext,
    batches: list[_MaterialDrawBatch],
    view_proj: np.ndarray,
    cam_pos: np.ndarray,
    *,
    width: int = 768,
    height: int = 768,
    mode: int = 0,
    wireframe_overlay: bool = False,
    bg_rgb: tuple[float, float, float] = (0.14, 0.15, 0.17),
) -> np.ndarray:
    dev = ctx.device
    mod = ctx.shader("pbr_preview.wgsl")

    vp_col = np.ascontiguousarray(view_proj.T, dtype=np.float32)
    base_u = np.zeros(36, dtype=np.float32)  # 144 bytes (9 x vec4)
    base_u[0:16] = vp_col.ravel()
    base_u[16:19] = cam_pos.astype(np.float32)
    base_u[19] = 1.0
    kd = np.array([0.62, 0.85, 0.52], dtype=np.float32)
    kd /= np.linalg.norm(kd)
    base_u[20:23] = kd
    base_u[23] = 1.05
    fd = np.array([-0.72, 0.38, 0.58], dtype=np.float32)
    fd /= np.linalg.norm(fd)
    base_u[24:27] = fd
    base_u[27] = 0.85
    base_u[28] = float(mode)
    base_u[29] = 1.15

    color_tex = dev.create_texture(
        size=(width, height, 1),
        dimension="2d",
        format="rgba8unorm",
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
    )
    depth_tex = dev.create_texture(
        size=(width, height, 1),
        dimension="2d",
        format="depth24plus",
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
    )

    v_layout = [
        {
            "array_stride": 48,
            "step_mode": "vertex",
            "attributes": [
                {"format": "float32x3", "offset": 0, "shader_location": 0},
                {"format": "float32x3", "offset": 12, "shader_location": 1},
                {"format": "float32x4", "offset": 24, "shader_location": 2},
                {"format": "float32x2", "offset": 40, "shader_location": 3},
            ],
        }
    ]

    # Pipelines for Opaque (back-cull), Opaque/Mask Double-Sided (no-cull), and Blend (alpha blend, no depth write)
    pipe_opaque = dev.create_render_pipeline(
        layout="auto",
        vertex={"module": mod, "entry_point": "vs_main", "buffers": v_layout},
        primitive={"topology": "triangle-list", "cull_mode": "back", "front_face": "ccw"},
        depth_stencil={"format": "depth24plus", "depth_write_enabled": True, "depth_compare": "less"},
        fragment={"module": mod, "entry_point": "fs_main", "targets": [{"format": "rgba8unorm"}]},
    )
    pipe_nocull = dev.create_render_pipeline(
        layout="auto",
        vertex={"module": mod, "entry_point": "vs_main", "buffers": v_layout},
        primitive={"topology": "triangle-list", "cull_mode": "none", "front_face": "ccw"},
        depth_stencil={"format": "depth24plus", "depth_write_enabled": True, "depth_compare": "less"},
        fragment={"module": mod, "entry_point": "fs_main", "targets": [{"format": "rgba8unorm"}]},
    )
    pipe_blend = dev.create_render_pipeline(
        layout="auto",
        vertex={"module": mod, "entry_point": "vs_main", "buffers": v_layout},
        primitive={"topology": "triangle-list", "cull_mode": "none", "front_face": "ccw"},
        depth_stencil={"format": "depth24plus", "depth_write_enabled": False, "depth_compare": "less"},
        fragment={
            "module": mod,
            "entry_point": "fs_main",
            "targets": [
                {
                    "format": "rgba8unorm",
                    "blend": {
                        "color": {"src_factor": "src-alpha", "dst_factor": "one-minus-src-alpha", "operation": "add"},
                        "alpha": {"src_factor": "one", "dst_factor": "one-minus-src-alpha", "operation": "add"},
                    },
                }
            ],
        },
    )

    black_tex = _make_rgba_tex(dev, np.zeros((4, 4, 3), dtype=np.uint8))
    samp_clamp = dev.create_sampler(mag_filter="linear", min_filter="linear", address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge")
    samp_rep = dev.create_sampler(mag_filter="linear", min_filter="linear", address_mode_u="repeat", address_mode_v="repeat")

    # Prepare GPU resources for every material batch
    prepared = []
    alpha_code_map = {"OPAQUE": 0.0, "MASK": 1.0, "BLEND": 2.0}
    for b in batches:
        mat = b.material
        u_arr = base_u.copy()
        u_arr[32] = alpha_code_map.get(mat.alpha_mode, 0.0)
        u_arr[33] = float(mat.alpha_cutoff)
        u_arr[34] = float(mat.emissive_strength) if mat.has_emissive else 0.0
        u_arr[35] = float(mat.transmission_factor)

        v_buf = dev.create_buffer_with_data(data=b.verts.tobytes(), usage=wgpu.BufferUsage.VERTEX)
        i_buf = dev.create_buffer_with_data(data=b.tris.reshape(-1).tobytes(), usage=wgpu.BufferUsage.INDEX)
        w_buf = dev.create_buffer_with_data(data=b.edges.reshape(-1).tobytes(), usage=wgpu.BufferUsage.INDEX) if b.edges.size > 0 else None
        u_buf = dev.create_buffer_with_data(data=u_arr.tobytes(), usage=wgpu.BufferUsage.UNIFORM)

        t_alb = _make_rgba_tex(dev, mat.base_color_rgba)
        t_orm = _make_rgba_tex(dev, mat.orm)
        t_nrm = _make_rgba_tex(dev, mat.normal)
        t_em = _make_rgba_tex(dev, mat.emissive) if (mat.has_emissive and mat.emissive is not None) else black_tex
        samp = samp_rep if mat.wrap_repeat else samp_clamp

        if mat.alpha_mode == "BLEND":
            pipe = pipe_blend
        elif mat.alpha_mode == "MASK" or mat.double_sided:
            pipe = pipe_nocull
        else:
            pipe = pipe_opaque

        bg = dev.create_bind_group(
            layout=pipe.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": u_buf, "offset": 0, "size": u_buf.size}},
                {"binding": 1, "resource": samp},
                {"binding": 2, "resource": t_alb.create_view()},
                {"binding": 3, "resource": t_orm.create_view()},
                {"binding": 4, "resource": t_nrm.create_view()},
                {"binding": 5, "resource": t_em.create_view()},
            ],
        )
        prepared.append((b, pipe, bg, v_buf, i_buf, w_buf, u_arr, samp, t_alb, t_orm, t_nrm, t_em))

    enc = dev.create_command_encoder()
    rp = enc.begin_render_pass(
        color_attachments=[
            {
                "view": color_tex.create_view(),
                "resolve_target": None,
                "clear_value": (bg_rgb[0], bg_rgb[1], bg_rgb[2], 1.0),
                "load_op": "clear",
                "store_op": "store",
            }
        ],
        depth_stencil_attachment={
            "view": depth_tex.create_view(),
            "depth_clear_value": 1.0,
            "depth_load_op": "clear",
            "depth_store_op": "store",
        },
    )
    for b, pipe, bg, v_buf, i_buf, _w_buf, *_rest in prepared:
        rp.set_pipeline(pipe)
        rp.set_bind_group(0, bg)
        rp.set_vertex_buffer(0, v_buf)
        rp.set_index_buffer(i_buf, "uint32")
        rp.draw_indexed(int(b.tris.size), 1, 0, 0, 0)
    rp.end()
    dev.queue.submit([enc.finish()])

    if wireframe_overlay and any(p[5] is not None for p in prepared):
        pipe_line = dev.create_render_pipeline(
            layout="auto",
            vertex={"module": mod, "entry_point": "vs_main", "buffers": v_layout},
            primitive={"topology": "line-list"},
            depth_stencil={"format": "depth24plus", "depth_write_enabled": False, "depth_compare": "less-equal"},
            fragment={"module": mod, "entry_point": "fs_main", "targets": [{"format": "rgba8unorm"}]},
        )
        enc2 = dev.create_command_encoder()
        rp2 = enc2.begin_render_pass(
            color_attachments=[{"view": color_tex.create_view(), "load_op": "load", "store_op": "store"}],
            depth_stencil_attachment={"view": depth_tex.create_view(), "depth_load_op": "load", "depth_store_op": "store"},
        )
        rp2.set_pipeline(pipe_line)
        for b, _pipe, _bg, v_buf, _i_buf, w_buf, u_arr, samp, t_alb, t_orm, t_nrm, t_em in prepared:
            if w_buf is None:
                continue
            uw = u_arr.copy()
            uw[28] = 3.0
            uw_buf = dev.create_buffer_with_data(data=uw.tobytes(), usage=wgpu.BufferUsage.UNIFORM)
            bg_w = dev.create_bind_group(
                layout=pipe_line.get_bind_group_layout(0),
                entries=[
                    {"binding": 0, "resource": {"buffer": uw_buf, "offset": 0, "size": uw_buf.size}},
                    {"binding": 1, "resource": samp},
                    {"binding": 2, "resource": t_alb.create_view()},
                    {"binding": 3, "resource": t_orm.create_view()},
                    {"binding": 4, "resource": t_nrm.create_view()},
                    {"binding": 5, "resource": t_em.create_view()},
                ],
            )
            rp2.set_bind_group(0, bg_w)
            rp2.set_vertex_buffer(0, v_buf)
            rp2.set_index_buffer(w_buf, "uint32")
            rp2.draw_indexed(int(b.edges.size), 1, 0, 0, 0)
        rp2.end()
        dev.queue.submit([enc2.finish()])

    rgba = ctx.read_rgba8_texture(color_tex, width, height)
    return rgba[:, :, :3]


def _render_view_cpu(
    batches: list[_MaterialDrawBatch],
    view_proj: np.ndarray,
    *,
    width: int = 512,
    height: int = 512,
    clay: bool = False,
) -> np.ndarray:
    """Deterministic multi-material z-buffered CPU fallback rasterizer."""
    img = np.full((height, width, 3), 38, dtype=np.float32)
    zbuf = np.full((height, width), 1e9, dtype=np.float32)
    light = np.array([0.62, 0.85, 0.52], dtype=np.float32)
    light /= np.linalg.norm(light)

    for b in batches:
        if b.tris.shape[0] == 0:
            continue
        mat = b.material
        pos = b.verts[:, 0:3]
        nrm = b.verts[:, 3:6]
        uv = b.verts[:, 10:12]
        ones = np.ones((len(pos), 1), dtype=np.float32)
        clip = np.concatenate([pos, ones], axis=1) @ view_proj.T
        w_safe = np.where(np.abs(clip[:, 3:4]) > 1e-6, clip[:, 3:4], 1.0)
        ndc = clip[:, :3] / w_safe
        sx = (ndc[:, 0] * 0.5 + 0.5) * (width - 1)
        sy = (0.5 - ndc[:, 1] * 0.5) * (height - 1)
        sz = ndc[:, 2]

        bc_rgba = mat.base_color_rgba
        th, tw, _ = bc_rgba.shape
        is_double = mat.double_sided or mat.alpha_mode != "OPAQUE"

        for i0, i1, i2 in b.tris:
            x0, y0, x1, y1, x2, y2 = sx[i0], sy[i0], sx[i1], sy[i1], sx[i2], sy[i2]
            area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            if (not is_double) and area >= 0:
                continue
            bx0 = max(0, int(math.floor(min(x0, x1, x2))))
            bx1 = min(width - 1, int(math.ceil(max(x0, x1, x2))))
            by0 = max(0, int(math.floor(min(y0, y1, y2))))
            by1 = min(height - 1, int(math.ceil(max(y0, y1, y2))))
            if bx1 < bx0 or by1 < by0:
                continue
            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) < 1e-6:
                continue
            inv_d = 1.0 / denom
            xs = np.arange(bx0, bx1 + 1, dtype=np.float32)
            ys = np.arange(by0, by1 + 1, dtype=np.float32)
            gx, gy = np.meshgrid(xs, ys)
            w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) * inv_d
            w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) * inv_d
            w2 = 1.0 - w0 - w1
            inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            if not np.any(inside):
                continue
            z_i = w0 * sz[i0] + w1 * sz[i1] + w2 * sz[i2]
            ry, rx = np.nonzero(inside)
            py, px = ry + by0, rx + bx0
            zv = z_i[inside]
            vis = zv < zbuf[py, px]
            if not np.any(vis):
                continue
            py, px = py[vis], px[vis]
            zv = zv[vis]
            vw0, vw1, vw2 = w0[inside][vis], w1[inside][vis], w2[inside][vis]
            uvi = vw0[:, None] * uv[i0] + vw1[:, None] * uv[i1] + vw2[:, None] * uv[i2]
            if mat.wrap_repeat:
                tx = (np.floor(uvi[:, 0] * tw).astype(np.int32)) % tw
                ty = (np.floor((1.0 - uvi[:, 1]) * th).astype(np.int32)) % th
            else:
                tx = np.clip((uvi[:, 0] * (tw - 1)).astype(np.int32), 0, tw - 1)
                ty = np.clip(((1.0 - uvi[:, 1]) * (th - 1)).astype(np.int32), 0, th - 1)

            alpha_v = bc_rgba[ty, tx, 3].astype(np.float32) / 255.0
            if mat.alpha_mode == "MASK":
                keep = alpha_v >= mat.alpha_cutoff
                if not np.any(keep):
                    continue
                py, px, zv = py[keep], px[keep], zv[keep]
                vw0, vw1, vw2 = vw0[keep], vw1[keep], vw2[keep]
                tx, ty, alpha_v = tx[keep], ty[keep], alpha_v[keep]

            ni = vw0[:, None] * nrm[i0] + vw1[:, None] * nrm[i1] + vw2[:, None] * nrm[i2]
            nl = np.maximum(np.linalg.norm(ni, axis=1, keepdims=True), 1e-6)
            ni /= nl
            ndotl = np.abs(ni @ light) * 0.72 + 0.28 if is_double else np.clip(ni @ light, 0.0, 1.0) * 0.72 + 0.28
            ao = mat.orm[ty, tx, 0].astype(np.float32) / 255.0
            if clay:
                c = np.full((len(px), 3), 205.0, dtype=np.float32) * (ndotl * (0.28 + 0.72 * ao))[:, None]
            else:
                alb = bc_rgba[ty, tx, :3].astype(np.float32)
                c = alb * (ndotl * (0.32 + 0.68 * ao))[:, None]
                if mat.has_emissive and mat.emissive is not None:
                    c = np.clip(c + mat.emissive[ty, tx].astype(np.float32) * min(mat.emissive_strength, 2.5), 0.0, 255.0)
            if mat.alpha_mode == "BLEND":
                a_bl = np.clip(alpha_v * 0.65 + 0.12, 0.12, 0.92)[:, None]
                img[py, px] = img[py, px] * (1.0 - a_bl) + c * a_bl
            else:
                zbuf[py, px] = zv
                img[py, px] = c

    return np.clip(img, 0, 255).astype(np.uint8)


def _camera_matrices(
    scene: CompiledScene,
    yaw_deg: float,
    pitch_deg: float,
    *,
    ortho: bool = False,
    dist_mult: float = 2.65,
) -> tuple[np.ndarray, np.ndarray]:
    ctr = scene.bounds.center.astype(np.float64)
    rad = max(scene.bounds.radius, 0.15)
    dist = rad * dist_mult
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    eye = ctr + dist * np.array(
        [
            math.cos(pitch) * math.sin(yaw),
            math.sin(pitch),
            math.cos(pitch) * math.cos(yaw),
        ],
        dtype=np.float64,
    )
    view = mat4_look_at(eye, ctr, np.array([0.0, 1.0, 0.0]))
    if ortho:
        pad = rad * 1.25
        proj = mat4_ortho_wgpu(-pad, pad, -pad, pad, 0.02, dist * 4.0)
    else:
        proj = mat4_perspective_wgpu(42.0, 1.0, 0.02, dist * 6.0)
    return (proj @ view).astype(np.float32), eye.astype(np.float32)


def _label_tile(rgb: np.ndarray, text: str) -> np.ndarray:
    im = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(im)
    draw.rectangle([8, 8, 8 + len(text) * 8 + 14, 32], fill=(18, 20, 24))
    draw.text((15, 14), text, fill=(235, 238, 242))
    return np.asarray(im, dtype=np.uint8)


def _ensure_bundle(textures: PBRTextureSet | MaterialBundle, scene: CompiledScene) -> MaterialBundle:
    if isinstance(textures, MaterialBundle):
        return textures
    return MaterialBundle.from_single(textures, scene.material_slots)


def render_hero_preview(
    scene: CompiledScene,
    textures: PBRTextureSet | MaterialBundle,
    out_path: Path,
    *,
    size: int = 768,
    backend: str = "auto",
) -> tuple[Path, str]:
    bundle = _ensure_bundle(textures, scene)
    batches = _build_material_batches(scene, bundle)
    vp, eye = _camera_matrices(scene, yaw_deg=38.0, pitch_deg=24.0)
    ctx = get_wgpu_context(backend)
    if ctx is not None:
        try:
            rgb = _render_view_wgpu(ctx, batches, vp, eye, width=size, height=size, mode=0)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb, mode="RGB").save(out_path)
            return out_path, f"wgpu:{ctx.adapter_info.backend_type}"
        except Exception as exc:
            logger.warning("wgpu preview failed (%s); falling back to CPU", exc)
    rgb = _render_view_cpu(batches, vp, width=min(size, 512), height=min(size, 512))
    im = Image.fromarray(rgb, mode="RGB")
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.BILINEAR)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)
    return out_path, "cpu"


def render_contact_sheet(
    scene: CompiledScene,
    textures: PBRTextureSet | MaterialBundle,
    out_path: Path,
    *,
    tile_size: int = 768,
    backend: str = "auto",
) -> tuple[Path, str]:
    """Render 2x2 debug QA sheet: Hero 3/4, Back 3/4, Front Ortho, Clay GeoAO + Wireframe."""
    bundle = _ensure_bundle(textures, scene)
    batches = _build_material_batches(scene, bundle)
    ctx = get_wgpu_context(backend)
    specs = [
        ("Hero 3/4 PBR", 38.0, 24.0, False, 0, False),
        ("Back 3/4 PBR", 215.0, 22.0, False, 0, False),
        ("Front Ortho", 0.0, 2.0, True, 0, False),
        ("Clay GeoAO + Wire", 38.0, 24.0, False, 1, True),
    ]
    tiles: list[np.ndarray] = []
    used = "cpu"
    if ctx is not None:
        try:
            for label, yaw, pitch, ortho, mode, wire in specs:
                vp, eye = _camera_matrices(scene, yaw, pitch, ortho=ortho)
                raw = _render_view_wgpu(
                    ctx, batches, vp, eye, width=tile_size, height=tile_size, mode=mode, wireframe_overlay=wire
                )
                tiles.append(_label_tile(raw, label))
            used = f"wgpu:{ctx.adapter_info.backend_type}"
        except Exception as exc:
            logger.warning("wgpu contact sheet failed (%s); falling back to CPU", exc)
            tiles.clear()
    if not tiles:
        s_cpu = min(tile_size, 512)
        for label, yaw, pitch, ortho, mode, _wire in specs:
            vp, _eye = _camera_matrices(scene, yaw, pitch, ortho=ortho)
            raw = _render_view_cpu(batches, vp, width=s_cpu, height=s_cpu, clay=(mode == 1))
            if s_cpu != tile_size:
                raw = np.asarray(Image.fromarray(raw).resize((tile_size, tile_size), Image.Resampling.BILINEAR))
            tiles.append(_label_tile(raw, label))
        used = "cpu"

    top = np.concatenate([tiles[0], tiles[1]], axis=1)
    bot = np.concatenate([tiles[2], tiles[3]], axis=1)
    sheet = np.concatenate([top, bot], axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet, mode="RGB").save(out_path)
    return out_path, used
