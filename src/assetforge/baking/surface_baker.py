"""3D Surface Baker: Hardware wgpu MRT UV-space G-Buffer + BVH raycast Geometric AO + JFA seeds.

Generates per-texel:
- `world_pos (H, W, 3)` float32: exact 3D position for seamless 3D procedural noise
- `world_normal (H, W, 3)` float32: smooth interpolated outward normal
- `height (H, W)` float32: normalized [0, 1] height above ground Y_min
- `curvature (H, W)` float32: signed [-1, 1] edge convexity (positive) / concavity (negative)
- `slope (H, W)` float32: surface steepness `1 - clamp(N.y, 0, 1)` in [0, 1]
- `uv_coords (H, W, 2)` float32: canonical glTF UV coordinates matching every texel
- `part_id (H, W)` int32: owning part index (0 = empty gutter)
- `material_idx (H, W)` int32: material slot index per texel
- `geo_ao (H, W)` float32: BVH raycast cosine-weighted hemisphere ambient occlusion in [0, 1]
- `flow_map (H, W)` float32 | None: optional hydraulic erosion flow map injected by terrains
- `coverage (H, W)` bool: occupied UV island texels
- `jfa_seeds`: optional precomputed GPU Jump-Flooding nearest-seed index maps
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import wgpu

from assetforge.baking.bvh import FlatBVH, build_bvh, raycast_any_hit_cpu
from assetforge.baking.dilation import compute_jfa_nearest_seeds_wgpu
from assetforge.compute.wgpu_context import WgpuContext, get_wgpu_context
from assetforge.scene.scene import CompiledScene

logger = logging.getLogger(__name__)


@dataclass
class SurfaceBuffers:
    size: int
    coverage: np.ndarray  # bool (H, W)
    world_pos: np.ndarray  # float32 (H, W, 3)
    world_normal: np.ndarray  # float32 (H, W, 3)
    height: np.ndarray  # float32 (H, W) in [0, 1]
    curvature: np.ndarray  # float32 (H, W) in [-1, 1]
    part_id: np.ndarray  # int32 (H, W)
    geo_ao: np.ndarray  # float32 (H, W) in [0, 1]
    backend_used: str = "cpu"
    slope: np.ndarray | None = None  # float32 (H, W) in [0, 1]
    uv_coords: np.ndarray | None = None  # float32 (H, W, 2)
    material_idx: np.ndarray | None = None  # int32 (H, W)
    flow_map: np.ndarray | None = None  # float32 (H, W)
    jfa_seeds: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    gbuffer_backend: str = "cpu"


def _make_uv_grid(size: int) -> np.ndarray:
    """Return canonical glTF UV coordinates (H, W, 2) where row 0 is v≈1 (top)."""
    u = (np.arange(size, dtype=np.float32) + 0.5) / float(size)
    v = 1.0 - (np.arange(size, dtype=np.float32) + 0.5) / float(size)
    gu, gv = np.meshgrid(u, v)
    return np.stack([gu, gv], axis=-1).astype(np.float32)


def _resample_2d_bilinear(grid: np.ndarray, target_size: int) -> np.ndarray:
    """Fast bilinear resample of a 2D float32 grid to (target_size, target_size)."""
    sh, sw = grid.shape
    if sh == target_size and sw == target_size:
        return grid.astype(np.float32, copy=False)
    ys = np.linspace(0.0, sh - 1.0, target_size, dtype=np.float32)
    xs = np.linspace(0.0, sw - 1.0, target_size, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, sh - 1)
    x1 = np.minimum(x0 + 1, sw - 1)
    fy = (ys - y0)[:, None]
    fx = (xs - x0)[None, :]
    g00 = grid[y0[:, None], x0[None, :]]
    g10 = grid[y0[:, None], x1[None, :]]
    g01 = grid[y1[:, None], x0[None, :]]
    g11 = grid[y1[:, None], x1[None, :]]
    top = g00 * (1.0 - fx) + g10 * fx
    bot = g01 * (1.0 - fx) + g11 * fx
    return (top * (1.0 - fy) + bot * fy).astype(np.float32)


def _rasterize_uv_gbuffer_wgpu(
    ctx: WgpuContext,
    scene: CompiledScene,
    size: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Hardware 3-MRT rgba32float UV-space rasterizer on wgpu (Intel UHD / WARP / dGPU)."""
    h = w = size
    y_min = float(scene.bounds.min_pt[1])
    y_span = max(float(scene.bounds.size[1]), 1e-4)
    slot_to_idx = {s: i for i, s in enumerate(scene.material_slots)}

    v_chunks: list[np.ndarray] = []
    i_chunks: list[np.ndarray] = []
    v_offset = 0

    for cp in scene.parts:
        m = cp.mesh
        if m.num_triangles == 0:
            continue
        nv = m.num_vertices
        curv_v = m.vert_attrs.get("curvature")
        if curv_v is None or len(curv_v) != nv:
            curv_v = np.zeros(nv, dtype=np.float32)
        verts = np.zeros((nv, 12), dtype=np.float32)
        verts[:, 0:3] = m.positions
        verts[:, 3:6] = m.normals
        verts[:, 6:8] = m.uvs
        verts[:, 8] = curv_v
        verts[:, 9] = float(cp.part_id)
        verts[:, 10] = float(slot_to_idx.get(cp.material_slot, 0))
        v_chunks.append(verts)
        i_chunks.append((m.indices.astype(np.uint32) + np.uint32(v_offset)).ravel())
        v_offset += nv

    if not v_chunks:
        return (
            np.zeros((h, w), dtype=bool),
            np.zeros((h, w, 3), dtype=np.float32),
            np.zeros((h, w, 3), dtype=np.float32),
            np.zeros((h, w), dtype=np.float32),
            np.zeros((h, w), dtype=np.float32),
            np.zeros((h, w), dtype=np.int32),
            np.zeros((h, w), dtype=np.float32),
            np.zeros((h, w), dtype=np.int32),
        )

    all_verts = np.ascontiguousarray(np.concatenate(v_chunks, axis=0), dtype=np.float32)
    all_idx = np.ascontiguousarray(np.concatenate(i_chunks, axis=0), dtype=np.uint32)

    dev = ctx.device
    vbuf = dev.create_buffer_with_data(data=all_verts.tobytes(), usage=wgpu.BufferUsage.VERTEX)
    ibuf = dev.create_buffer_with_data(data=all_idx.tobytes(), usage=wgpu.BufferUsage.INDEX)
    ubuf = dev.create_buffer_with_data(
        data=np.array([y_min, 1.0 / y_span, 0.0, 0.0], dtype=np.float32).tobytes(),
        usage=wgpu.BufferUsage.UNIFORM,
    )

    tex_usage = wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC
    tex_pos = dev.create_texture(
        size=(w, h, 1), format="rgba32float", usage=tex_usage, label="gbuf_pos_cov"
    )
    tex_nrm = dev.create_texture(
        size=(w, h, 1), format="rgba32float", usage=tex_usage, label="gbuf_nrm_curv"
    )
    tex_meta = dev.create_texture(
        size=(w, h, 1), format="rgba32float", usage=tex_usage, label="gbuf_meta"
    )

    mod = ctx.shader("bake_gbuffer.wgsl")
    pipeline = dev.create_render_pipeline(
        layout="auto",
        vertex={
            "module": mod,
            "entry_point": "vs_main",
            "buffers": [
                {
                    "array_stride": 48,
                    "step_mode": "vertex",
                    "attributes": [
                        {"format": "float32x3", "offset": 0, "shader_location": 0},
                        {"format": "float32x3", "offset": 12, "shader_location": 1},
                        {"format": "float32x2", "offset": 24, "shader_location": 2},
                        {"format": "float32x4", "offset": 32, "shader_location": 3},
                    ],
                }
            ],
        },
        primitive={"topology": "triangle-list", "cull_mode": "none"},
        fragment={
            "module": mod,
            "entry_point": "fs_main",
            "targets": [
                {"format": "rgba32float"},
                {"format": "rgba32float"},
                {"format": "rgba32float"},
            ],
        },
    )
    bg = dev.create_bind_group(
        layout=pipeline.get_bind_group_layout(0),
        entries=[{"binding": 0, "resource": {"buffer": ubuf, "offset": 0, "size": ubuf.size}}],
    )

    enc = dev.create_command_encoder()
    rp = enc.begin_render_pass(
        color_attachments=[
            {
                "view": tex_pos.create_view(),
                "load_op": "clear",
                "store_op": "store",
                "clear_value": (0.0, 0.0, 0.0, 0.0),
            },
            {
                "view": tex_nrm.create_view(),
                "load_op": "clear",
                "store_op": "store",
                "clear_value": (0.0, 0.0, 0.0, 0.0),
            },
            {
                "view": tex_meta.create_view(),
                "load_op": "clear",
                "store_op": "store",
                "clear_value": (0.0, 0.0, 0.0, 0.0),
            },
        ]
    )
    rp.set_pipeline(pipeline)
    rp.set_bind_group(0, bg)
    rp.set_vertex_buffer(0, vbuf)
    rp.set_index_buffer(ibuf, "uint32")
    rp.draw_indexed(int(all_idx.size), 1, 0, 0, 0)
    rp.end()
    dev.queue.submit([enc.finish()])

    t0 = ctx.read_rgba32f_texture(tex_pos, w, h)
    t1 = ctx.read_rgba32f_texture(tex_nrm, w, h)
    t2 = ctx.read_rgba32f_texture(tex_meta, w, h)

    coverage = t0[:, :, 3] > 0.5
    world_pos = np.where(coverage[:, :, None], t0[:, :, :3], 0.0).astype(np.float32)
    world_nrm = np.where(coverage[:, :, None], t1[:, :, :3], 0.0).astype(np.float32)
    curvature = np.where(coverage, np.clip(t1[:, :, 3], -1.0, 1.0), 0.0).astype(np.float32)
    height = np.where(coverage, np.clip(t2[:, :, 0], 0.0, 1.0), 0.0).astype(np.float32)
    part_id = np.where(coverage, np.rint(t2[:, :, 1]).astype(np.int32), 0).astype(np.int32)
    slope = np.where(coverage, np.clip(t2[:, :, 2], 0.0, 1.0), 0.0).astype(np.float32)
    material_idx = np.where(coverage, np.rint(t2[:, :, 3]).astype(np.int32), 0).astype(np.int32)
    return coverage, world_pos, world_nrm, height, curvature, part_id, slope, material_idx


def _rasterize_uv_gbuffer(scene: CompiledScene, size: int) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Pure-NumPy CPU fallback rasterizer for every triangle into UV0 texture space."""
    h = w = size
    coverage = np.zeros((h, w), dtype=bool)
    world_pos = np.zeros((h, w, 3), dtype=np.float32)
    world_nrm = np.zeros((h, w, 3), dtype=np.float32)
    height = np.zeros((h, w), dtype=np.float32)
    curvature = np.zeros((h, w), dtype=np.float32)
    part_id = np.zeros((h, w), dtype=np.int32)
    slope = np.zeros((h, w), dtype=np.float32)
    material_idx = np.zeros((h, w), dtype=np.int32)

    y_min = float(scene.bounds.min_pt[1])
    y_span = max(float(scene.bounds.size[1]), 1e-4)
    slot_to_idx = {s: i for i, s in enumerate(scene.material_slots)}

    for cp in scene.parts:
        m = cp.mesh
        if m.num_triangles == 0:
            continue
        curv_v = m.vert_attrs.get("curvature", np.zeros(m.num_vertices, dtype=np.float32))
        uvs = m.uvs
        pos = m.positions
        nrm = m.normals
        pid = int(cp.part_id)
        midx = int(slot_to_idx.get(cp.material_slot, 0))

        # UV -> pixel coords (glTF v=0 is bottom, image row 0 is top -> flip Y to match PNG top-down)
        px_x = uvs[:, 0] * float(w - 1)
        px_y = (1.0 - uvs[:, 1]) * float(h - 1)

        for tri in m.indices:
            i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
            x0, y0 = float(px_x[i0]), float(px_y[i0])
            x1, y1 = float(px_x[i1]), float(px_y[i1])
            x2, y2 = float(px_x[i2]), float(px_y[i2])

            bx0 = max(0, int(math.floor(min(x0, x1, x2))))
            bx1 = min(w - 1, int(math.ceil(max(x0, x1, x2))))
            by0 = max(0, int(math.floor(min(y0, y1, y2))))
            by1 = min(h - 1, int(math.ceil(max(y0, y1, y2))))
            if bx1 < bx0 or by1 < by0:
                continue

            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) < 1e-8:
                continue
            inv_denom = 1.0 / denom

            xs = np.arange(bx0, bx1 + 1, dtype=np.float32)
            ys = np.arange(by0, by1 + 1, dtype=np.float32)
            gx, gy = np.meshgrid(xs, ys)

            w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) * inv_denom
            w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) * inv_denom
            w2 = 1.0 - w0 - w1

            eps = -0.02
            inside = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
            if not np.any(inside):
                continue

            iw0 = np.clip(w0[inside], 0.0, 1.0)
            iw1 = np.clip(w1[inside], 0.0, 1.0)
            iw2 = np.clip(w2[inside], 0.0, 1.0)
            ws = np.maximum(iw0 + iw1 + iw2, 1e-8)
            iw0 /= ws
            iw1 /= ws
            iw2 /= ws

            ry, rx = np.nonzero(inside)
            ry = ry + by0
            rx = rx + bx0

            p_interp = iw0[:, None] * pos[i0] + iw1[:, None] * pos[i1] + iw2[:, None] * pos[i2]
            n_interp = iw0[:, None] * nrm[i0] + iw1[:, None] * nrm[i1] + iw2[:, None] * nrm[i2]
            nl = np.linalg.norm(n_interp, axis=1, keepdims=True)
            n_interp = n_interp / np.where(nl > 1e-8, nl, 1.0)
            c_interp = iw0 * float(curv_v[i0]) + iw1 * float(curv_v[i1]) + iw2 * float(curv_v[i2])

            world_pos[ry, rx] = p_interp
            world_nrm[ry, rx] = n_interp
            height[ry, rx] = np.clip((p_interp[:, 1] - y_min) / y_span, 0.0, 1.0)
            curvature[ry, rx] = np.clip(c_interp, -1.0, 1.0)
            slope[ry, rx] = np.clip(1.0 - np.clip(n_interp[:, 1], 0.0, 1.0), 0.0, 1.0)
            part_id[ry, rx] = pid
            material_idx[ry, rx] = midx
            coverage[ry, rx] = True

    return coverage, world_pos, world_nrm, height, curvature, part_id, slope, material_idx


def _bake_ao_wgpu(
    ctx: WgpuContext,
    bvh: FlatBVH,
    coverage: np.ndarray,
    world_pos: np.ndarray,
    world_nrm: np.ndarray,
    ao_rays: int,
    max_dist: float,
    seed: int,
) -> np.ndarray:
    """Dispatch WGSL BVH-accelerated hemisphere raycast AO over occupied texels."""
    h, w = coverage.shape
    ys, xs = np.nonzero(coverage)
    n_texels = len(ys)
    out_ao = np.ones((h, w), dtype=np.float32)
    if n_texels == 0 or bvh.tri_v0.shape[0] == 0 or ao_rays <= 0:
        return out_ao

    pos_buf_arr = np.zeros((n_texels, 4), dtype=np.float32)
    pos_buf_arr[:, :3] = world_pos[ys, xs]
    nrm_buf_arr = np.zeros((n_texels, 4), dtype=np.float32)
    nrm_buf_arr[:, :3] = world_nrm[ys, xs]

    nodes_bytes = bvh.packed_nodes_bytes()
    tris_bytes = bvh.packed_tris_bytes()
    params_u32 = np.array([n_texels, ao_rays, 0, seed & 0xFFFFFFFF], dtype=np.uint32)
    params_u32[2] = np.float32(max_dist).view(np.uint32)

    dev = ctx.device
    buf_params = dev.create_buffer_with_data(data=params_u32.tobytes(), usage=wgpu.BufferUsage.UNIFORM)
    buf_nodes = dev.create_buffer_with_data(data=nodes_bytes, usage=wgpu.BufferUsage.STORAGE)
    buf_tris = dev.create_buffer_with_data(data=tris_bytes, usage=wgpu.BufferUsage.STORAGE)
    buf_pos = dev.create_buffer_with_data(data=pos_buf_arr.tobytes(), usage=wgpu.BufferUsage.STORAGE)
    buf_nrm = dev.create_buffer_with_data(data=nrm_buf_arr.tobytes(), usage=wgpu.BufferUsage.STORAGE)
    buf_out = dev.create_buffer(
        size=n_texels * 4,
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
    )

    mod = ctx.shader("bake_ao.wgsl")
    pipeline = dev.create_compute_pipeline(
        layout="auto",
        compute={"module": mod, "entry_point": "main"},
    )
    bg = dev.create_bind_group(
        layout=pipeline.get_bind_group_layout(0),
        entries=[
            {"binding": 0, "resource": {"buffer": buf_params, "offset": 0, "size": buf_params.size}},
            {"binding": 1, "resource": {"buffer": buf_nodes, "offset": 0, "size": buf_nodes.size}},
            {"binding": 2, "resource": {"buffer": buf_tris, "offset": 0, "size": buf_tris.size}},
            {"binding": 3, "resource": {"buffer": buf_pos, "offset": 0, "size": buf_pos.size}},
            {"binding": 4, "resource": {"buffer": buf_nrm, "offset": 0, "size": buf_nrm.size}},
            {"binding": 5, "resource": {"buffer": buf_out, "offset": 0, "size": buf_out.size}},
        ],
    )

    wg_count = (n_texels + 63) // 64
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipeline)
    cp.set_bind_group(0, bg)
    cp.dispatch_workgroups(wg_count, 1, 1)
    cp.end()
    dev.queue.submit([enc.finish()])

    ao_vals = ctx.read_float_buffer(buf_out, n_texels)
    out_ao[ys, xs] = np.clip(ao_vals, 0.0, 1.0)
    return out_ao


def _bake_ao_cpu(
    bvh: FlatBVH,
    coverage: np.ndarray,
    world_pos: np.ndarray,
    world_nrm: np.ndarray,
    ao_rays: int,
    max_dist: float,
    seed: int,
) -> np.ndarray:
    """Deterministic CPU fallback Geometric AO (subsampled grid + upsample for speed on CPU)."""
    h, w = coverage.shape
    out_ao = np.ones((h, w), dtype=np.float32)
    if bvh.tri_v0.shape[0] == 0 or ao_rays <= 0:
        return out_ao

    stride = 4 if h >= 512 else (2 if h >= 256 else 1)
    sub_cov = coverage[::stride, ::stride]
    sy, sx = np.nonzero(sub_cov)
    if len(sy) == 0:
        return out_ao

    ry = sy * stride
    rx = sx * stride
    pts = world_pos[ry, rx]
    nrms = world_nrm[ry, rx]
    n_pts = len(pts)

    ref = np.where(
        np.abs(nrms[:, 0:1]) > 0.85,
        np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )
    tx = np.cross(nrms, ref)
    tx /= np.maximum(np.linalg.norm(tx, axis=1, keepdims=True), 1e-6)
    ty = np.cross(nrms, tx)

    rays = min(int(ao_rays), 16)
    golden = 2.399963229728653
    ao_accum = np.zeros(n_pts, dtype=np.float32)
    origins = pts + nrms * np.float32(max_dist * 0.006)
    bias_min = max_dist * 0.004

    for ri in range(rays):
        u = (ri + 0.5) / float(rays)
        r = math.sqrt(u)
        theta = golden * ri + (seed % 997) * 0.013
        lx = r * math.cos(theta)
        ly = r * math.sin(theta)
        lz = math.sqrt(max(0.0, 1.0 - u))
        dirs = tx * np.float32(lx) + ty * np.float32(ly) + nrms * np.float32(lz)
        hits = raycast_any_hit_cpu(bvh, origins, dirs, t_min=bias_min, t_max=max_dist)
        ao_accum += (~hits).astype(np.float32)

    sub_ao = np.ones(sub_cov.shape, dtype=np.float32)
    sub_ao[sy, sx] = ao_accum / float(rays)
    full = np.repeat(np.repeat(sub_ao, stride, axis=0), stride, axis=1)[:h, :w]
    out_ao[coverage] = np.clip(full[coverage], 0.0, 1.0)
    return out_ao


def bake_surface_buffers(
    scene: CompiledScene,
    *,
    size: int = 1024,
    ao_rays: int = 32,
    backend: str = "auto",
    seed: int = 42,
    padding_px: int = 12,
) -> SurfaceBuffers:
    """Bake 3D world-space surface G-buffer (GPU MRT or CPU) + BVH Geometric AO + JFA seeds."""
    ctx = get_wgpu_context(backend)
    gbuf_backend = "cpu"
    if ctx is not None:
        try:
            cov, wpos, wnrm, hmap, cmap, pid, slp, midx = _rasterize_uv_gbuffer_wgpu(ctx, scene, size)
            gbuf_backend = f"wgpu:{ctx.adapter_info.backend_type}"
        except Exception as exc:
            logger.warning("wgpu MRT G-buffer rasterizer failed (%s); falling back to CPU", exc)
            cov, wpos, wnrm, hmap, cmap, pid, slp, midx = _rasterize_uv_gbuffer(scene, size)
            gbuf_backend = "cpu"
    else:
        cov, wpos, wnrm, hmap, cmap, pid, slp, midx = _rasterize_uv_gbuffer(scene, size)

    # Precompute JFA nearest-seed map once on GPU so all PBR texture dilations run in ~1 ms
    jfa_seeds = None
    if ctx is not None and np.any(cov) and not np.all(cov):
        try:
            jfa_seeds = compute_jfa_nearest_seeds_wgpu(ctx, cov, max_radius=max(padding_px * 2, 32))
        except Exception:
            jfa_seeds = None

    backend_used = gbuf_backend
    geo_ao: np.ndarray | None = None
    if ao_rays > 0:
        all_pos, _all_nrm, all_idx = scene.combined_world_triangles()
        bvh = build_bvh(all_pos, all_idx, max_leaf=4)
        max_dist = max(0.08, float(scene.bounds.radius) * 0.72)

        if ctx is not None:
            try:
                geo_ao = _bake_ao_wgpu(
                    ctx, bvh, cov, wpos, wnrm, ao_rays=ao_rays, max_dist=max_dist, seed=seed
                )
                backend_used = f"wgpu:{ctx.adapter_info.backend_type}"
            except Exception:
                geo_ao = None

        if geo_ao is None:
            geo_ao = _bake_ao_cpu(
                bvh, cov, wpos, wnrm, ao_rays=ao_rays, max_dist=max_dist, seed=seed
            )
            backend_used = "cpu"
    else:
        geo_ao = np.ones((size, size), dtype=np.float32)

    uv_coords = _make_uv_grid(size)

    # Optional terrain hydraulic flow map injected via Scene metadata
    flow_map = None
    raw_flow = scene.metadata.get("flow_map") if isinstance(scene.metadata, dict) else None
    if isinstance(raw_flow, np.ndarray) and raw_flow.ndim == 2:
        # Match UV v=1 top row orientation
        flow_map = _resample_2d_bilinear(raw_flow[::-1, :], size)

    return SurfaceBuffers(
        size=size,
        coverage=cov,
        world_pos=wpos,
        world_normal=wnrm,
        height=hmap,
        curvature=cmap,
        part_id=pid,
        geo_ao=geo_ao,
        backend_used=backend_used,
        slope=slp,
        uv_coords=uv_coords,
        material_idx=midx,
        flow_map=flow_map,
        jfa_seeds=jfa_seeds,
        gbuffer_backend=gbuf_backend,
    )
