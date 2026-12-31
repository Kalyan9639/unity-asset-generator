"""Fast UV island edge-bleed dilation padding: GPU Jump-Flooding (JFA) + CPU fallback."""

from __future__ import annotations

import numpy as np
import wgpu

from assetforge.compute.wgpu_context import WgpuContext, get_wgpu_context

EMPTY_SEED = 0xFFFFFFFF


def compute_jfa_nearest_seeds_wgpu(
    ctx: WgpuContext,
    valid_mask: np.ndarray,
    *,
    max_radius: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Jump-Flooding Algorithm on wgpu returning (seed_y, seed_x, has_seed) maps."""
    h, w = valid_mask.shape
    n = h * w
    if not np.any(valid_mask):
        z = np.zeros((h, w), dtype=np.int32)
        return z, z, np.zeros((h, w), dtype=bool)
    if np.all(valid_mask):
        ys, xs = np.indices((h, w), dtype=np.int32)
        return ys, xs, np.ones((h, w), dtype=bool)

    dev = ctx.device
    cov_u32 = np.ascontiguousarray(valid_mask.astype(np.uint32).ravel())
    buf_cov = dev.create_buffer_with_data(data=cov_u32.tobytes(), usage=wgpu.BufferUsage.STORAGE)
    buf_a = dev.create_buffer(
        size=n * 4,
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
    )
    buf_b = dev.create_buffer(
        size=n * 4,
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
    )

    mod = ctx.shader("jfa_dilation.wgsl")
    pipe_init = dev.create_compute_pipeline(
        layout="auto", compute={"module": mod, "entry_point": "init_seeds"}
    )
    pipe_step = dev.create_compute_pipeline(
        layout="auto", compute={"module": mod, "entry_point": "jfa_step"}
    )

    wg_x = (w + 15) // 16
    wg_y = (h + 15) // 16

    # Pick initial power-of-two step covering at least max_radius (min 16, max dim//2)
    target = max(16, int(max_radius))
    step = 1
    while step < target and step * 2 <= max(h, w):
        step *= 2
    steps: list[int] = []
    s = step
    while s >= 1:
        steps.append(s)
        s //= 2

    # Pre-create uniform buffers (one per step so all dispatches run in ONE command encoder!)
    u_init = dev.create_buffer_with_data(
        data=np.array([w, h, 1, 0], dtype=np.uint32).tobytes(),
        usage=wgpu.BufferUsage.UNIFORM,
    )
    bg_init = dev.create_bind_group(
        layout=pipe_init.get_bind_group_layout(0),
        entries=[
            {"binding": 0, "resource": {"buffer": u_init, "offset": 0, "size": u_init.size}},
            {"binding": 1, "resource": {"buffer": buf_cov, "offset": 0, "size": buf_cov.size}},
            {"binding": 2, "resource": {"buffer": buf_a, "offset": 0, "size": buf_a.size}},
        ],
    )

    step_bgs: list[wgpu.GPUBindGroup] = []
    src_buf, dst_buf = buf_a, buf_b
    for st in steps:
        u_st = dev.create_buffer_with_data(
            data=np.array([w, h, st, 0], dtype=np.uint32).tobytes(),
            usage=wgpu.BufferUsage.UNIFORM,
        )
        bg = dev.create_bind_group(
            layout=pipe_step.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": u_st, "offset": 0, "size": u_st.size}},
                {"binding": 1, "resource": {"buffer": src_buf, "offset": 0, "size": src_buf.size}},
                {"binding": 2, "resource": {"buffer": dst_buf, "offset": 0, "size": dst_buf.size}},
            ],
        )
        step_bgs.append(bg)
        src_buf, dst_buf = dst_buf, src_buf

    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipe_init)
    cp.set_bind_group(0, bg_init)
    cp.dispatch_workgroups(wg_x, wg_y, 1)
    cp.set_pipeline(pipe_step)
    for bg in step_bgs:
        cp.set_bind_group(0, bg)
        cp.dispatch_workgroups(wg_x, wg_y, 1)
    cp.end()
    dev.queue.submit([enc.finish()])

    # After the loop, `src_buf` holds the final result
    packed = ctx.read_u32_buffer(src_buf, n).reshape((h, w))
    has_seed = packed != np.uint32(EMPTY_SEED)
    seed_x = np.clip((packed & np.uint32(0xFFFF)).astype(np.int32), 0, w - 1)
    seed_y = np.clip(((packed >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.int32), 0, h - 1)
    return seed_y, seed_x, has_seed


def dilate_with_seeds(
    data: np.ndarray,
    valid_mask: np.ndarray,
    jfa_seeds: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Instant O(H*W) gutter dilation using precomputed JFA nearest-seed coordinates."""
    seed_y, seed_x, has_seed = jfa_seeds
    out = data.copy()
    fill = (~valid_mask) & has_seed
    if np.any(fill):
        out[fill] = data[seed_y[fill], seed_x[fill]]
    return out


def dilate_rgba_or_float(
    data: np.ndarray,
    valid_mask: np.ndarray,
    iterations: int = 12,
    *,
    jfa_seeds: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    backend: str = "auto",
) -> np.ndarray:
    """Propagate valid UV-island border values outward into empty gutter pixels.

    Uses precomputed GPU JFA seeds when provided (or computes GPU JFA for large maps),
    falling back seamlessly to exact iterative CPU dilation.
    """
    iters = max(0, int(iterations))
    if iters == 0 or np.all(valid_mask) or not np.any(valid_mask):
        return data.copy()

    if jfa_seeds is not None:
        return dilate_with_seeds(data, valid_mask, jfa_seeds)

    h, w = valid_mask.shape
    if backend != "cpu" and h * w >= 65536:
        ctx = get_wgpu_context(backend)
        if ctx is not None:
            try:
                seeds = compute_jfa_nearest_seeds_wgpu(ctx, valid_mask, max_radius=max(iters * 2, 32))
                return dilate_with_seeds(data, valid_mask, seeds)
            except Exception:
                pass

    squeeze = False
    if data.ndim == 2:
        work = data[:, :, None].astype(np.float32, copy=True)
        squeeze = True
    else:
        work = data.astype(np.float32, copy=True)
    orig_dtype = data.dtype
    mask = valid_mask.astype(bool, copy=True)
    h, w, _c = work.shape
    shifts = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))

    for _ in range(iters):
        if np.all(mask):
            break
        acc = np.zeros_like(work)
        cnt = np.zeros((h, w, 1), dtype=np.float32)
        for dy, dx in shifts:
            src_y0 = max(0, -dy)
            src_y1 = h - max(0, dy)
            src_x0 = max(0, -dx)
            src_x1 = w - max(0, dx)
            dst_y0 = max(0, dy)
            dst_y1 = h - max(0, -dy)
            dst_x0 = max(0, dx)
            dst_x1 = w - max(0, -dx)
            m_slice = mask[src_y0:src_y1, src_x0:src_x1]
            acc[dst_y0:dst_y1, dst_x0:dst_x1] += work[src_y0:src_y1, src_x0:src_x1] * m_slice[:, :, None]
            cnt[dst_y0:dst_y1, dst_x0:dst_x1] += m_slice[:, :, None]
        fill = (~mask) & (cnt[:, :, 0] > 0.0)
        if not np.any(fill):
            break
        work[fill] = acc[fill] / cnt[fill]
        mask[fill] = True

    out = work[:, :, 0] if squeeze else work
    if orig_dtype == np.uint8:
        return np.clip(np.round(out), 0, 255).astype(np.uint8)
    return out.astype(orig_dtype)
