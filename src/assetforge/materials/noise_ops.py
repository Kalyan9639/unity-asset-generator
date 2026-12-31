"""Deterministic 2D tileable (wrapped-lattice) & 3D noise/image ops for PBR synthesis."""

from __future__ import annotations

import numpy as np
import wgpu

from assetforge.compute.wgpu_context import WgpuContext


def hash2_wrapped(ix: np.ndarray, iy: np.ndarray, period_x: int, period_y: int, seed: int) -> np.ndarray:
    px = np.mod(ix, period_x).astype(np.uint32)
    py = np.mod(iy, period_y).astype(np.uint32)
    s_term = np.uint32(((seed & 0xFFFFFFFF) * 1274126177) & 0xFFFFFFFF)
    with np.errstate(over="ignore"):
        h = px * np.uint32(374761393) + py * np.uint32(668265263) + s_term
        h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
        h = h ^ (h >> np.uint32(16))
    return (h.astype(np.float32) * (1.0 / 4294967296.0)).astype(np.float32)


def value_noise_2d_tile(size: int, freq_x: int = 8, freq_y: int = 8, seed: int = 42) -> np.ndarray:
    """Strictly seamless wrapped-lattice 2D smooth value noise in [0, 1]."""
    px = max(1, int(freq_x))
    py = max(1, int(freq_y))
    xs = (np.arange(size, dtype=np.float32) / float(size)) * float(px)
    ys = (np.arange(size, dtype=np.float32) / float(size)) * float(py)
    gx, gy = np.meshgrid(xs, ys)
    ix = np.floor(gx).astype(np.int32)
    iy = np.floor(gy).astype(np.int32)
    fx = gx - ix
    fy = gy - iy
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)

    c00 = hash2_wrapped(ix, iy, px, py, seed)
    c10 = hash2_wrapped(ix + 1, iy, px, py, seed)
    c01 = hash2_wrapped(ix, iy + 1, px, py, seed)
    c11 = hash2_wrapped(ix + 1, iy + 1, px, py, seed)
    x0 = c00 + ux * (c10 - c00)
    x1 = c01 + ux * (c11 - c01)
    return (x0 + uy * (x1 - x0)).astype(np.float32)


def fbm_2d_tile(
    size: int,
    base_freq_x: int = 6,
    base_freq_y: int = 6,
    octaves: int = 4,
    gain: float = 0.5,
    seed: int = 42,
) -> np.ndarray:
    """Seamless multi-octave 2D tileable fBm in [0, 1]."""
    out = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    fx = max(1, int(base_freq_x))
    fy = max(1, int(base_freq_y))
    for i in range(max(1, octaves)):
        out += value_noise_2d_tile(size, fx, fy, seed=seed + i * 7919) * np.float32(amp)
        norm += amp
        fx *= 2
        fy *= 2
        amp *= gain
    return np.clip(out / max(norm, 1e-6), 0.0, 1.0).astype(np.float32)


def worley_2d_tile(size: int, cells: int = 8, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Seamless wrapped-lattice 2D Worley returning (F1, F2-F1) normalized to [0, 1]."""
    nc = max(2, int(cells))
    xs = (np.arange(size, dtype=np.float32) / float(size)) * float(nc)
    ys = (np.arange(size, dtype=np.float32) / float(size)) * float(nc)
    gx, gy = np.meshgrid(xs, ys)
    ix = np.floor(gx).astype(np.int32)
    iy = np.floor(gy).astype(np.int32)
    fx = gx - ix
    fy = gy - iy

    f1 = np.full((size, size), 1e9, dtype=np.float32)
    f2 = np.full((size, size), 1e9, dtype=np.float32)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            jx = hash2_wrapped(ix + ox, iy + oy, nc, nc, seed)
            jy = hash2_wrapped(ix + ox, iy + oy, nc, nc, seed + 4099)
            dx = (ox + jx) - fx
            dy = (oy + jy) - fy
            d = np.sqrt(dx * dx + dy * dy)
            closer1 = d < f1
            f2 = np.where(closer1, f1, np.minimum(f2, d))
            f1 = np.where(closer1, d, f1)
    return (np.clip(f1 / 1.2, 0.0, 1.0), np.clip((f2 - f1) / 0.85, 0.0, 1.0))


def normal_from_height(height: np.ndarray, strength: float = 2.0, *, wrap: bool = True) -> np.ndarray:
    """Compute OpenGL (+Y up) linear tangent-space normal map uint8 (H, W, 3) using Sobel gradients."""
    h = height.astype(np.float32)
    if wrap:
        hp = np.pad(h, 1, mode="wrap")
    else:
        hp = np.pad(h, 1, mode="edge")
    # Sobel X (+right) and Y (+down in image rows, so flip sign for OpenGL +Y up!)
    dx = (
        hp[:-2, 2:] + 2.0 * hp[1:-1, 2:] + hp[2:, 2:]
        - hp[:-2, :-2] - 2.0 * hp[1:-1, :-2] - hp[2:, :-2]
    ) * 0.125 * float(strength)
    dy_img = (
        hp[2:, :-2] + 2.0 * hp[2:, 1:-1] + hp[2:, 2:]
        - hp[:-2, :-2] - 2.0 * hp[:-2, 1:-1] - hp[:-2, 2:]
    ) * 0.125 * float(strength)

    # OpenGL convention: +X right, +Y up (=-dy_img), +Z out
    nx = -dx
    ny = dy_img
    nz = np.ones_like(h, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(np.maximum(nx * nx + ny * ny + nz * nz, 1e-8))
    rgb = np.stack([nx * inv_len, ny * inv_len, nz * inv_len], axis=2) * 0.5 + 0.5
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def cavity_from_height(height: np.ndarray, radius: int = 2) -> np.ndarray:
    """Micro ambient occlusion / cavity map from local height neighborhoods in [0, 1]."""
    h = height.astype(np.float32)
    acc = np.zeros_like(h)
    cnt = 0
    for dy in (-radius, 0, radius):
        for dx in (-radius, 0, radius):
            if dx == 0 and dy == 0:
                continue
            acc += np.roll(np.roll(h, dy, axis=0), dx, axis=1)
            cnt += 1
    avg = acc / float(max(cnt, 1))
    diff = np.clip((avg - h) * 4.5, 0.0, 1.0)
    return (1.0 - diff * 0.55).astype(np.float32)


def eval_noise_3d_wgpu_or_cpu(
    ctx: WgpuContext | None,
    positions: np.ndarray,
    scale: float,
    octaves: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Evaluate (fbm, worley_f1, ridged) at N 3D points via WGSL Intel iGPU or pure NumPy CPU."""
    n = positions.shape[0]
    if n == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z, z, "cpu"

    if ctx is not None:
        try:
            pos4 = np.zeros((n, 4), dtype=np.float32)
            pos4[:, :3] = positions.astype(np.float32)
            params_u32 = np.array([n, 0, octaves, seed & 0xFFFFFFFF, 0, 0, 0, 0], dtype=np.uint32)
            params_u32[1] = np.float32(scale).view(np.uint32)
            params_u32[4] = np.float32(2.03).view(np.uint32)
            params_u32[5] = np.float32(0.5).view(np.uint32)

            dev = ctx.device
            bp = dev.create_buffer_with_data(data=params_u32.tobytes(), usage=wgpu.BufferUsage.UNIFORM)
            bpos = dev.create_buffer_with_data(data=pos4.tobytes(), usage=wgpu.BufferUsage.STORAGE)
            bout = dev.create_buffer(size=n * 16, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)

            mod = ctx.shader("noise_fields.wgsl")
            pipe = dev.create_compute_pipeline(layout="auto", compute={"module": mod, "entry_point": "main"})
            bg = dev.create_bind_group(
                layout=pipe.get_bind_group_layout(0),
                entries=[
                    {"binding": 0, "resource": {"buffer": bp, "offset": 0, "size": bp.size}},
                    {"binding": 1, "resource": {"buffer": bpos, "offset": 0, "size": bpos.size}},
                    {"binding": 2, "resource": {"buffer": bout, "offset": 0, "size": bout.size}},
                ],
            )
            enc = dev.create_command_encoder()
            cp = enc.begin_compute_pass()
            cp.set_pipeline(pipe)
            cp.set_bind_group(0, bg)
            cp.dispatch_workgroups((n + 63) // 64, 1, 1)
            cp.end()
            dev.queue.submit([enc.finish()])

            raw = ctx.read_float_buffer(bout, n * 4).reshape(n, 4)
            return raw[:, 0], raw[:, 1], raw[:, 2], f"wgpu:{ctx.adapter_info.backend_type}"
        except Exception:
            pass

    # Deterministic NumPy fallback matching noise_fields.wgsl math
    from assetforge.core.fields import value_noise_3d
    from assetforge.geometry.implicit_ops import _worley_3d_f1

    freq = float(scale)
    amp = 1.0
    total = np.zeros(n, dtype=np.float32)
    ridged = np.zeros(n, dtype=np.float32)
    norm = 0.0
    for i in range(max(1, octaves)):
        vn = value_noise_3d(positions, scale=freq, seed=seed + i * 1013) * 2.0 - 1.0
        total += vn * np.float32(amp)
        ridged += (1.0 - np.abs(vn)) * np.float32(amp)
        norm += amp
        freq *= 2.03
        amp *= 0.5
    fbm_val = total / max(norm, 1e-6)
    rid_val = ridged / max(norm, 1e-6)
    wor_val = _worley_3d_f1(positions, scale=float(scale) * 1.4, seed=seed + 311)
    return fbm_val, wor_val, rid_val, "cpu"


def mix_rgb(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    aa = np.asarray(a, dtype=np.float32)
    bb = np.asarray(b, dtype=np.float32)
    tt = np.clip(np.asarray(t, dtype=np.float32), 0.0, 1.0)
    target_ndim = max(aa.ndim, bb.ndim, tt.ndim + 1)
    if tt.ndim == target_ndim - 1:
        tt = tt[..., None]
    if aa.ndim == 1 and target_ndim >= 2:
        aa = aa.reshape((1,) * (target_ndim - 1) + (3,))
    if bb.ndim == 1 and target_ndim >= 2:
        bb = bb.reshape((1,) * (target_ndim - 1) + (3,))
    return (aa * (1.0 - tt) + bb * tt).astype(np.float32)


def srgb_hex_or_rgb(val: str | list[float] | tuple[float, float, float]) -> np.ndarray:
    if isinstance(val, str):
        s = val.lstrip("#")
        return np.array([int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0], dtype=np.float32)
    return np.clip(np.asarray(val, dtype=np.float32), 0.0, 1.0)
