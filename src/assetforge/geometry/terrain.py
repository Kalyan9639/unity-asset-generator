"""Procedural Terrain Engine: HeightFields, Hydraulic Droplet Erosion, Thermal Erosion,
Biome Splat Maps, 16-bit Heightmap Export, and Watertight Solid-Skirt Meshing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import wgpu
from PIL import Image

from assetforge.compute.wgpu_context import get_wgpu_context
from assetforge.core.fields import fbm_3d, ridged_3d
from assetforge.core.rng import PCG32
from assetforge.geometry.editable_mesh import EditableMesh
from assetforge.geometry.topology_ops import solidify


@dataclass
class HeightField:
    """2D physical terrain elevation grid carrying hydraulic flow & sediment maps."""

    height: np.ndarray  # float32 (H, W) in meters
    size_x_m: float
    size_z_m: float
    flow_map: np.ndarray  # float32 (H, W) normalized [0, 1]
    sediment: np.ndarray  # float32 (H, W)

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.height.shape[0]), int(self.height.shape[1]))

    def copy(self) -> HeightField:
        return HeightField(
            height=self.height.copy(),
            size_x_m=self.size_x_m,
            size_z_m=self.size_z_m,
            flow_map=self.flow_map.copy(),
            sediment=self.sediment.copy(),
        )

    def slope_grid(self) -> np.ndarray:
        """Compute physical surface slope `1 - N.y` in [0, 1] matching 3D normal steepness."""
        gh, gw = self.shape
        dx = self.size_x_m / max(gw - 1, 1)
        dz = self.size_z_m / max(gh - 1, 1)
        dh_dz, dh_dx = np.gradient(self.height.astype(np.float64), dz, dx)
        ny = 1.0 / np.sqrt(1.0 + dh_dx * dh_dx + dh_dz * dh_dz)
        return np.clip(1.0 - ny, 0.0, 1.0).astype(np.float32)

    def metadata_dict(self) -> dict[str, object]:
        return {
            "resolution": [int(self.height.shape[1]), int(self.height.shape[0])],
            "size_x_m": round(float(self.size_x_m), 4),
            "size_z_m": round(float(self.size_z_m), 4),
            "min_height_m": round(float(np.min(self.height)), 4),
            "max_height_m": round(float(np.max(self.height)), 4),
        }

    def export_heightmap_16bit_png(self, out_path: Path) -> Path:
        """Export 16-bit lossless PNG heightmap (Unity/Unreal/Godot Terrain compatible)."""
        h_min = float(np.min(self.height))
        h_max = float(np.max(self.height))
        span = max(h_max - h_min, 1e-4)
        norm = np.clip((self.height - h_min) / span, 0.0, 1.0)
        u16 = np.ascontiguousarray(np.round(norm * 65535.0).astype(np.uint16)[::-1, :])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(u16).save(out_path)
        return out_path

    def export_splat_map_png(
        self,
        out_path: Path,
        *,
        cliff_slope: float = 0.24,
        snow_height: float = 0.66,
    ) -> Path:
        """Export RGBA 4-biome splat map (R=cliff rock, G=snow, B=riverbed dirt/flow, A=grass)."""
        slp = self.slope_grid()
        h_min = float(np.min(self.height))
        h_span = max(float(np.max(self.height) - h_min), 1e-4)
        h_norm = np.clip((self.height - h_min) / h_span, 0.0, 1.0)
        flow = np.clip(self.flow_map, 0.0, 1.0)

        w_rock = np.clip((slp - cliff_slope) / 0.22, 0.0, 1.0)
        w_snow = np.clip((h_norm - snow_height) / 0.18, 0.0, 1.0) * np.clip((0.46 - slp) / 0.28, 0.0, 1.0)
        w_dirt = np.clip((flow - 0.14) / 0.42, 0.0, 1.0) * (1.0 - w_rock * 0.7) * (1.0 - w_snow)
        w_grass = np.clip(1.0 - np.maximum(w_rock, np.maximum(w_snow, w_dirt)), 0.0, 1.0)
        w_sum = np.maximum(w_rock + w_snow + w_dirt + w_grass, 1e-5)

        rgba = np.stack(
            [w_rock / w_sum, w_snow / w_sum, w_dirt / w_sum, w_grass / w_sum],
            axis=2,
        )
        u8 = np.clip(np.round(rgba[::-1, :, :] * 255.0), 0, 255).astype(np.uint8)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(u8, mode="RGBA").save(out_path)
        return out_path


def generate_heightfield(
    *,
    size_x_m: float = 24.0,
    size_z_m: float = 24.0,
    resolution: int = 129,
    max_height_m: float = 6.5,
    archetype: str = "alpine",  # alpine | canyon | island | rolling_hills
    frequency: float = 1.0,
    octaves: int = 5,
    seed: int = 42,
) -> HeightField:
    """Synthesize a rich multi-octave procedural terrain HeightField."""
    res = max(17, min(513, int(resolution)))
    sx, sz = max(1.0, float(size_x_m)), max(1.0, float(size_z_m))
    xs = np.linspace(-sx * 0.5, sx * 0.5, res, dtype=np.float32)
    zs = np.linspace(-sz * 0.5, sz * 0.5, res, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs)  # (H, W)
    pts = np.stack([gx.ravel(), np.zeros(res * res, dtype=np.float32), gz.ravel()], axis=1)

    base_scale = (float(frequency) * 2.2) / max(sx, sz)
    # Domain warp creates sweeping geological folds instead of repetitive isotropic noise
    wx = fbm_3d(pts, scale=base_scale * 0.75, octaves=3, seed=seed + 11) * (sx * 0.12)
    wz = fbm_3d(pts, scale=base_scale * 0.75, octaves=3, seed=seed + 37) * (sz * 0.12)
    warped = pts.copy()
    warped[:, 0] += wx
    warped[:, 2] += wz

    arch = str(archetype).lower()
    if arch == "canyon":
        fbm = fbm_3d(warped, scale=base_scale * 1.1, octaves=octaves, seed=seed) * 0.5 + 0.5
        # Winding river gorge along X=sin(Z)
        river_x = np.sin(gz.ravel() * (2.6 / sz)) * (sx * 0.18) + wx * 0.35
        dist_river = np.abs(gx.ravel() - river_x) / (sx * 0.22)
        gorge = np.clip((dist_river - 0.18) / 0.55, 0.0, 1.0)
        gorge = gorge * gorge * (3.0 - 2.0 * gorge)
        raw = gorge * (0.65 + 0.35 * fbm)
        # Stratified sandstone mesa terraces
        steps = 6.0
        raw = (np.floor(raw * steps) + np.power(np.mod(raw * steps, 1.0), 2.4)) / steps
        h = raw * float(max_height_m)
    elif arch == "island":
        nx = gx.ravel() / (sx * 0.5)
        nz = gz.ravel() / (sz * 0.5)
        rad = np.sqrt(nx * nx + nz * nz)
        falloff = np.clip(1.0 - np.power(np.clip(rad, 0.0, 1.2), 2.1), 0.0, 1.0)
        rid = ridged_3d(warped, scale=base_scale * 1.35, octaves=octaves, sharpness=1.7, seed=seed)
        fbm = fbm_3d(warped, scale=base_scale * 0.9, octaves=4, seed=seed + 91) * 0.5 + 0.5
        h = (rid * 0.62 + fbm * 0.38) * falloff * float(max_height_m)
    elif arch == "rolling_hills":
        fbm = fbm_3d(warped, scale=base_scale * 0.85, octaves=octaves, seed=seed) * 0.5 + 0.5
        fbm2 = fbm_3d(pts, scale=base_scale * 2.1, octaves=3, seed=seed + 53) * 0.5 + 0.5
        h = (fbm * 0.78 + fbm2 * 0.22) * float(max_height_m)
    else:  # alpine
        rid = ridged_3d(warped, scale=base_scale * 1.25, octaves=octaves, sharpness=1.9, seed=seed)
        fbm = fbm_3d(warped, scale=base_scale * 0.7, octaves=4, seed=seed + 71) * 0.5 + 0.5
        # Dramatic peak + lower meadow valley contrast
        nx = gx.ravel() / (sx * 0.5)
        nz = gz.ravel() / (sz * 0.5)
        peak_env = np.clip(1.05 - 0.55 * (nx * nx + nz * nz), 0.25, 1.05)
        h = (np.power(rid, 1.25) * 0.68 + fbm * 0.32) * peak_env * float(max_height_m)

    h_grid = h.reshape((res, res)).astype(np.float32)
    h_grid -= float(np.min(h_grid))
    return HeightField(
        height=h_grid,
        size_x_m=sx,
        size_z_m=sz,
        flow_map=np.zeros((res, res), dtype=np.float32),
        sediment=np.zeros((res, res), dtype=np.float32),
    )


def apply_thermal_erosion(
    hf: HeightField,
    *,
    iterations: int = 35,
    talus_angle_deg: float = 40.0,
    rate: float = 0.35,
    backend: str = "auto",
) -> HeightField:
    """Iterative talus angle-of-repose slumping (GPU WGSL compute when active, vectorized NumPy fallback)."""
    out = hf.copy()
    gh, gw = out.shape
    iters = max(0, int(iterations))
    if iters == 0:
        return out

    cell_m = 0.5 * (out.size_x_m / max(gw - 1, 1) + out.size_z_m / max(gh - 1, 1))
    talus = math.tan(math.radians(float(np.clip(talus_angle_deg, 10.0, 80.0)))) * cell_m
    r_val = float(np.clip(rate, 0.05, 0.8))

    ctx = get_wgpu_context(backend)
    if ctx is not None and gh * gw >= 4096:
        try:
            dev = ctx.device
            mod = ctx.shader("erosion.wgsl")
            pipe = dev.create_compute_pipeline(layout="auto", compute={"module": mod, "entry_point": "thermal_step"})
            u_arr = np.array([gw, gh, 0, 0], dtype=np.uint32)
            u_arr[2] = np.float32(talus).view(np.uint32)
            u_arr[3] = np.float32(r_val).view(np.uint32)
            b_u = dev.create_buffer_with_data(data=u_arr.tobytes(), usage=wgpu.BufferUsage.UNIFORM)
            n = gh * gw
            b_a = dev.create_buffer_with_data(
                data=np.ascontiguousarray(out.height, dtype=np.float32).tobytes(),
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
            )
            b_b = dev.create_buffer(
                size=n * 4,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
            )
            bg_ab = dev.create_bind_group(
                layout=pipe.get_bind_group_layout(0),
                entries=[
                    {"binding": 0, "resource": {"buffer": b_u, "offset": 0, "size": b_u.size}},
                    {"binding": 1, "resource": {"buffer": b_a, "offset": 0, "size": b_a.size}},
                    {"binding": 2, "resource": {"buffer": b_b, "offset": 0, "size": b_b.size}},
                ],
            )
            bg_ba = dev.create_bind_group(
                layout=pipe.get_bind_group_layout(0),
                entries=[
                    {"binding": 0, "resource": {"buffer": b_u, "offset": 0, "size": b_u.size}},
                    {"binding": 1, "resource": {"buffer": b_b, "offset": 0, "size": b_b.size}},
                    {"binding": 2, "resource": {"buffer": b_a, "offset": 0, "size": b_a.size}},
                ],
            )
            enc = dev.create_command_encoder()
            cp = enc.begin_compute_pass()
            cp.set_pipeline(pipe)
            wgx, wgy = (gw + 15) // 16, (gh + 15) // 16
            for it in range(iters):
                cp.set_bind_group(0, bg_ab if (it % 2 == 0) else bg_ba)
                cp.dispatch_workgroups(wgx, wgy, 1)
            cp.end()
            dev.queue.submit([enc.finish()])
            final_buf = b_b if (iters % 2 == 1) else b_a
            out.height = ctx.read_float_buffer(final_buf, n).reshape((gh, gw))
            return out
        except Exception:
            pass

    # Vectorized NumPy fallback (matches WGSL identically!)
    h = out.height.astype(np.float32).copy()
    shifts = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142))
    for _ in range(iters):
        pad = np.pad(h, 1, mode="edge")
        delta = np.zeros_like(h)
        for dy, dx, dist in shifts:
            nbr = pad[1 + dy : 1 + dy + gh, 1 + dx : 1 + dx + gw]
            diff = h - nbr
            t_lim = np.float32(talus * dist)
            delta -= np.maximum(diff - t_lim, 0.0) * np.float32(r_val * 0.125)
            delta += np.maximum(-diff - t_lim, 0.0) * np.float32(r_val * 0.125)
        h += delta
    out.height = h
    return out


def apply_hydraulic_erosion(
    hf: HeightField,
    *,
    droplets: int = 24000,
    max_steps: int = 42,
    inertia: float = 0.08,
    sediment_capacity_factor: float = 3.8,
    erode_speed: float = 0.28,
    deposit_speed: float = 0.28,
    evaporate_speed: float = 0.02,
    gravity: float = 4.0,
    seed: int = 42,
) -> HeightField:
    """Fast batch-vectorized particle droplet hydraulic erosion (Beyer 2015) carving valleys & flow_map."""
    out = hf.copy()
    gh, gw = out.shape
    n_drop = max(0, int(droplets))
    if n_drop == 0 or gh < 5 or gw < 5:
        return out

    h = out.height.astype(np.float32).copy()
    flow = out.flow_map.astype(np.float32).copy()
    sed_map = out.sediment.astype(np.float32).copy()

    # Scale elevation relative to cell size for stable erosion physics
    cell_m = 0.5 * (out.size_x_m / max(gw - 1, 1) + out.size_z_m / max(gh - 1, 1))
    h_work = h / max(cell_m, 1e-3)
    h_min_bound = float(np.min(h_work)) - 6.0
    h_max_bound = float(np.max(h_work)) + 6.0

    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    # Keep concurrent batch density sparse (<= 1 droplet per 16 cells) to guarantee numerical stability!
    max_safe_batch = max(16, min(256, (gh * gw) // 16))
    batch_size = min(max_safe_batch, n_drop)
    n_batches = (n_drop + batch_size - 1) // batch_size

    for bi in range(n_batches):
        cnt = min(batch_size, n_drop - bi * batch_size)
        px = rng.uniform(1.0, gw - 2.001, size=cnt).astype(np.float32)
        py = rng.uniform(1.0, gh - 2.001, size=cnt).astype(np.float32)
        dx = np.zeros(cnt, dtype=np.float32)
        dy = np.zeros(cnt, dtype=np.float32)
        vel = np.ones(cnt, dtype=np.float32)
        water = np.ones(cnt, dtype=np.float32)
        sed = np.zeros(cnt, dtype=np.float32)
        alive = np.ones(cnt, dtype=bool)

        for _step in range(int(max_steps)):
            idx = np.nonzero(alive)[0]
            if len(idx) == 0:
                break
            x = px[idx]
            y = py[idx]
            ix = x.astype(np.int32)
            iy = y.astype(np.int32)
            fx = x - ix
            fy = y - iy

            h00 = h_work[iy, ix]
            h10 = h_work[iy, ix + 1]
            h01 = h_work[iy + 1, ix]
            h11 = h_work[iy + 1, ix + 1]

            # Bilinear height & analytical gradient
            gx = (h10 - h00) * (1.0 - fy) + (h11 - h01) * fy
            gy = (h01 - h00) * (1.0 - fx) + (h11 - h10) * fx
            h_old = (h00 * (1.0 - fx) + h10 * fx) * (1.0 - fy) + (h01 * (1.0 - fx) + h11 * fx) * fy

            # Update droplet velocity direction with inertia
            ndx = dx[idx] * np.float32(inertia) - gx * np.float32(1.0 - inertia)
            ndy = dy[idx] * np.float32(inertia) - gy * np.float32(1.0 - inertia)
            nlen = np.sqrt(ndx * ndx + ndy * ndy)
            flat = nlen < 1e-6
            if np.any(flat):
                ang = rng.uniform(0.0, 2.0 * math.pi, size=int(np.sum(flat))).astype(np.float32)
                ndx[flat] = np.cos(ang)
                ndy[flat] = np.sin(ang)
                nlen[flat] = 1.0
            ndx /= nlen
            ndy /= nlen

            nx = x + ndx
            ny = y + ndy
            in_bounds = (nx >= 1.0) & (nx < gw - 2.001) & (ny >= 1.0) & (ny < gh - 2.001)
            if not np.all(in_bounds):
                alive[idx[~in_bounds]] = False
            ok_local = np.nonzero(in_bounds)[0]
            if len(ok_local) == 0:
                break

            g_idx = idx[ok_local]
            nx, ny = nx[ok_local], ny[ok_local]
            ix, iy = ix[ok_local], iy[ok_local]
            fx, fy = fx[ok_local], fy[ok_local]
            h_old = h_old[ok_local]
            ndx, ndy = ndx[ok_local], ndy[ok_local]

            nix = nx.astype(np.int32)
            niy = ny.astype(np.int32)
            nfx = nx - nix
            nfy = ny - niy
            h_new = (
                (h_work[niy, nix] * (1.0 - nfx) + h_work[niy, nix + 1] * nfx) * (1.0 - nfy)
                + (h_work[niy + 1, nix] * (1.0 - nfx) + h_work[niy + 1, nix + 1] * nfx) * nfy
            )
            dh = h_new - h_old

            cap = np.clip(-dh * vel[g_idx] * water[g_idx] * np.float32(sediment_capacity_factor), np.float32(0.008), np.float32(2.5))
            deposit_mask = (sed[g_idx] > cap) | (dh > 0.0)
            dep_amt = np.where(
                dh > 0.0,
                np.minimum(dh, sed[g_idx]),
                (sed[g_idx] - cap) * np.float32(deposit_speed),
            )
            ero_amt = np.minimum((cap - sed[g_idx]) * np.float32(erode_speed), np.maximum(-dh, 0.0) * np.float32(0.65))
            change = np.clip(np.where(deposit_mask, dep_amt, -np.maximum(ero_amt, 0.0)), np.float32(-0.22), np.float32(0.22))

            # Distribute height change across the 2x2 bilinear footprint
            w00 = (1.0 - fx) * (1.0 - fy)
            w10 = fx * (1.0 - fy)
            w01 = (1.0 - fx) * fy
            w11 = fx * fy
            np.add.at(h_work, (iy, ix), change * w00)
            np.add.at(h_work, (iy, ix + 1), change * w10)
            np.add.at(h_work, (iy + 1, ix), change * w01)
            np.add.at(h_work, (iy + 1, ix + 1), change * w11)
            np.clip(h_work, h_min_bound, h_max_bound, out=h_work)

            # Accumulate drainage flow & sediment traces for realistic river/gully biome splatting!
            np.add.at(flow, (iy, ix), water[g_idx] * (0.25 + np.minimum(vel[g_idx], 3.0) * 0.25))
            np.add.at(sed_map, (iy, ix), np.maximum(change, 0.0))

            sed[g_idx] = np.clip(sed[g_idx] - change, np.float32(0.0), np.float32(3.0))
            vel[g_idx] = np.clip(
                np.sqrt(np.maximum(0.05, vel[g_idx] * vel[g_idx] + np.maximum(-dh, 0.0) * np.float32(gravity))),
                np.float32(0.05),
                np.float32(6.0),
            )
            water[g_idx] *= np.float32(1.0 - evaporate_speed)
            px[g_idx] = nx
            py[g_idx] = ny
            dx[g_idx] = ndx
            dy[g_idx] = ndy

    out.height = (h_work * max(cell_m, 1e-3)).astype(np.float32)
    out.height -= float(np.min(out.height))
    # Smooth + log-compress flow_map cleanly to [0, 1] so river gullies read crisply
    flow_log = np.log1p(flow)
    f_p98 = float(np.percentile(flow_log, 98.5))
    if f_p98 > 1e-5:
        out.flow_map = np.clip(flow_log / f_p98, 0.0, 1.0).astype(np.float32)
    else:
        out.flow_map = np.zeros_like(flow)
    out.sediment = sed_map
    return out


def heightfield_to_mesh(
    hf: HeightField,
    *,
    solid_skirt: bool = True,
    skirt_depth_m: float = 1.2,
    detail_uv_tile_m: float = 2.0,
) -> EditableMesh:
    """Convert a HeightField into an EditableMesh with macro [0, 1]^2 UVs & minimal watertight solid skirt."""
    gh, gw = hf.shape
    xs = np.linspace(-hf.size_x_m * 0.5, hf.size_x_m * 0.5, gw, dtype=np.float32)
    zs = np.linspace(-hf.size_z_m * 0.5, hf.size_z_m * 0.5, gh, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs)
    top_pos = np.stack([gx.ravel(), hf.height.ravel(), gz.ravel()], axis=1).astype(np.float32)

    u_lin = np.linspace(0.0, 1.0, gw, dtype=np.float32)
    v_lin = np.linspace(0.0, 1.0, gh, dtype=np.float32)
    faces: list[list[int]] = []
    uvs: list[list[tuple[float, float]]] = []
    for j in range(gh - 1):
        row0 = j * gw
        row1 = (j + 1) * gw
        v0, v1 = float(v_lin[j]), float(v_lin[j + 1])
        for i in range(gw - 1):
            a = row0 + i
            b = row0 + i + 1
            c = row1 + i + 1
            d = row1 + i
            u0, u1 = float(u_lin[i]), float(u_lin[i + 1])
            faces.append([a, d, c, b])
            uvs.append([(u0, v0), (u0, v1), (u1, v1), (u1, v0)])

    cids = [0] * len(faces)
    uv1_list = np.stack(
        [
            (gx.ravel() + hf.size_x_m * 0.5) / max(float(detail_uv_tile_m), 0.1),
            (gz.ravel() + hf.size_z_m * 0.5) / max(float(detail_uv_tile_m), 0.1),
        ],
        axis=1,
    ).astype(np.float32)

    if not solid_skirt:
        return EditableMesh(
            positions=top_pos,
            faces=faces,
            corner_uvs=uvs,
            vert_attrs={"uv1": uv1_list},
            face_attrs={"chart_id": np.asarray(cids, dtype=np.int32), "lock_uv_rot": np.ones(len(faces), dtype=np.int32)},
        )

    # Minimal watertight skirt: duplicate ONLY the outer perimeter loop down to floor_y + 1 bottom center vertex!
    # Saves ~50% triangles AND keeps >88% of UV atlas dedicated to the visible terrain top surface!
    floor_y = float(np.min(hf.height)) - max(0.25, float(skirt_depth_m))
    # Perimeter in CCW order as seen from +Y matching top face boundary directed edges:
    # Top faces traverse:
    #   j=0 (z_min): a -> b is reversed? Face is [a, d, c, b], so edge along j=0 is b -> a (i+1 -> i)!
    #   i=0 (x_min): a -> d (j -> j+1)
    #   j=gh-1 (z_max): d -> c (i -> i+1)
    #   i=gw-1 (x_max): c -> b (j+1 -> j)
    perim_top: list[int] = []
    # 1. j=0 from i=gw-1 down to 1
    for i in range(gw - 1, 0, -1):
        perim_top.append(i)
    # 2. i=0 from j=0 up to gh-2
    for j in range(0, gh - 1):
        perim_top.append(j * gw)
    # 3. j=gh-1 from i=0 up to gw-2
    for i in range(0, gw - 1):
        perim_top.append((gh - 1) * gw + i)
    # 4. i=gw-1 from j=gh-1 down to 1
    for j in range(gh - 1, 0, -1):
        perim_top.append(j * gw + (gw - 1))

    n_top = len(top_pos)
    n_p = len(perim_top)
    bot_pos = top_pos[perim_top].copy()
    bot_pos[:, 1] = floor_y
    bot_ctr = np.array([[0.0, floor_y, 0.0]], dtype=np.float32)
    all_pos = np.vstack([top_pos, bot_pos, bot_ctr]).astype(np.float32)

    bot_uv1 = uv1_list[perim_top].copy()
    ctr_uv1 = np.array([[hf.size_x_m * 0.5 / max(float(detail_uv_tile_m), 0.1), hf.size_z_m * 0.5 / max(float(detail_uv_tile_m), 0.1)]], dtype=np.float32)
    all_uv1 = np.vstack([uv1_list, bot_uv1, ctr_uv1]).astype(np.float32)

    bot_start = n_top
    ctr_vid = n_top + n_p
    sharp = set()
    seams = set()

    # Side skirt quads (small compact UV strip chart 1) + bottom fan (compact UV chart 2)
    from assetforge.geometry.editable_mesh import edge_key

    for k in range(n_p):
        kn = (k + 1) % n_p
        t0 = perim_top[k]
        t1 = perim_top[kn]
        b0 = bot_start + k
        b1 = bot_start + kn
        # Top boundary edge is directed t0 -> t1; skirt quad must traverse t1 -> t0 -> b0 -> b1!
        u0_s = (k / float(n_p)) * 0.35
        u1_s = ((k + 1) / float(n_p)) * 0.35
        faces.append([t1, t0, b0, b1])
        uvs.append([(u1_s, 0.04), (u0_s, 0.04), (u0_s, 0.0), (u1_s, 0.0)])
        cids.append(1)
        sharp.add(edge_key(t0, t1))
        seams.add(edge_key(t0, t1))
        sharp.add(edge_key(b0, b1))
        seams.add(edge_key(b0, b1))

        # Bottom fan triangle closing floor: use planar (x, z) UVs so zero centroids collapse to one pixel!
        p_b0 = all_pos[b0]
        p_b1 = all_pos[b1]
        p_ct = all_pos[ctr_vid]
        inv_sx = 0.25 / max(hf.size_x_m, 1e-4)
        inv_sz = 0.25 / max(hf.size_z_m, 1e-4)
        faces.append([b1, b0, ctr_vid])
        uvs.append(
            [
                ((float(p_b1[0]) + hf.size_x_m * 0.5) * inv_sx, (float(p_b1[2]) + hf.size_z_m * 0.5) * inv_sz),
                ((float(p_b0[0]) + hf.size_x_m * 0.5) * inv_sx, (float(p_b0[2]) + hf.size_z_m * 0.5) * inv_sz),
                ((float(p_ct[0]) + hf.size_x_m * 0.5) * inv_sx, (float(p_ct[2]) + hf.size_z_m * 0.5) * inv_sz),
            ]
        )
        cids.append(2)

    mesh = EditableMesh(
        positions=all_pos,
        faces=faces,
        corner_uvs=uvs,
        sharp_edges=sharp,
        seam_edges=seams,
        vert_attrs={"uv1": all_uv1},
        face_attrs={"chart_id": np.asarray(cids, dtype=np.int32), "lock_uv_rot": np.ones(len(faces), dtype=np.int32)},
    )
    mesh.ensure_outward_winding()
    return mesh
