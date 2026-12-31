// GPU Jump-Flooding Algorithm (JFA) nearest-occupied-texel map for fast UV gutter dilation.
// Packs (x, y) coordinates into a single u32: (x & 0xFFFFu) | ((y & 0xFFFFu) << 16u).
// Sentinel 0xFFFFFFFFu indicates an empty (unseeded) pixel.

struct JfaParams {
    width: u32,
    height: u32,
    step_size: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: JfaParams;
@group(0) @binding(1) var<storage, read> src_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<u32>;

const EMPTY_SEED: u32 = 0xFFFFFFFFu;

@compute @workgroup_size(16, 16, 1)
fn init_seeds(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    if (src_buf[idx] != 0u) {
        dst_buf[idx] = (gid.x & 0xFFFFu) | ((gid.y & 0xFFFFu) << 16u);
    } else {
        dst_buf[idx] = EMPTY_SEED;
    }
}

@compute @workgroup_size(16, 16, 1)
fn jfa_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let w = i32(params.width);
    let h = i32(params.height);
    let cx = i32(gid.x);
    let cy = i32(gid.y);
    let step = i32(params.step_size);
    let idx = gid.y * params.width + gid.x;

    var best_seed: u32 = src_buf[idx];
    var best_d2: i32 = 0x7FFFFFFF;
    if (best_seed != EMPTY_SEED) {
        let sx = i32(best_seed & 0xFFFFu);
        let sy = i32((best_seed >> 16u) & 0xFFFFu);
        let dx = sx - cx;
        let dy = sy - cy;
        best_d2 = dx * dx + dy * dy;
    }

    for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
        let ny = cy + oy * step;
        if (ny < 0 || ny >= h) {
            continue;
        }
        for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
            if (ox == 0 && oy == 0) {
                continue;
            }
            let nx = cx + ox * step;
            if (nx < 0 || nx >= w) {
                continue;
            }
            let cand = src_buf[u32(ny) * params.width + u32(nx)];
            if (cand == EMPTY_SEED) {
                continue;
            }
            let sx = i32(cand & 0xFFFFu);
            let sy = i32((cand >> 16u) & 0xFFFFu);
            let dx = sx - cx;
            let dy = sy - cy;
            let d2 = dx * dx + dy * dy;
            if (d2 < best_d2) {
                best_d2 = d2;
                best_seed = cand;
            }
        }
    }
    dst_buf[idx] = best_seed;
}
