// GPU Thermal Erosion & Flow Smoothing Compute Shader for AssetForge v2.0 Terrains.

struct ErosionParams {
    width: u32,
    height: u32,
    talus: f32,
    rate: f32,
};

@group(0) @binding(0) var<uniform> p: ErosionParams;
@group(0) @binding(1) var<storage, read> h_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> h_out: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn thermal_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.width || gid.y >= p.height) {
        return;
    }
    let w = i32(p.width);
    let h = i32(p.height);
    let x = i32(gid.x);
    let y = i32(gid.y);
    let idx = gid.y * p.width + gid.x;
    let hc = h_in[idx];

    var delta: f32 = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        let ny = clamp(y + dy, 0, h - 1);
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let nx = clamp(x + dx, 0, w - 1);
            let dist = select(1.0, 1.41421356, dx != 0 && dy != 0);
            let hn = h_in[u32(ny) * p.width + u32(nx)];
            let diff = hc - hn;
            let t_lim = p.talus * dist;
            if (diff > t_lim) {
                delta = delta - (diff - t_lim) * (p.rate * 0.125);
            } else if (-diff > t_lim) {
                delta = delta + (-diff - t_lim) * (p.rate * 0.125);
            }
        }
    }
    h_out[idx] = hc + delta;
}
