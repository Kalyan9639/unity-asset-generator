// 3D fBm + Worley noise field compute shader for Intel iGPU / WARP accelerated PBR synthesis.

struct NoiseParams {
    count: u32,
    scale: f32,
    octaves: u32,
    seed: u32,
    lacunarity: f32,
    gain: f32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> params: NoiseParams;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out_noise: array<vec4<f32>>; // x=fbm, y=worley_f1, z=ridged, w=0

fn hash3(ix: i32, iy: i32, iz: i32, seed: u32) -> f32 {
    var h = (u32(ix) * 374761393u)
        + (u32(iy) * 668265263u)
        + (u32(iz) * 2147483647u)
        + (seed * 1274126177u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return f32(h) * (1.0 / 4294967296.0);
}

fn value3d(p: vec3<f32>, seed: u32) -> f32 {
    let pf = floor(p);
    let f = p - pf;
    let u = f * f * (vec3<f32>(3.0) - 2.0 * f);
    let ix = i32(pf.x);
    let iy = i32(pf.y);
    let iz = i32(pf.z);

    let c000 = hash3(ix, iy, iz, seed);
    let c100 = hash3(ix + 1, iy, iz, seed);
    let c010 = hash3(ix, iy + 1, iz, seed);
    let c110 = hash3(ix + 1, iy + 1, iz, seed);
    let c001 = hash3(ix, iy, iz + 1, seed);
    let c101 = hash3(ix + 1, iy, iz + 1, seed);
    let c011 = hash3(ix, iy + 1, iz + 1, seed);
    let c111 = hash3(ix + 1, iy + 1, iz + 1, seed);

    let x00 = mix(c000, c100, u.x);
    let x10 = mix(c010, c110, u.x);
    let x01 = mix(c001, c101, u.x);
    let x11 = mix(c011, c111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

fn worley3d(p: vec3<f32>, seed: u32) -> f32 {
    let cell = floor(p);
    let frac = p - cell;
    let ix = i32(cell.x);
    let iy = i32(cell.y);
    let iz = i32(cell.z);
    var min_d2 = 999.0;
    for (var oz = -1; oz <= 1; oz += 1) {
        for (var oy = -1; oy <= 1; oy += 1) {
            for (var ox = -1; ox <= 1; ox += 1) {
                let cx = u32(ix + ox);
                let cy = u32(iy + oy);
                let cz = u32(iz + oz);
                var h = cx * 374761393u + cy * 668265263u + cz * 2147483647u + seed * 1274126177u;
                var h1 = (h ^ (h >> 13u)) * 1274126177u;
                let jx = f32(h1 ^ (h1 >> 16u)) * (1.0 / 4294967296.0);
                var h2 = (h1 * 2246822519u) ^ (h >> 7u);
                let jy = f32(h2 ^ (h2 >> 15u)) * (1.0 / 4294967296.0);
                var h3 = (h2 * 3266489917u) ^ (h1 >> 9u);
                let jz = f32(h3 ^ (h3 >> 16u)) * (1.0 / 4294967296.0);
                let d = vec3<f32>(f32(ox) + jx, f32(oy) + jy, f32(oz) + jz) - frac;
                min_d2 = min(min_d2, dot(d, d));
            }
        }
    }
    return sqrt(min_d2);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.count) {
        return;
    }
    let pos = positions[idx].xyz;
    var freq = params.scale;
    var amp = 1.0;
    var sum = 0.0;
    var ridged = 0.0;
    var norm = 0.0;
    let octs = max(params.octaves, 1u);
    for (var i = 0u; i < octs; i += 1u) {
        let n = value3d(pos * freq, params.seed + i * 1013u) * 2.0 - 1.0;
        sum += n * amp;
        ridged += (1.0 - abs(n)) * amp;
        norm += amp;
        freq *= params.lacunarity;
        amp *= params.gain;
    }
    let fbm_val = sum / max(norm, 1e-6);
    let rid_val = ridged / max(norm, 1e-6);
    let w_val = worley3d(pos * params.scale * 1.4, params.seed + 311u);
    out_noise[idx] = vec4<f32>(fbm_val, w_val, rid_val, 0.0);
}
