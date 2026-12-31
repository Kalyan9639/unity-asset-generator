// BVH-accelerated cosine-weighted hemisphere Geometric Ambient Occlusion compute shader.
// Matches FlatBVH.packed_nodes_bytes() (48 bytes/node) and packed_tris_bytes() (48 bytes/tri).

struct Params {
    texel_count: u32,
    ray_count: u32,
    max_dist: f32,
    seed: u32,
};

struct BVHNode {
    bmin_x: f32,
    bmin_y: f32,
    bmin_z: f32,
    left_or_first: u32,
    bmax_x: f32,
    bmax_y: f32,
    bmax_z: f32,
    right_child: u32,
    tri_count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

struct BVHTri {
    v0: vec4<f32>,
    e1: vec4<f32>,
    e2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bvh_nodes: array<BVHNode>;
@group(0) @binding(2) var<storage, read> bvh_tris: array<BVHTri>;
@group(0) @binding(3) var<storage, read> tex_pos: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> tex_nrm: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_ao: array<f32>;

fn hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

fn intersect_aabb(ro: vec3<f32>, inv_d: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, t_min: f32, t_max: f32) -> bool {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tsmall = min(t0, t1);
    let tbig = max(t0, t1);
    let tmin_hit = max(t_min, max(tsmall.x, max(tsmall.y, tsmall.z)));
    let tmax_hit = min(t_max, min(tbig.x, min(tbig.y, tbig.z)));
    return tmax_hit >= tmin_hit;
}

fn intersect_tri(ro: vec3<f32>, rd: vec3<f32>, tri: BVHTri, t_min: f32, t_max: f32) -> bool {
    let pvec = cross(rd, tri.e2.xyz);
    let det = dot(tri.e1.xyz, pvec);
    if (abs(det) < 1e-7) {
        return false;
    }
    let inv_det = 1.0 / det;
    let tvec = ro - tri.v0.xyz;
    let u = dot(tvec, pvec) * inv_det;
    if (u < 0.0 || u > 1.0) {
        return false;
    }
    let qvec = cross(tvec, tri.e1.xyz);
    let v = dot(rd, qvec) * inv_det;
    if (v < 0.0 || (u + v) > 1.0) {
        return false;
    }
    let t = dot(tri.e2.xyz, qvec) * inv_det;
    return (t > t_min && t < t_max);
}

fn any_hit_bvh(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> bool {
    let safe_d = vec3<f32>(
        select(rd.x, 1e-8, abs(rd.x) < 1e-8),
        select(rd.y, 1e-8, abs(rd.y) < 1e-8),
        select(rd.z, 1e-8, abs(rd.z) < 1e-8)
    );
    let inv_d = 1.0 / safe_d;
    var stack: array<u32, 32>;
    var sp: i32 = 0;
    stack[0] = 0u;
    sp = 1;

    while (sp > 0) {
        sp -= 1;
        let nid = stack[sp];
        let node = bvh_nodes[nid];
        let bmin = vec3<f32>(node.bmin_x, node.bmin_y, node.bmin_z);
        let bmax = vec3<f32>(node.bmax_x, node.bmax_y, node.bmax_z);
        if (!intersect_aabb(ro, inv_d, bmin, bmax, t_min, t_max)) {
            continue;
        }
        if (node.tri_count > 0u) {
            let start = node.left_or_first;
            let end = start + node.tri_count;
            for (var ti = start; ti < end; ti += 1u) {
                if (intersect_tri(ro, rd, bvh_tris[ti], t_min, t_max)) {
                    return true;
                }
            }
        } else {
            if (sp < 30) {
                stack[sp] = node.left_or_first;
                sp += 1;
                stack[sp] = node.right_child;
                sp += 1;
            }
        }
    }
    return false;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.texel_count) {
        return;
    }
    let p = tex_pos[idx].xyz;
    let n_raw = tex_nrm[idx].xyz;
    let n = normalize(select(vec3<f32>(0.0, 1.0, 0.0), n_raw, dot(n_raw, n_raw) > 1e-8));

    let ref_v = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.85);
    let tx = normalize(cross(n, ref_v));
    let ty = cross(n, tx);

    let rays = max(params.ray_count, 1u);
    let jitter = f32(hash_u32(idx ^ params.seed) & 0xFFFFu) / 65535.0 * 6.2831853;
    let golden = 2.3999632297;
    let bias = params.max_dist * 0.006;
    let ro = p + n * bias;

    var unoccluded: f32 = 0.0;
    for (var i = 0u; i < rays; i += 1u) {
        let u = (f32(i) + 0.5) / f32(rays);
        let r = sqrt(u);
        let theta = golden * f32(i) + jitter;
        let lx = r * cos(theta);
        let ly = r * sin(theta);
        let lz = sqrt(max(0.0, 1.0 - u));
        let rd = normalize(tx * lx + ty * ly + n * lz);
        if (!any_hit_bvh(ro, rd, params.max_dist * 0.004, params.max_dist)) {
            unoccluded += 1.0;
        }
    }
    out_ao[idx] = unoccluded / f32(rays);
}
