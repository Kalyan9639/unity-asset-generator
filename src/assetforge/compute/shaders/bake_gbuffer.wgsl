// Hardware UV-space 3-MRT rgba32float G-Buffer rasterizer for AssetForge v2.0.
// Rasterizes 100k+ triangles into UV0 space in milliseconds on Intel integrated graphics.

struct BakeUniforms {
    y_min: f32,
    inv_y_span: f32,
    jitter_x: f32,
    jitter_y: f32,
};

@group(0) @binding(0) var<uniform> u: BakeUniforms;

struct VSIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) attr_data: vec4<f32>, // x = curvature, y = part_id, z = material_idx, w = unused
};

struct VSOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_nrm: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) attr_data: vec4<f32>,
};

struct FSOut {
    @location(0) pos_cov: vec4<f32>,   // xyz = world_pos, w = 1.0 (occupied coverage)
    @location(1) nrm_curv: vec4<f32>,  // xyz = unit world_normal, w = signed curvature
    @location(2) attr_out: vec4<f32>,  // x = norm_height, y = part_id, z = slope, w = material_idx
};

@vertex
fn vs_main(inp: VSIn) -> VSOut {
    var out: VSOut;
    // glTF UV [0, 1]^2 -> WebGPU NDC [-1, 1]^2 (v=1 -> ndc.y=+1 -> top row 0 of PNG)
    let ndc_x = inp.uv.x * 2.0 - 1.0 + u.jitter_x;
    let ndc_y = inp.uv.y * 2.0 - 1.0 + u.jitter_y;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.5, 1.0);
    out.world_pos = inp.pos;
    out.world_nrm = inp.nrm;
    out.uv = inp.uv;
    out.attr_data = inp.attr_data;
    return out;
}

@fragment
fn fs_main(inp: VSOut) -> FSOut {
    var out: FSOut;
    let n_len = length(inp.world_nrm);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), inp.world_nrm / n_len, n_len > 1e-6);
    let norm_h = clamp((inp.world_pos.y - u.y_min) * u.inv_y_span, 0.0, 1.0);
    let slope = clamp(1.0 - clamp(n.y, 0.0, 1.0), 0.0, 1.0);
    let curv = clamp(inp.attr_data.x, -1.0, 1.0);

    out.pos_cov = vec4<f32>(inp.world_pos, 1.0);
    out.nrm_curv = vec4<f32>(n, curv);
    out.attr_out = vec4<f32>(norm_h, inp.attr_data.y, slope, inp.attr_data.z);
    return out;
}
