// Headless & Interactive Cook-Torrance GGX PBR shader (AssetForge v2.0).
// Supports multi-material OPAQUE, MASK (alpha-cutout foliage), BLEND (transmissive glass/water),
// emissiveTexture + KHR_materials_emissive_strength, double-sided normal flip, studio IBL, ACES Filmic.

struct Uniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    key_dir: vec4<f32>,       // xyz normalized toward light, w = intensity
    fill_dir: vec4<f32>,      // xyz normalized toward light, w = intensity
    mode_params: vec4<f32>,   // x: 0=PBR, 1=ClayAO, 2=Normals, 3=Wireframe; y=exposure; z=0; w=0
    mat_params: vec4<f32>,    // x: alpha_mode (0=OPAQUE,1=MASK,2=BLEND), y: alpha_cutoff, z: emissive_strength, w: transmission
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var tex_albedo: texture_2d<f32>;
@group(0) @binding(3) var tex_orm: texture_2d<f32>;      // R=AO, G=Roughness, B=Metallic
@group(0) @binding(4) var tex_normal: texture_2d<f32>;   // OpenGL +Y linear
@group(0) @binding(5) var tex_emissive: texture_2d<f32>; // sRGB emissive

struct VSIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) tan: vec4<f32>,
    @location(3) uv: vec2<f32>,
};

struct VSOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_nrm: vec3<f32>,
    @location(2) world_tan: vec4<f32>,
    @location(3) uv: vec2<f32>,
};

@vertex
fn vs_main(inp: VSIn) -> VSOut {
    var out: VSOut;
    out.clip_pos = u.view_proj * vec4<f32>(inp.pos, 1.0);
    out.world_pos = inp.pos;
    out.world_nrm = inp.nrm;
    out.world_tan = inp.tan;
    out.uv = inp.uv;
    return out;
}

const PI: f32 = 3.14159265359;

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn distribution_ggx(ndoth: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

fn geometry_smith(ndotv: f32, ndotl: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    let gv = ndotv / max(ndotv * (1.0 - k) + k, 1e-5);
    let gl = ndotl / max(ndotl * (1.0 - k) + k, 1e-5);
    return gv * gl;
}

fn fresnel_schlick(cos_t: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_t, 0.0, 1.0), 5.0);
}

fn eval_light(
    n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, light_col: vec3<f32>,
    albedo: vec3<f32>, roughness: f32, metallic: f32, f0: vec3<f32>
) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    if (ndotl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let h = normalize(v + l);
    let ndotv = max(dot(n, v), 1e-4);
    let ndoth = max(dot(n, h), 0.0);
    let hdotv = max(dot(h, v), 0.0);

    let ndf = distribution_ggx(ndoth, roughness);
    let g = geometry_smith(ndotv, ndotl, roughness);
    let f = fresnel_schlick(hdotv, f0);
    let spec = (ndf * g * f) / max(4.0 * ndotv * ndotl, 1e-4);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    return (kd * albedo / PI + spec) * light_col * ndotl;
}

fn env_gradient(dir: vec3<f32>) -> vec3<f32> {
    let t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    let ground = vec3<f32>(0.11, 0.10, 0.09);
    let horizon = vec3<f32>(0.36, 0.38, 0.42);
    let sky = vec3<f32>(0.55, 0.68, 0.88);
    if (t < 0.5) {
        return mix(ground, horizon, t * 2.0);
    }
    return mix(horizon, sky, (t - 0.5) * 2.0);
}

@fragment
fn fs_main(inp: VSOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let mode = i32(round(u.mode_params.x));
    let exposure = u.mode_params.y;
    let alpha_mode = i32(round(u.mat_params.x));
    let alpha_cutoff = u.mat_params.y;
    let emissive_strength = u.mat_params.z;
    let transmission = u.mat_params.w;

    let uv_sample = vec2<f32>(inp.uv.x, 1.0 - inp.uv.y);
    let albedo_rgba = textureSample(tex_albedo, samp, uv_sample);
    let orm = textureSample(tex_orm, samp, uv_sample).rgb;
    let n_tex = textureSample(tex_normal, samp, uv_sample).rgb * 2.0 - 1.0;
    let em_srgb = textureSample(tex_emissive, samp, uv_sample).rgb;

    if (mode != 3 && alpha_mode == 1 && albedo_rgba.a < alpha_cutoff) {
        discard;
    }

    let ao = clamp(orm.r, 0.0, 1.0);
    let roughness = clamp(orm.g, 0.05, 1.0);
    let metallic = clamp(orm.b, 0.0, 1.0);

    var wn = normalize(inp.world_nrm);
    if (!is_front) {
        wn = -wn;
    }
    let wt = normalize(inp.world_tan.xyz - wn * dot(wn, inp.world_tan.xyz));
    let wb = cross(wn, wt) * inp.world_tan.w;
    let n = normalize(wt * n_tex.x + wb * n_tex.y + wn * n_tex.z);
    let v = normalize(u.camera_pos.xyz - inp.world_pos);

    if (mode == 1) {
        let l = normalize(u.key_dir.xyz);
        let diff = max(dot(wn, l), 0.0) * 0.55 + 0.45;
        let clay = vec3<f32>(0.78, 0.77, 0.74) * diff * mix(0.22, 1.0, ao);
        let out_a = select(1.0, clamp(albedo_rgba.a + 0.15, 0.25, 0.85), alpha_mode == 2);
        return vec4<f32>(linear_to_srgb(aces_filmic(clay * exposure)), out_a);
    }
    if (mode == 2) {
        return vec4<f32>(n * 0.5 + 0.5, 1.0);
    }
    if (mode == 3) {
        return vec4<f32>(0.08, 0.14, 0.22, 1.0);
    }

    let albedo = srgb_to_linear(albedo_rgba.rgb);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    var color = vec3<f32>(0.0);
    color += eval_light(n, v, normalize(u.key_dir.xyz), vec3<f32>(2.9, 2.75, 2.45) * u.key_dir.w, albedo, roughness, metallic, f0);
    color += eval_light(n, v, normalize(u.fill_dir.xyz), vec3<f32>(1.1, 1.25, 1.55) * u.fill_dir.w, albedo, roughness, metallic, f0);
    let rim_dir = normalize(vec3<f32>(-u.key_dir.x * 0.8, 0.45, -u.key_dir.z));
    color += eval_light(n, v, rim_dir, vec3<f32>(0.9, 0.95, 1.15), albedo, roughness, metallic, f0);

    let ndotv = max(dot(n, v), 0.0);
    let diff_ibl = env_gradient(n) * albedo * (1.0 - metallic) * 0.55;
    let r = reflect(-v, n);
    let spec_ibl_col = mix(env_gradient(r), env_gradient(vec3<f32>(0.0, 1.0, 0.0)) * 0.6 + vec3<f32>(0.15), roughness * roughness);
    let f_ibl = fresnel_schlick(ndotv, f0);
    let spec_ibl = spec_ibl_col * f_ibl * (1.0 - roughness * 0.72) * 0.85;
    color += (diff_ibl + spec_ibl) * mix(0.28, 1.0, ao);

    // Emissive radiance added BEFORE ACES Filmic tone mapping
    if (emissive_strength > 0.0) {
        color += srgb_to_linear(em_srgb) * emissive_strength;
    }

    var final_alpha: f32 = 1.0;
    if (alpha_mode == 2) {
        // Physical Fresnel-boosted glass/water alpha so glancing angles catch bright reflections while center stays clear!
        let fres = fresnel_schlick(ndotv, vec3<f32>(0.04)).r;
        let trans_tint = mix(albedo * 0.35, spec_ibl_col * 1.4, clamp(fres * 1.8, 0.0, 1.0));
        color = mix(color, trans_tint + spec_ibl * 2.2, transmission * 0.55);
        final_alpha = clamp(albedo_rgba.a * (1.0 - transmission * 0.45) + fres * 0.75, 0.14, 0.95);
    }

    let mapped = linear_to_srgb(aces_filmic(color * exposure));
    return vec4<f32>(mapped, final_alpha);
}
