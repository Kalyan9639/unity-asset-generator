"""MaterialGraph SSA IR -> Fused WGSL Compute ShaderGen Compiler & Intel UHD Dispatcher.

Compiles any validated `CompiledMaterialIR` into a single fused WGSL compute shader
evaluating base_color, alpha, roughness, metallic, height, and emissive across all
occupied texels in one GPU pass (<50ms at 1024^2 on Intel UHD Graphics), matching
`evaluate_material_graph_cpu()` within < 3/255 MAE.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import wgpu

from assetforge.compute.wgpu_context import WgpuContext
from assetforge.materials.graph import (
    MAT_NODE_SCHEMAS,
    TYPE_SCALAR,
    TYPE_VEC2,
    TYPE_VEC3,
    CompiledMaterialIR,
    MaterialEvalResult,
    SSAInstruction,
)
from assetforge.materials.noise_ops import srgb_hex_or_rgb

logger = logging.getLogger(__name__)

_WGSL_PRELUDE = """
struct MatUniforms {
    count: u32,
    seed: u32,
    pad0: u32,
    pad1: u32,
};

struct TexelIn {
    wpos_h: vec4<f32>,    // xyz = world_pos, w = height_norm
    wnrm_curv: vec4<f32>, // xyz = world_normal, w = curvature
    uv_slp_ao: vec4<f32>, // xy = uv, z = slope, w = geo_ao
    seed_flow: vec4<f32>, // x = part_seed, y = flow_map, zw = pad
};

struct TexelOut {
    rgba: vec4<f32>,      // rgb = base_color, a = alpha
    rmh: vec4<f32>,       // x = roughness, y = metallic, z = height, w = 0
    emissive: vec4<f32>,  // rgb = emissive_color, w = 0
};

@group(0) @binding(0) var<uniform> u: MatUniforms;
@group(0) @binding(1) var<storage, read> in_buf: array<TexelIn>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<TexelOut>;

const PI: f32 = 3.14159265359;

fn hash3_f(ix: i32, iy: i32, iz: i32, seed: u32) -> f32 {
    var h: u32 = bitcast<u32>(ix) * 374761393u + bitcast<u32>(iy) * 668265263u + bitcast<u32>(iz) * 2147483647u + seed * 1274126177u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return f32(h) * (1.0 / 4294967296.0);
}

fn vnoise3(pts: vec3<f32>, scale: f32, seed: u32) -> f32 {
    let p = pts * scale;
    let pf = floor(p);
    let f = p - pf;
    let uv = f * f * (vec3<f32>(3.0) - 2.0 * f);
    let ix = i32(pf.x); let iy = i32(pf.y); let iz = i32(pf.z);
    let c000 = hash3_f(ix, iy, iz, seed);
    let c100 = hash3_f(ix + 1, iy, iz, seed);
    let c010 = hash3_f(ix, iy + 1, iz, seed);
    let c110 = hash3_f(ix + 1, iy + 1, iz, seed);
    let c001 = hash3_f(ix, iy, iz + 1, seed);
    let c101 = hash3_f(ix + 1, iy, iz + 1, seed);
    let c011 = hash3_f(ix, iy + 1, iz + 1, seed);
    let c111 = hash3_f(ix + 1, iy + 1, iz + 1, seed);
    let x00 = mix(c000, c100, uv.x);
    let x10 = mix(c010, c110, uv.x);
    let x01 = mix(c001, c101, uv.x);
    let x11 = mix(c011, c111, uv.x);
    let y0 = mix(x00, x10, uv.y);
    let y1 = mix(x01, x11, uv.y);
    return mix(y0, y1, uv.z);
}

fn fbm3(pts: vec3<f32>, scale: f32, octaves: i32, lac: f32, gain: f32, seed: u32) -> f32 {
    var out_v: f32 = 0.0;
    var amp: f32 = 1.0;
    var freq: f32 = scale;
    var norm: f32 = 0.0;
    for (var i: i32 = 0; i < octaves; i = i + 1) {
        let n = vnoise3(pts, freq, seed + u32(i) * 1013u) * 2.0 - 1.0;
        out_v = out_v + n * amp;
        norm = norm + amp;
        freq = freq * lac;
        amp = amp * gain;
    }
    return out_v / max(norm, 1e-6);
}

fn ridged3(pts: vec3<f32>, scale: f32, octaves: i32, sharpness: f32, seed: u32) -> f32 {
    var out_v: f32 = 0.0;
    var amp: f32 = 1.0;
    var freq: f32 = scale;
    var norm: f32 = 0.0;
    for (var i: i32 = 0; i < octaves; i = i + 1) {
        let n = vnoise3(pts, freq, seed + u32(i) * 1619u) * 2.0 - 1.0;
        let r = pow(clamp(1.0 - abs(n), 0.0, 1.0), sharpness);
        out_v = out_v + r * amp;
        norm = norm + amp;
        freq = freq * 2.05;
        amp = amp * 0.5;
    }
    return clamp(out_v / max(norm, 1e-6), 0.0, 1.0);
}

fn worley3(pts: vec3<f32>, scale: f32, seed: u32) -> vec3<f32> {
    let p = pts * scale;
    let cf = floor(p);
    let frac = p - cf;
    let ci = vec3<i32>(i32(cf.x), i32(cf.y), i32(cf.z));
    var d1: f32 = 1e9;
    var d2: f32 = 1e9;
    var cid: f32 = 0.0;
    for (var oz: i32 = -1; oz <= 1; oz = oz + 1) {
        for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
            for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
                let cx = ci.x + ox; let cy = ci.y + oy; let cz = ci.z + oz;
                let jx = hash3_f(cx, cy, cz, seed + 17u);
                let jy = hash3_f(cx, cy, cz, seed + 53u);
                let jz = hash3_f(cx, cy, cz, seed + 97u);
                let d = vec3<f32>(f32(ox) + jx, f32(oy) + jy, f32(oz) + jz) - frac;
                let dist2 = dot(d, d);
                if (dist2 < d1) {
                    d2 = d1;
                    d1 = dist2;
                    cid = hash3_f(cx, cy, cz, seed + 211u);
                } else if (dist2 < d2) {
                    d2 = dist2;
                }
            }
        }
    }
    let s1 = sqrt(max(d1, 0.0));
    let s2 = sqrt(max(d2, 0.0));
    return vec3<f32>(clamp(s1, 0.0, 1.0), clamp(s2 - s1, 0.0, 1.0), cid);
}

fn rgb_to_hsv(c: vec3<f32>) -> vec3<f32> {
    let cmax = max(max(c.r, c.g), c.b);
    let cmin = min(min(c.r, c.g), c.b);
    let d = cmax - cmin;
    var h: f32 = 0.0;
    if (d > 1e-6) {
        if (cmax == c.r) {
            h = (((c.g - c.b) / d) % 6.0) / 6.0;
            if (h < 0.0) { h = h + 1.0; }
        } else if (cmax == c.g) {
            h = (((c.b - c.r) / d) + 2.0) / 6.0;
        } else {
            h = (((c.r - c.g) / d) + 4.0) / 6.0;
        }
    }
    let s = select(0.0, d / max(cmax, 1e-6), cmax > 1e-6);
    return vec3<f32>(h, s, cmax);
}

fn hsv_to_rgb(hsv: vec3<f32>) -> vec3<f32> {
    let h = fract(hsv.x) * 6.0;
    let s = clamp(hsv.y, 0.0, 1.0);
    let v = clamp(hsv.z, 0.0, 1.0);
    let c = v * s;
    let x = c * (1.0 - abs((h % 2.0) - 1.0));
    let m = v - c;
    let sector = i32(floor(h)) % 6;
    var rgb = vec3<f32>(0.0);
    if (sector == 0) { rgb = vec3<f32>(c, x, 0.0); }
    else if (sector == 1) { rgb = vec3<f32>(x, c, 0.0); }
    else if (sector == 2) { rgb = vec3<f32>(0.0, c, x); }
    else if (sector == 3) { rgb = vec3<f32>(0.0, x, c); }
    else if (sector == 4) { rgb = vec3<f32>(x, 0.0, c); }
    else { rgb = vec3<f32>(c, 0.0, x); }
    return clamp(rgb + vec3<f32>(m), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn leaf_cluster_card(uv: vec2<f32>, leaf_count: i32, serration: f32, seed: u32) -> vec4<f32> {
    let su = uv.x;
    let sv = uv.y;
    let phase = f32(seed % 17u) * 0.2;
    let stem_x = 0.5 + sin(sv * 4.2 + phase) * 0.035;
    let stem_w = 0.022 * (1.0 - sv * 0.65);
    let stem_mask = select(0.0, 1.0, abs(su - stem_x) < stem_w && sv >= 0.02 && sv <= 0.88);
    var alpha: f32 = stem_mask;
    var vein: f32 = stem_mask * 0.85;
    var tint: f32 = 0.5;

    let k = clamp(leaf_count, 3, 15);
    let n_pairs = (k - 1) / 2;
    for (var i: i32 = 0; i < n_pairs; i = i + 1) {
        let t = (f32(i) + 0.5) / max(1.0, f32(n_pairs));
        let av = 0.14 + t * 0.64;
        let size_env = 0.72 + 0.35 * sin(t * PI);
        let ang_base = 0.88 - 0.36 * t;
        for (var si: i32 = 0; si < 2; si = si + 1) {
            let side = select(1.0, -1.0, si == 0);
            let h_u = (u32(i) * 73u + select(1u, 2u, si == 0) * 19u + seed * 31u) & 255u;
            let h = f32(h_u) / 255.0;
            let av_j = av + (h - 0.5) * 0.04;
            let ang = side * (ang_base + (h - 0.5) * 0.16);
            let llen = (0.29 * size_env) * (0.9 + h * 0.22);
            let lwid = llen * 0.56;
            let sx0 = 0.5 + sin(av_j * 4.2 + phase) * 0.035;
            let dx = su - sx0;
            let dy = sv - av_j;
            let ca = cos(-ang);
            let sa = sin(-ang);
            let lx = dx * ca - dy * sa;
            let ly = dx * sa + dy * ca;
            let lt = ly / max(llen, 1e-4);
            let prof = sin(clamp(lt, 0.0, 1.0) * PI) * pow(clamp(1.0 - lt * 0.28, 0.1, 1.0), 0.7);
            let teeth = 1.0 + serration * sin(lt * 28.0);
            let half_w = (lwid * 0.5) * prof * teeth;
            if (lt >= 0.0 && lt <= 1.0 && abs(lx) <= half_w) {
                let midrib = exp(-pow(lx / max(lwid * 0.04, 1e-4), 2.0)) * clamp(1.0 - lt * 0.7, 0.0, 1.0);
                let lat_v = pow(clamp(sin((lt * 16.0 - abs(lx) * 32.0) * PI) * 0.5 + 0.5, 0.0, 1.0), 6.0);
                let edge_s = clamp((half_w - abs(lx)) / max(lwid * 0.08, 1e-4), 0.0, 1.0);
                let lh = clamp(0.35 + midrib * 0.45 + lat_v * 0.18 * edge_s, 0.0, 1.0);
                alpha = 1.0;
                vein = max(vein, lh);
                tint = 0.25 + h * 0.55 + lt * 0.2;
            }
        }
    }
    // Terminal leaf
    {
        let av_j = 0.74;
        let llen = 0.24;
        let lwid = 0.14;
        let sx0 = 0.5 + sin(av_j * 4.2 + phase) * 0.035;
        let lx = su - sx0;
        let ly = sv - av_j;
        let lt = ly / llen;
        let prof = sin(clamp(lt, 0.0, 1.0) * PI) * pow(clamp(1.0 - lt * 0.28, 0.1, 1.0), 0.7);
        let teeth = 1.0 + serration * sin(lt * 28.0);
        let half_w = (lwid * 0.5) * prof * teeth;
        if (lt >= 0.0 && lt <= 1.0 && abs(lx) <= half_w) {
            let midrib = exp(-pow(lx / max(lwid * 0.04, 1e-4), 2.0)) * clamp(1.0 - lt * 0.7, 0.0, 1.0);
            let lat_v = pow(clamp(sin((lt * 16.0 - abs(lx) * 32.0) * PI) * 0.5 + 0.5, 0.0, 1.0), 6.0);
            let edge_s = clamp((half_w - abs(lx)) / max(lwid * 0.08, 1e-4), 0.0, 1.0);
            let lh = clamp(0.35 + midrib * 0.45 + lat_v * 0.18 * edge_s, 0.0, 1.0);
            alpha = 1.0;
            vein = max(vein, lh);
            tint = 0.25 + 0.65 * 0.55 + lt * 0.2;
        }
    }
    return vec4<f32>(alpha, vein, clamp(tint, 0.0, 1.0), stem_mask);
}
"""


def _f(v: float) -> str:
    return f"{float(v):.6f}"


def _vec3_lit(rgb: np.ndarray) -> str:
    return f"vec3<f32>({_f(rgb[0])}, {_f(rgb[1])}, {_f(rgb[2])})"


def generate_wgsl_for_material_ir(ir: CompiledMaterialIR) -> str:
    """Compile a validated CompiledMaterialIR into a complete fused WGSL compute shader."""
    lines: list[str] = [_WGSL_PRELUDE]
    lines.append("@compute @workgroup_size(64, 1, 1)")
    lines.append("fn main(@builtin(global_invocation_id) gid: vec3<u32>) {")
    lines.append("    let idx = gid.x;")
    lines.append("    if (idx >= u.count) { return; }")
    lines.append("    let tin = in_buf[idx];")
    lines.append("    let in_wpos = tin.wpos_h.xyz;")
    lines.append("    let in_height = tin.wpos_h.w;")
    lines.append("    let in_wnrm = tin.wnrm_curv.xyz;")
    lines.append("    let in_curv = tin.wnrm_curv.w;")
    lines.append("    let in_uv = tin.uv_slp_ao.xy;")
    lines.append("    let in_slope = tin.uv_slp_ao.z;")
    lines.append("    let in_geo_ao = tin.uv_slp_ao.w;")
    lines.append("    let in_part_seed = tin.seed_flow.x;")
    lines.append("    let in_flow = tin.seed_flow.y;")

    var_expr: dict[tuple[str, str], tuple[str, str]] = {}  # (nid, sock) -> (wgsl_expr, type)
    counter = 0

    def new_var(prefix: str = "v") -> str:
        nonlocal counter
        counter += 1
        return f"{prefix}_{counter}"

    def coerce(expr: str, src_t: str, dst_t: str) -> str:
        if src_t == dst_t:
            return expr
        if dst_t == TYPE_SCALAR:
            if src_t == TYPE_VEC2:
                return f"({expr}).x"
            return f"dot({expr}, vec3<f32>(0.2126, 0.7152, 0.0722))"
        if dst_t == TYPE_VEC3:
            if src_t == TYPE_SCALAR:
                return f"vec3<f32>({expr})"
            if src_t == TYPE_VEC2:
                return f"vec3<f32>({expr}, 0.0)"
        if dst_t == TYPE_VEC2:
            if src_t == TYPE_SCALAR:
                return f"vec2<f32>({expr})"
            if src_t == TYPE_VEC3:
                return f"({expr}).xy"
        return expr

    def get_in(inst: SSAInstruction, sock: str, dst_t: str, default_expr: str) -> str:
        if sock in inst.inputs:
            e, st = var_expr[inst.inputs[sock]]
            return coerce(e, st, dst_t)
        return default_expr

    out_bc = "vec3<f32>(0.5)"
    out_al = "1.0"
    out_rg = "0.65"
    out_mt = "0.0"
    out_hg = "0.5"
    out_em = "vec3<f32>(0.0)"

    for inst in ir.instructions:
        nid = inst.node_id
        nt = inst.node_type
        p = inst.params

        if nt == "input.world_pos":
            var_expr[(nid, "vec3")] = ("in_wpos", TYPE_VEC3)
        elif nt == "input.uv":
            var_expr[(nid, "vec2")] = ("in_uv", TYPE_VEC2)
            var_expr[(nid, "vec3")] = ("vec3<f32>(in_uv, 0.0)", TYPE_VEC3)
        elif nt == "input.world_normal":
            var_expr[(nid, "vec3")] = ("in_wnrm", TYPE_VEC3)
        elif nt == "input.slope":
            var_expr[(nid, "scalar")] = ("in_slope", TYPE_SCALAR)
        elif nt == "input.height":
            var_expr[(nid, "scalar")] = ("in_height", TYPE_SCALAR)
        elif nt == "input.curvature":
            var_expr[(nid, "scalar")] = ("in_curv", TYPE_SCALAR)
        elif nt == "input.geo_ao":
            var_expr[(nid, "scalar")] = ("in_geo_ao", TYPE_SCALAR)
        elif nt == "input.part_seed":
            var_expr[(nid, "scalar")] = ("in_part_seed", TYPE_SCALAR)
        elif nt == "input.flow_map":
            var_expr[(nid, "scalar")] = ("in_flow", TYPE_SCALAR)
        elif nt == "const.scalar":
            vn = new_var("cs")
            lines.append(f"    let {vn}: f32 = {_f(float(p.get('value', 0.0)))};")
            var_expr[(nid, "scalar")] = (vn, TYPE_SCALAR)
        elif nt == "const.color":
            vn = new_var("cc")
            col = srgb_hex_or_rgb(p.get("color", "#808080"))
            lines.append(f"    let {vn}: vec3<f32> = {_vec3_lit(col)};")
            var_expr[(nid, "rgb")] = (vn, TYPE_VEC3)
            var_expr[(nid, "vec3")] = (vn, TYPE_VEC3)
        elif nt == "const.vec3":
            vn = new_var("cv")
            v = np.asarray(p.get("value", [0.0, 0.0, 0.0]), dtype=np.float32)
            lines.append(f"    let {vn}: vec3<f32> = {_vec3_lit(v)};")
            var_expr[(nid, "vec3")] = (vn, TYPE_VEC3)
        elif nt == "vec.split":
            src = get_in(inst, "vec", TYPE_VEC3, "in_wpos")
            vn = new_var("vs")
            lines.append(f"    let {vn}: vec3<f32> = {src};")
            var_expr[(nid, "x")] = (f"{vn}.x", TYPE_SCALAR)
            var_expr[(nid, "y")] = (f"{vn}.y", TYPE_SCALAR)
            var_expr[(nid, "z")] = (f"{vn}.z", TYPE_SCALAR)
        elif nt == "vec.combine":
            vx = get_in(inst, "x", TYPE_SCALAR, _f(float(p.get("x", 0.0))))
            vy = get_in(inst, "y", TYPE_SCALAR, _f(float(p.get("y", 0.0))))
            vz = get_in(inst, "z", TYPE_SCALAR, _f(float(p.get("z", 0.0))))
            vn = new_var("vc")
            lines.append(f"    let {vn}: vec3<f32> = vec3<f32>({vx}, {vy}, {vz});")
            var_expr[(nid, "vec3")] = (vn, TYPE_VEC3)
        elif nt == "vec.scale_offset":
            c = get_in(inst, "coord", TYPE_VEC3, "in_wpos")
            sc = np.asarray(p.get("scale", [1.0, 1.0, 1.0]), dtype=np.float32)
            of = np.asarray(p.get("offset", [0.0, 0.0, 0.0]), dtype=np.float32)
            vn = new_var("vso")
            lines.append(f"    let {vn}: vec3<f32> = ({c}) * {_vec3_lit(sc)} + {_vec3_lit(of)};")
            var_expr[(nid, "vec3")] = (vn, TYPE_VEC3)
        elif nt == "vec.domain_warp":
            c = get_in(inst, "coord", TYPE_VEC3, "in_wpos")
            sc = _f(float(p.get("scale", 2.0)))
            st = _f(float(p.get("strength", 0.25)))
            oc = max(1, min(8, int(p.get("octaves", 3))))
            so = int(p.get("seed_offset", 0)) & 0xFFFF
            vn = new_var("vdw")
            lines.append(f"    let {vn}_c = {c};")
            lines.append(f"    let {vn} = {vn}_c + vec3<f32>(fbm3({vn}_c, {sc}, {oc}, 2.03, 0.5, u.seed + {so + 11}u), fbm3({vn}_c, {sc}, {oc}, 2.03, 0.5, u.seed + {so + 37}u), fbm3({vn}_c, {sc}, {oc}, 2.03, 0.5, u.seed + {so + 73}u)) * {st};")
            var_expr[(nid, "vec3")] = (vn, TYPE_VEC3)
        elif nt == "noise.value":
            c = get_in(inst, "coord", TYPE_VEC3, "in_wpos")
            sc = _f(float(p.get("scale", 2.0)))
            so = int(p.get("seed_offset", 0)) & 0xFFFF
            vn = new_var("nv")
            lines.append(f"    let {vn}: f32 = vnoise3({c}, {sc}, u.seed + {so}u);")
            var_expr[(nid, "scalar")] = (vn, TYPE_SCALAR)
        elif nt == "noise.fbm":
            c = get_in(inst, "coord", TYPE_VEC3, "in_wpos")
            sc = _f(float(p.get("scale", 3.0)))
            oc = max(1, min(8, int(p.get("octaves", 4))))
            lac = _f(float(p.get("lacunarity", 2.03)))
            gn = _f(float(p.get("gain", 0.5)))
            so = int(p.get("seed_offset", 0)) & 0xFFFF
            vn = new_var("nf")
            expr = f"fbm3({c}, {sc}, {oc}, {lac}, {gn}, u.seed + {so}u)"
            if bool(p.get("normalize01", False)):
                expr = f"clamp(({expr}) * 0.5 + 0.5, 0.0, 1.0)"
            lines.append(f"    let {vn}: f32 = {expr};")
            var_expr[(nid, "scalar")] = (vn, TYPE_SCALAR)
        elif nt == "noise.ridged":
            c = get_in(inst, "coord", TYPE_VEC3, "in_wpos")
            sc = _f(float(p.get("scale", 3.0)))
            oc = max(1, min(8, int(p.get("octaves", 4))))
            sh = _f(float(p.get("sharpness", 1.8)))
            so = int(p.get("seed_offset", 0)) & 0xFFFF
            vn = new_var("nr")
            lines.append(f"    let {vn}: f32 = ridged3({c}, {sc}, {oc}, {sh}, u.seed + {so}u);")
            var_expr[(nid, "scalar")] = (vn, TYPE_SCALAR)
        elif nt == "noise.worley":
            c = get_in(inst, "coord", TYPE_VEC3, "in_wpos")
            sc = _f(float(p.get("scale", 4.0)))
            so = int(p.get("seed_offset", 0)) & 0xFFFF
            vn = new_var("nw")
            lines.append(f"    let {vn}: vec3<f32> = worley3({c}, {sc}, u.seed + {so}u);")
            var_expr[(nid, "scalar")] = (f"{vn}.x", TYPE_SCALAR)
            var_expr[(nid, "edge")] = (f"{vn}.y", TYPE_SCALAR)
            var_expr[(nid, "cell")] = (f"{vn}.z", TYPE_SCALAR)
        elif nt == "pattern.wood_grain":
            cspace = str(p.get("coord_space", "uv")).lower()
            sc = float(p.get("scale", 1.0))
            rf = float(p.get("ring_freq", 14.0))
            wp = _f(float(p.get("warp", 0.75)))
            so = int(p.get("seed_offset", 0)) & 0xFFFF
            c3 = get_in(inst, "coord", TYPE_VEC3, "in_wpos")
            uv_e = get_in(inst, "uv", TYPE_VEC2, "in_uv")
            vn = new_var("wg")
            lines.append(f"    let {vn}_c = {c3};")
            lines.append(f"    let {vn}_nw = fbm3({vn}_c, {_f(3.8 * sc)}, 4, 2.03, 0.5, u.seed + {so}u);")
            if cspace == "uv":
                lines.append(f"    let {vn}_uv = {uv_e};")
                lines.append(f"    let {vn}_ac = {vn}_uv.x * {_f(rf * sc)};")
                lines.append(f"    let {vn}_al = {vn}_uv.y * {_f(3.2 * sc)};")
            elif cspace == "world_x":
                lines.append(f"    let {vn}_ac = ({vn}_c.y + {vn}_c.z * 0.4) * {_f(rf * sc)};")
                lines.append(f"    let {vn}_al = {vn}_c.x * {_f(3.2 * sc)};")
            elif cspace == "world_z":
                lines.append(f"    let {vn}_ac = ({vn}_c.x + {vn}_c.y * 0.4) * {_f(rf * sc)};")
                lines.append(f"    let {vn}_al = {vn}_c.z * {_f(3.2 * sc)};")
            else:
                lines.append(f"    let {vn}_ac = ({vn}_c.x * 0.75 + {vn}_c.z * 0.75) * {_f(rf * sc)};")
                lines.append(f"    let {vn}_al = {vn}_c.y * {_f(3.2 * sc)};")
            lines.append(f"    let {vn}_rg = clamp(sin(({vn}_ac + {vn}_nw * {wp} + sin({vn}_al) * 0.25) * PI) * 0.5 + 0.5, 0.0, 1.0);")
            lines.append(f"    let {vn}_fb = clamp(sin(({vn}_ac * 3.6 + {vn}_nw * 1.1) * PI) * 0.5 + 0.5, 0.0, 1.0);")
            lines.append(f"    let {vn}: f32 = clamp(pow({vn}_rg, 0.7) * 0.65 + {vn}_fb * 0.35, 0.0, 1.0);")
            var_expr[(nid, "scalar")] = (vn, TYPE_SCALAR)
        elif nt == "pattern.bark_furrows":
            uv_e = get_in(inst, "uv", TYPE_VEC2, "in_uv")
            c3 = get_in(inst, "coord", TYPE_VEC3, "in_wpos")
            su = _f(float(p.get("scale_u", 18.0)))
            sv = _f(float(p.get("scale_v", 3.5)))
            so = int(p.get("seed_offset", 0)) & 0xFFFF
            vn = new_var("bk")
            lines.append(f"    let {vn}_uv = {uv_e}; let {vn}_c3 = {c3};")
            lines.append(f"    let {vn}_bc = vec3<f32>({vn}_uv.x * {su}, {vn}_uv.y * {sv}, {vn}_c3.x * 0.35);")
            lines.append(f"    let {vn}_wn = fbm3({vn}_bc, 1.4, 3, 2.0, 0.5, u.seed + {so + 19}u);")
            lines.append(f"    let {vn}_wp = vec3<f32>({vn}_bc.x + {vn}_wn * 1.15, {vn}_bc.y, {vn}_bc.z);")
            lines.append(f"    let {vn}_rd = ridged3({vn}_wp, 1.6, 4, 2.1, u.seed + {so + 43}u);")
            lines.append(f"    let {vn}_wl = worley3({vn}_wp, 1.9, u.seed + {so + 89}u);")
            lines.append(f"    let {vn}: f32 = clamp({vn}_rd * 0.58 + clamp({vn}_wl.y * 2.2, 0.0, 1.0) * 0.42, 0.0, 1.0);")
            var_expr[(nid, "scalar")] = (vn, TYPE_SCALAR)
        elif nt == "pattern.leaf_cluster_card":
            uv_e = get_in(inst, "uv", TYPE_VEC2, "in_uv")
            lc = max(3, min(15, int(p.get("leaf_count", 9))))
            sr = _f(float(p.get("serration", 0.08)))
            so = int(p.get("seed_offset", 0)) & 0xFFFF
            vn = new_var("lf")
            lines.append(f"    let {vn}: vec4<f32> = leaf_cluster_card({uv_e}, {lc}, {sr}, u.seed + {so}u);")
            var_expr[(nid, "alpha")] = (f"{vn}.x", TYPE_SCALAR)
            var_expr[(nid, "vein")] = (f"{vn}.y", TYPE_SCALAR)
            var_expr[(nid, "tint")] = (f"{vn}.z", TYPE_SCALAR)
            var_expr[(nid, "stem")] = (f"{vn}.w", TYPE_SCALAR)
        elif nt == "pattern.brick":
            c3 = get_in(inst, "coord", TYPE_VEC3, "in_wpos")
            sx = _f(float(p.get("scale_x", 4.0)))
            sy = _f(float(p.get("scale_y", 8.0)))
            mw = float(p.get("mortar_width", 0.06))
            ro = _f(float(p.get("row_offset", 0.5)))
            so = int(p.get("seed_offset", 0)) & 0xFFFF
            vn = new_var("br")
            lines.append(f"    let {vn}_c = {c3};")
            lines.append(f"    let {vn}_by = {vn}_c.y * {sy};")
            lines.append(f"    let {vn}_row = i32(floor({vn}_by));")
            lines.append(f"    let {vn}_rmod = f32(({vn}_row % 2 + 2) % 2);")
            lines.append(f"    let {vn}_bxs = ({vn}_c.x + {vn}_c.z) * {sx} + {vn}_rmod * {ro};")
            lines.append(f"    let {vn}_col = i32(floor({vn}_bxs));")
            lines.append(f"    let {vn}_fx = {vn}_bxs - f32({vn}_col);")
            lines.append(f"    let {vn}_fy = {vn}_by - f32({vn}_row);")
            lines.append(f"    let {vn}_in = ({vn}_fx > {_f(mw * 0.5)} && {vn}_fx < {_f(1.0 - mw * 0.5)} && {vn}_fy > {_f(mw)} && {vn}_fy < {_f(1.0 - mw)});")
            lines.append(f"    let {vn}_b: f32 = select(0.0, 1.0, {vn}_in);")
            lines.append(f"    let {vn}_id: f32 = hash3_f({vn}_col, {vn}_row, 0, u.seed + {so}u);")
            var_expr[(nid, "brick")] = (f"{vn}_b", TYPE_SCALAR)
            var_expr[(nid, "cell")] = (f"{vn}_id", TYPE_SCALAR)
        elif nt == "pattern.weave":
            c3 = get_in(inst, "coord", TYPE_VEC3, "in_wpos")
            sc = _f(float(p.get("scale", 90.0)))
            vn = new_var("wv")
            lines.append(f"    let {vn}_c = {c3};")
            lines.append(f"    let {vn}: f32 = clamp((sin(({vn}_c.x + {vn}_c.z) * {sc}) * 0.25 + sin(({vn}_c.y + {vn}_c.z * 0.7) * {sc}) * 0.25 + 0.5), 0.0, 1.0);")
            var_expr[(nid, "scalar")] = (vn, TYPE_SCALAR)
        elif nt == "pattern.checker":
            c3 = get_in(inst, "coord", TYPE_VEC3, "in_wpos")
            sc = _f(float(p.get("scale", 4.0)))
            vn = new_var("ck")
            lines.append(f"    let {vn}_c = floor(({c3}) * {sc});")
            lines.append(f"    let {vn}_s = i32({vn}_c.x) + i32({vn}_c.y) + i32({vn}_c.z);")
            lines.append(f"    let {vn}: f32 = f32((({vn}_s % 2) + 2) % 2);")
            var_expr[(nid, "scalar")] = (vn, TYPE_SCALAR)
        elif nt == "pattern.stripes":
            c3 = get_in(inst, "coord", TYPE_VEC3, "in_wpos")
            ax = str(p.get("axis", "y")).lower()
            comp = ax if ax in ("x", "y", "z") else "y"
            sc = _f(float(p.get("scale", 10.0)) * math.pi)
            vn = new_var("st")
            lines.append(f"    let {vn}: f32 = sin(({c3}).{comp} * {sc}) * 0.5 + 0.5;")
            var_expr[(nid, "scalar")] = (vn, TYPE_SCALAR)
        elif nt == "math.op":
            op = str(p.get("op", "add")).lower()
            va = get_in(inst, "a", TYPE_SCALAR, _f(float(p.get("a", 0.0))))
            vb = get_in(inst, "b", TYPE_SCALAR, _f(float(p.get("b", 0.0))))
            vn = new_var("mo")
            if op == "add":
                expr = f"({va}) + ({vb})"
            elif op == "sub":
                expr = f"({va}) - ({vb})"
            elif op == "mul":
                expr = f"({va}) * ({vb})"
            elif op == "div":
                expr = f"({va}) / select(1.0, ({vb}), abs({vb}) > 1e-6)"
            elif op == "pow":
                expr = f"pow(max({va}, 0.0), {vb})"
            elif op == "abs":
                expr = f"abs({va})"
            elif op == "sin":
                expr = f"sin({va})"
            elif op == "cos":
                expr = f"cos({va})"
            elif op == "min":
                expr = f"min({va}, {vb})"
            elif op == "max":
                expr = f"max({va}, {vb})"
            elif op == "clamp":
                expr = f"clamp({va}, {_f(float(p.get('lo', 0.0)))}, {_f(float(p.get('hi', 1.0)))})"
            elif op == "invert":
                expr = f"1.0 - ({va})"
            elif op == "sqrt":
                expr = f"sqrt(max({va}, 0.0))"
            else:
                expr = f"({va})"
            lines.append(f"    let {vn}: f32 = {expr};")
            var_expr[(nid, "scalar")] = (vn, TYPE_SCALAR)
        elif nt == "math.smoothstep":
            x = get_in(inst, "x", TYPE_SCALAR, "0.0")
            e0 = float(p.get("edge0", 0.0))
            e1 = float(p.get("edge1", 1.0))
            span = e1 - e0 if abs(e1 - e0) > 1e-8 else 1.0
            vn = new_var("ss")
            lines.append(f"    let {vn}_t = clamp((({x}) - {_f(e0)}) / {_f(span)}, 0.0, 1.0);")
            lines.append(f"    let {vn}: f32 = {vn}_t * {vn}_t * (3.0 - 2.0 * {vn}_t);")
            var_expr[(nid, "scalar")] = (vn, TYPE_SCALAR)
        elif nt == "math.map_range":
            x = get_in(inst, "x", TYPE_SCALAR, "0.0")
            f0, f1 = float(p.get("from_min", 0.0)), float(p.get("from_max", 1.0))
            t0, t1 = float(p.get("to_min", 0.0)), float(p.get("to_max", 1.0))
            span = f1 - f0 if abs(f1 - f0) > 1e-8 else 1.0
            vn = new_var("mr")
            if bool(p.get("clamp", True)):
                lines.append(f"    let {vn}_t = clamp((({x}) - {_f(f0)}) / {_f(span)}, 0.0, 1.0);")
            else:
                lines.append(f"    let {vn}_t = (({x}) - {_f(f0)}) / {_f(span)};")
            lines.append(f"    let {vn}: f32 = {_f(t0)} + {vn}_t * {_f(t1 - t0)};")
            var_expr[(nid, "scalar")] = (vn, TYPE_SCALAR)
        elif nt == "color.mix":
            ca = _vec3_lit(srgb_hex_or_rgb(p.get("a", "#000000")))
            cb = _vec3_lit(srgb_hex_or_rgb(p.get("b", "#ffffff")))
            va = get_in(inst, "a", TYPE_VEC3, ca)
            vb = get_in(inst, "b", TYPE_VEC3, cb)
            vt = get_in(inst, "t", TYPE_SCALAR, _f(float(p.get("t", 0.5))))
            vn = new_var("cm")
            lines.append(f"    let {vn}: vec3<f32> = mix({va}, {vb}, clamp({vt}, 0.0, 1.0));")
            var_expr[(nid, "rgb")] = (vn, TYPE_VEC3)
            var_expr[(nid, "vec3")] = (vn, TYPE_VEC3)
        elif nt == "color.ramp":
            vt = get_in(inst, "t", TYPE_SCALAR, "0.0")
            stops = sorted(p.get("stops", [[0.0, "#000000"], [1.0, "#ffffff"]]), key=lambda s: float(s[0]))
            vn = new_var("cr")
            lines.append(f"    let {vn}_t = clamp({vt}, 0.0, 1.0);")
            c0 = _vec3_lit(srgb_hex_or_rgb(stops[0][1]))
            lines.append(f"    var {vn}: vec3<f32> = {c0};")
            for si in range(len(stops) - 1):
                x0, col0 = float(stops[si][0]), _vec3_lit(srgb_hex_or_rgb(stops[si][1]))
                x1, col1 = float(stops[si + 1][0]), _vec3_lit(srgb_hex_or_rgb(stops[si + 1][1]))
                span = max(x1 - x0, 1e-6)
                lines.append(f"    if ({vn}_t >= {_f(x0)}) {{ {vn} = mix({col0}, {col1}, clamp(({vn}_t - {_f(x0)}) / {_f(span)}, 0.0, 1.0)); }}")
            var_expr[(nid, "rgb")] = (vn, TYPE_VEC3)
            var_expr[(nid, "vec3")] = (vn, TYPE_VEC3)
        elif nt == "color.hsv_shift":
            cc = _vec3_lit(srgb_hex_or_rgb(p.get("color", "#808080")))
            vc = get_in(inst, "color", TYPE_VEC3, cc)
            hs = get_in(inst, "hue", TYPE_SCALAR, _f(float(p.get("hue_shift", 0.0))))
            vn = new_var("hs")
            lines.append(f"    let {vn}_h0 = rgb_to_hsv({vc});")
            lines.append(f"    let {vn}: vec3<f32> = hsv_to_rgb(vec3<f32>({vn}_h0.x + ({hs}), clamp({vn}_h0.y * {_f(float(p.get('sat_scale', 1.0)))}, 0.0, 1.0), clamp({vn}_h0.z * {_f(float(p.get('val_scale', 1.0)))}, 0.0, 1.0)));")
            var_expr[(nid, "rgb")] = (vn, TYPE_VEC3)
        elif nt == "output.principled":
            out_bc = get_in(inst, "base_color", TYPE_VEC3, _vec3_lit(srgb_hex_or_rgb(p.get("base_color", "#808080"))))
            out_al = get_in(inst, "alpha", TYPE_SCALAR, _f(float(p.get("alpha", 1.0))))
            out_rg = get_in(inst, "roughness", TYPE_SCALAR, _f(float(p.get("roughness", 0.65))))
            out_mt = get_in(inst, "metallic", TYPE_SCALAR, _f(float(p.get("metallic", 0.0))))
            out_hg = get_in(inst, "height", TYPE_SCALAR, _f(float(p.get("height", 0.5))))
            out_em = get_in(inst, "emissive_color", TYPE_VEC3, _vec3_lit(srgb_hex_or_rgb(p.get("emissive_color", "#000000"))))

    lines.append(f"    out_buf[idx].rgba = vec4<f32>(clamp({out_bc}, vec3<f32>(0.0), vec3<f32>(1.0)), clamp({out_al}, 0.0, 1.0));")
    lines.append(f"    out_buf[idx].rmh = vec4<f32>(clamp({out_rg}, 0.04, 1.0), clamp({out_mt}, 0.0, 1.0), clamp({out_hg}, 0.0, 1.0), 0.0);")
    lines.append(f"    out_buf[idx].emissive = vec4<f32>(clamp({out_em}, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0);")
    lines.append("}")
    return "\n".join(lines)


def evaluate_material_graph_wgpu(
    ctx: WgpuContext,
    ir: CompiledMaterialIR,
    *,
    world_pos: np.ndarray,
    uv: np.ndarray,
    world_normal: np.ndarray,
    slope: np.ndarray,
    height: np.ndarray,
    curvature: np.ndarray,
    geo_ao: np.ndarray,
    part_seed: np.ndarray,
    flow_map: np.ndarray | None = None,
    seed: int = 42,
) -> MaterialEvalResult:
    """Compile (cached by IR hash) and dispatch a fused WGSL MaterialGraph shader on wgpu."""
    n = int(world_pos.shape[0])
    if n == 0:
        return MaterialEvalResult(
            base_color=np.zeros((0, 3), dtype=np.float32),
            alpha=np.ones(0, dtype=np.float32),
            roughness=np.full(0, 0.7, dtype=np.float32),
            metallic=np.zeros(0, dtype=np.float32),
            height=np.full(0, 0.5, dtype=np.float32),
            emissive=np.zeros((0, 3), dtype=np.float32),
            backend_used=f"wgpu:{ctx.adapter_info.backend_type}",
        )

    wgsl_src = generate_wgsl_for_material_ir(ir)
    mod = ctx.shader(f"matgraph_{ir.ir_hash}", code=wgsl_src)

    # Pack TexelIn: 16 floats = 64 bytes per texel
    in_arr = np.zeros((n, 16), dtype=np.float32)
    in_arr[:, 0:3] = world_pos
    in_arr[:, 3] = height
    in_arr[:, 4:7] = world_normal
    in_arr[:, 7] = curvature
    in_arr[:, 8:10] = uv
    in_arr[:, 10] = slope
    in_arr[:, 11] = geo_ao
    in_arr[:, 12] = part_seed
    if flow_map is not None:
        in_arr[:, 13] = flow_map

    dev = ctx.device
    pipe = dev.create_compute_pipeline(layout="auto", compute={"module": mod, "entry_point": "main"})

    # Process in chunks <= 262,144 texels to stay ultra-responsive on Intel iGPU without TDR
    chunk_size = 262144
    out_bc = np.zeros((n, 3), dtype=np.float32)
    out_al = np.ones(n, dtype=np.float32)
    out_rg = np.full(n, 0.65, dtype=np.float32)
    out_mt = np.zeros(n, dtype=np.float32)
    out_hg = np.full(n, 0.5, dtype=np.float32)
    out_em = np.zeros((n, 3), dtype=np.float32)

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        cnt = end - start
        u_data = np.array([cnt, seed & 0xFFFFFFFF, 0, 0], dtype=np.uint32)
        b_u = dev.create_buffer_with_data(data=u_data.tobytes(), usage=wgpu.BufferUsage.UNIFORM)
        b_in = dev.create_buffer_with_data(
            data=np.ascontiguousarray(in_arr[start:end]).tobytes(), usage=wgpu.BufferUsage.STORAGE
        )
        b_out = dev.create_buffer(
            size=cnt * 48,  # 12 float32 per TexelOut
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
        )
        bg = dev.create_bind_group(
            layout=pipe.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": b_u, "offset": 0, "size": b_u.size}},
                {"binding": 1, "resource": {"buffer": b_in, "offset": 0, "size": b_in.size}},
                {"binding": 2, "resource": {"buffer": b_out, "offset": 0, "size": b_out.size}},
            ],
        )
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(pipe)
        cp.set_bind_group(0, bg)
        cp.dispatch_workgroups((cnt + 63) // 64, 1, 1)
        cp.end()
        dev.queue.submit([enc.finish()])

        raw = ctx.read_float_buffer(b_out, cnt * 12).reshape((cnt, 12))
        out_bc[start:end] = raw[:, 0:3]
        out_al[start:end] = raw[:, 3]
        out_rg[start:end] = raw[:, 4]
        out_mt[start:end] = raw[:, 5]
        out_hg[start:end] = raw[:, 6]
        out_em[start:end] = raw[:, 8:11]

    return MaterialEvalResult(
        base_color=out_bc,
        alpha=out_al,
        roughness=out_rg,
        metallic=out_mt,
        height=out_hg,
        emissive=out_em,
        backend_used=f"wgpu:{ctx.adapter_info.backend_type}",
    )
