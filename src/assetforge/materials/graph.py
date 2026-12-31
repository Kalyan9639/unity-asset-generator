"""Compiled Procedural MaterialGraph SSA IR + Vectorized NumPy CPU Reference Evaluator.

Inspired by MaterialX / Blender Shader Nodes / Substance Designer:
A JSON `MaterialGraph` DAG is validated (types, cycles, required output), linearized into
SSA instructions, and evaluated identically on BOTH:
  - GPU via `wgsl_codegen.py` (fused WGSL compute shader running in <50ms on Intel UHD)
  - CPU via `evaluate_material_graph_cpu()` (exact NumPy vectorized reference fallback)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import xxhash

from assetforge.materials.noise_ops import srgb_hex_or_rgb


class MaterialGraphError(ValueError):
    """Raised on unknown material presets, invalid MaterialGraph JSON, type mismatches, or cycles."""


# Canonical port types in the MaterialGraph IR
TYPE_SCALAR = "scalar"
TYPE_VEC2 = "vec2"
TYPE_VEC3 = "vec3"


@dataclass(frozen=True)
class MatNodeSchema:
    type_name: str
    inputs: dict[str, str]
    outputs: dict[str, str]


MAT_NODE_SCHEMAS: dict[str, MatNodeSchema] = {
    # Inputs
    "input.world_pos": MatNodeSchema("input.world_pos", {}, {"vec3": TYPE_VEC3}),
    "input.uv": MatNodeSchema("input.uv", {}, {"vec2": TYPE_VEC2, "vec3": TYPE_VEC3}),
    "input.world_normal": MatNodeSchema("input.world_normal", {}, {"vec3": TYPE_VEC3}),
    "input.slope": MatNodeSchema("input.slope", {}, {"scalar": TYPE_SCALAR}),
    "input.height": MatNodeSchema("input.height", {}, {"scalar": TYPE_SCALAR}),
    "input.curvature": MatNodeSchema("input.curvature", {}, {"scalar": TYPE_SCALAR}),
    "input.geo_ao": MatNodeSchema("input.geo_ao", {}, {"scalar": TYPE_SCALAR}),
    "input.part_seed": MatNodeSchema("input.part_seed", {}, {"scalar": TYPE_SCALAR}),
    "input.flow_map": MatNodeSchema("input.flow_map", {}, {"scalar": TYPE_SCALAR}),
    # Constants & Vectors
    "const.scalar": MatNodeSchema("const.scalar", {}, {"scalar": TYPE_SCALAR}),
    "const.color": MatNodeSchema("const.color", {}, {"rgb": TYPE_VEC3, "vec3": TYPE_VEC3}),
    "const.vec3": MatNodeSchema("const.vec3", {}, {"vec3": TYPE_VEC3}),
    "vec.split": MatNodeSchema("vec.split", {"vec": TYPE_VEC3}, {"x": TYPE_SCALAR, "y": TYPE_SCALAR, "z": TYPE_SCALAR}),
    "vec.combine": MatNodeSchema("vec.combine", {"x": TYPE_SCALAR, "y": TYPE_SCALAR, "z": TYPE_SCALAR}, {"vec3": TYPE_VEC3}),
    "vec.scale_offset": MatNodeSchema("vec.scale_offset", {"coord": TYPE_VEC3}, {"vec3": TYPE_VEC3}),
    "vec.domain_warp": MatNodeSchema("vec.domain_warp", {"coord": TYPE_VEC3}, {"vec3": TYPE_VEC3}),
    # Procedural Noise & Patterns
    "noise.value": MatNodeSchema("noise.value", {"coord": TYPE_VEC3}, {"scalar": TYPE_SCALAR}),
    "noise.fbm": MatNodeSchema("noise.fbm", {"coord": TYPE_VEC3}, {"scalar": TYPE_SCALAR}),
    "noise.ridged": MatNodeSchema("noise.ridged", {"coord": TYPE_VEC3}, {"scalar": TYPE_SCALAR}),
    "noise.worley": MatNodeSchema("noise.worley", {"coord": TYPE_VEC3}, {"scalar": TYPE_SCALAR, "edge": TYPE_SCALAR, "cell": TYPE_SCALAR}),
    "pattern.wood_grain": MatNodeSchema("pattern.wood_grain", {"coord": TYPE_VEC3, "uv": TYPE_VEC2}, {"scalar": TYPE_SCALAR}),
    "pattern.bark_furrows": MatNodeSchema("pattern.bark_furrows", {"uv": TYPE_VEC2, "coord": TYPE_VEC3}, {"scalar": TYPE_SCALAR}),
    "pattern.leaf_cluster_card": MatNodeSchema(
        "pattern.leaf_cluster_card",
        {"uv": TYPE_VEC2},
        {"alpha": TYPE_SCALAR, "vein": TYPE_SCALAR, "tint": TYPE_SCALAR, "stem": TYPE_SCALAR},
    ),
    "pattern.brick": MatNodeSchema("pattern.brick", {"coord": TYPE_VEC3}, {"brick": TYPE_SCALAR, "cell": TYPE_SCALAR}),
    "pattern.weave": MatNodeSchema("pattern.weave", {"coord": TYPE_VEC3}, {"scalar": TYPE_SCALAR}),
    "pattern.checker": MatNodeSchema("pattern.checker", {"coord": TYPE_VEC3}, {"scalar": TYPE_SCALAR}),
    "pattern.stripes": MatNodeSchema("pattern.stripes", {"coord": TYPE_VEC3}, {"scalar": TYPE_SCALAR}),
    # Math & Color
    "math.op": MatNodeSchema("math.op", {"a": TYPE_SCALAR, "b": TYPE_SCALAR}, {"scalar": TYPE_SCALAR}),
    "math.smoothstep": MatNodeSchema("math.smoothstep", {"x": TYPE_SCALAR}, {"scalar": TYPE_SCALAR}),
    "math.map_range": MatNodeSchema("math.map_range", {"x": TYPE_SCALAR}, {"scalar": TYPE_SCALAR}),
    "color.mix": MatNodeSchema("color.mix", {"a": TYPE_VEC3, "b": TYPE_VEC3, "t": TYPE_SCALAR}, {"rgb": TYPE_VEC3, "vec3": TYPE_VEC3}),
    "color.ramp": MatNodeSchema("color.ramp", {"t": TYPE_SCALAR}, {"rgb": TYPE_VEC3, "vec3": TYPE_VEC3}),
    "color.hsv_shift": MatNodeSchema("color.hsv_shift", {"color": TYPE_VEC3, "hue": TYPE_SCALAR}, {"rgb": TYPE_VEC3}),
    # Terminal Output
    "output.principled": MatNodeSchema(
        "output.principled",
        {
            "base_color": TYPE_VEC3,
            "alpha": TYPE_SCALAR,
            "roughness": TYPE_SCALAR,
            "metallic": TYPE_SCALAR,
            "height": TYPE_SCALAR,
            "emissive_color": TYPE_VEC3,
        },
        {},
    ),
}


@dataclass(frozen=True)
class SSAInstruction:
    node_id: str
    node_type: str
    params: dict[str, Any]
    inputs: dict[str, tuple[str, str]]  # input_sock -> (src_node_id, src_sock)


@dataclass(frozen=True)
class CompiledMaterialIR:
    instructions: tuple[SSAInstruction, ...]
    output_node_id: str
    alpha_mode: str = "OPAQUE"
    alpha_cutoff: float = 0.5
    double_sided: bool = False
    normal_strength: float = 2.4
    emissive_strength: float = 0.0
    transmission: float = 0.0
    ior: float = 1.5
    ir_hash: str = ""


def _parse_ref(ref: str) -> tuple[str, str]:
    if not isinstance(ref, str) or ":" not in ref:
        raise MaterialGraphError(f"Invalid MaterialGraph edge endpoint {ref!r}; expected 'node_id:socket'")
    nid, sock = ref.split(":", 1)
    if not nid or not sock:
        raise MaterialGraphError(f"Invalid MaterialGraph edge endpoint {ref!r}")
    return nid, sock


def compile_material_graph(graph_dict: dict[str, Any]) -> CompiledMaterialIR:
    """Validate and linearize a JSON MaterialGraph DAG into a topologically sorted SSA IR."""
    if not isinstance(graph_dict, dict):
        raise MaterialGraphError("MaterialGraph must be a JSON object with 'nodes' and 'edges'")
    raw_nodes = graph_dict.get("nodes")
    raw_edges = graph_dict.get("edges", [])
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise MaterialGraphError("MaterialGraph must define a non-empty 'nodes' list")
    if not isinstance(raw_edges, list):
        raise MaterialGraphError("MaterialGraph 'edges' must be a list")

    node_map: dict[str, dict[str, Any]] = {}
    out_nodes: list[str] = []
    for rn in raw_nodes:
        if not isinstance(rn, dict) or "id" not in rn or "type" not in rn:
            raise MaterialGraphError(f"Invalid MaterialGraph node entry: {rn!r}")
        nid = str(rn["id"])
        ntype = str(rn["type"])
        if nid in node_map:
            raise MaterialGraphError(f"Duplicate MaterialGraph node id {nid!r}")
        if ntype not in MAT_NODE_SCHEMAS:
            raise MaterialGraphError(f"Unknown MaterialGraph node type {ntype!r} on node {nid!r}")
        node_map[nid] = {"id": nid, "type": ntype, "params": dict(rn.get("params") or {})}
        if ntype == "output.principled":
            out_nodes.append(nid)

    if len(out_nodes) != 1:
        raise MaterialGraphError(
            f"MaterialGraph must have exactly one 'output.principled' node, found {len(out_nodes)}"
        )
    out_id = out_nodes[0]

    incoming: dict[str, dict[str, tuple[str, str]]] = {nid: {} for nid in node_map}
    for re_edge in raw_edges:
        if not isinstance(re_edge, dict) or "from" not in re_edge or "to" not in re_edge:
            raise MaterialGraphError(f"Invalid MaterialGraph edge: {re_edge!r}")
        fn, fs = _parse_ref(re_edge["from"])
        tn, ts = _parse_ref(re_edge["to"])
        if fn not in node_map:
            raise MaterialGraphError(f"MaterialGraph edge references unknown source node {fn!r}")
        if tn not in node_map:
            raise MaterialGraphError(f"MaterialGraph edge references unknown target node {tn!r}")
        src_schema = MAT_NODE_SCHEMAS[node_map[fn]["type"]]
        dst_schema = MAT_NODE_SCHEMAS[node_map[tn]["type"]]
        if fs not in src_schema.outputs:
            raise MaterialGraphError(
                f"MaterialGraph node {fn!r} ({src_schema.type_name}) has no output socket {fs!r}"
            )
        if ts not in dst_schema.inputs:
            raise MaterialGraphError(
                f"MaterialGraph node {tn!r} ({dst_schema.type_name}) has no input socket {ts!r}"
            )
        if ts in incoming[tn]:
            raise MaterialGraphError(f"Multiple edges connected to MaterialGraph input {tn}:{ts}")
        incoming[tn][ts] = (fn, fs)

    # Global cycle detection + pull-based topological order from output.principled (dead-branch pruning!)
    state: dict[str, int] = {}
    topo: list[str] = []

    def dfs(nid: str) -> None:
        st = state.get(nid, 0)
        if st == 1:
            raise MaterialGraphError(f"Cycle detected in MaterialGraph involving node {nid!r}")
        if st == 2:
            return
        state[nid] = 1
        for src_nid, _src_sock in incoming[nid].values():
            dfs(src_nid)
        state[nid] = 2
        topo.append(nid)

    for nid in node_map:
        if state.get(nid, 0) == 0:
            # Check cycles everywhere, but only emit reachable instructions from out_id
            pass

    # Cycle check all nodes
    c_state: dict[str, int] = {}

    def chk_cyc(nid: str) -> None:
        st = c_state.get(nid, 0)
        if st == 1:
            raise MaterialGraphError(f"Cycle detected in MaterialGraph involving node {nid!r}")
        if st == 2:
            return
        c_state[nid] = 1
        for sn, _ in incoming[nid].values():
            chk_cyc(sn)
        c_state[nid] = 2

    for nid in node_map:
        chk_cyc(nid)

    dfs(out_id)

    insts = tuple(
        SSAInstruction(
            node_id=nid,
            node_type=node_map[nid]["type"],
            params=node_map[nid]["params"],
            inputs=dict(incoming[nid]),
        )
        for nid in topo
    )

    op = node_map[out_id]["params"]
    alpha_mode = str(op.get("alpha_mode", "OPAQUE")).upper()
    if alpha_mode not in ("OPAQUE", "MASK", "BLEND"):
        raise MaterialGraphError(f"Invalid alpha_mode {alpha_mode!r}; expected OPAQUE|MASK|BLEND")

    raw_canonical = json.dumps(
        [
            {"id": i.node_id, "type": i.node_type, "params": i.params, "inputs": i.inputs}
            for i in insts
        ],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    ir_hash = xxhash.xxh64_hexdigest(raw_canonical)

    return CompiledMaterialIR(
        instructions=insts,
        output_node_id=out_id,
        alpha_mode=alpha_mode,
        alpha_cutoff=float(op.get("alpha_cutoff", 0.5)),
        double_sided=bool(op.get("double_sided", alpha_mode == "MASK")),
        normal_strength=float(op.get("normal_strength", 2.4)),
        emissive_strength=float(op.get("emissive_strength", 0.0)),
        transmission=float(op.get("transmission", 0.0)),
        ior=float(op.get("ior", 1.5)),
        ir_hash=ir_hash,
    )


# ==============================================================================
# Exact Bit-Identical Hash / Noise / Pattern Primitives (Matching wgsl_codegen!)
# ==============================================================================


def _hash3_f(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int) -> np.ndarray:
    s_term = np.uint32(((int(seed) & 0xFFFFFFFF) * 1274126177) & 0xFFFFFFFF)
    with np.errstate(over="ignore"):
        h = (
            ix.astype(np.uint32) * np.uint32(374761393)
            + iy.astype(np.uint32) * np.uint32(668265263)
            + iz.astype(np.uint32) * np.uint32(2147483647)
            + s_term
        )
        h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
        h = h ^ (h >> np.uint32(16))
    return (h.astype(np.float32) * np.float32(1.0 / 4294967296.0)).astype(np.float32)


def _vnoise3(pts: np.ndarray, scale: float, seed: int) -> np.ndarray:
    p = pts.astype(np.float32) * np.float32(scale)
    pf = np.floor(p)
    f = p - pf
    u = f * f * (np.float32(3.0) - np.float32(2.0) * f)
    ix = pf[:, 0].astype(np.int32)
    iy = pf[:, 1].astype(np.int32)
    iz = pf[:, 2].astype(np.int32)

    c000 = _hash3_f(ix, iy, iz, seed)
    c100 = _hash3_f(ix + 1, iy, iz, seed)
    c010 = _hash3_f(ix, iy + 1, iz, seed)
    c110 = _hash3_f(ix + 1, iy + 1, iz, seed)
    c001 = _hash3_f(ix, iy, iz + 1, seed)
    c101 = _hash3_f(ix + 1, iy, iz + 1, seed)
    c011 = _hash3_f(ix, iy + 1, iz + 1, seed)
    c111 = _hash3_f(ix + 1, iy + 1, iz + 1, seed)

    x00 = c000 + u[:, 0] * (c100 - c000)
    x10 = c010 + u[:, 0] * (c110 - c010)
    x01 = c001 + u[:, 0] * (c101 - c001)
    x11 = c011 + u[:, 0] * (c111 - c011)
    y0 = x00 + u[:, 1] * (x10 - x00)
    y1 = x01 + u[:, 1] * (x11 - x01)
    return (y0 + u[:, 2] * (y1 - y0)).astype(np.float32)


def _fbm3(pts: np.ndarray, scale: float, octaves: int, lac: float, gain: float, seed: int) -> np.ndarray:
    out = np.zeros(len(pts), dtype=np.float32)
    amp = np.float32(1.0)
    freq = float(scale)
    norm = np.float32(0.0)
    for i in range(max(1, min(8, int(octaves)))):
        n = _vnoise3(pts, freq, seed + i * 1013) * np.float32(2.0) - np.float32(1.0)
        out += n * amp
        norm += amp
        freq *= float(lac)
        amp *= np.float32(gain)
    return (out / max(float(norm), 1e-6)).astype(np.float32)


def _ridged3(pts: np.ndarray, scale: float, octaves: int, sharpness: float, seed: int) -> np.ndarray:
    out = np.zeros(len(pts), dtype=np.float32)
    amp = np.float32(1.0)
    freq = float(scale)
    norm = np.float32(0.0)
    for i in range(max(1, min(8, int(octaves)))):
        n = _vnoise3(pts, freq, seed + i * 1619) * np.float32(2.0) - np.float32(1.0)
        r = np.power(np.clip(np.float32(1.0) - np.abs(n), 0.0, 1.0), np.float32(sharpness))
        out += r * amp
        norm += amp
        freq *= 2.05
        amp *= np.float32(0.5)
    return np.clip(out / max(float(norm), 1e-6), 0.0, 1.0).astype(np.float32)


def _worley3(pts: np.ndarray, scale: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = pts.astype(np.float32) * np.float32(scale)
    cell = np.floor(p).astype(np.int32)
    frac = p - cell.astype(np.float32)
    n = len(pts)
    d1 = np.full(n, 1e9, dtype=np.float32)
    d2 = np.full(n, 1e9, dtype=np.float32)
    cid = np.zeros(n, dtype=np.float32)
    for oz in (-1, 0, 1):
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                cx = cell[:, 0] + ox
                cy = cell[:, 1] + oy
                cz = cell[:, 2] + oz
                jx = _hash3_f(cx, cy, cz, seed + 17)
                jy = _hash3_f(cx, cy, cz, seed + 53)
                jz = _hash3_f(cx, cy, cz, seed + 97)
                dx = np.float32(ox) + jx - frac[:, 0]
                dy = np.float32(oy) + jy - frac[:, 1]
                dz = np.float32(oz) + jz - frac[:, 2]
                dist2 = dx * dx + dy * dy + dz * dz
                c1 = dist2 < d1
                c2 = (~c1) & (dist2 < d2)
                d2 = np.where(c1, d1, np.where(c2, dist2, d2))
                d1 = np.where(c1, dist2, d1)
                cid = np.where(c1, _hash3_f(cx, cy, cz, seed + 211), cid)
    s1 = np.sqrt(np.maximum(d1, 0.0))
    s2 = np.sqrt(np.maximum(d2, 0.0))
    return (
        np.clip(s1, 0.0, 1.0).astype(np.float32),
        np.clip(s2 - s1, 0.0, 1.0).astype(np.float32),
        cid.astype(np.float32),
    )


def _eval_leaf_cluster_card_cpu(
    uv: np.ndarray,
    leaf_count: int = 9,
    serration: float = 0.08,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Procedural botanical twig with ovate/serrated leaves in UV [0, 1]^2.

    Returns (alpha, vein_height, leaf_tint, stem_mask) all float32 (N,) in [0, 1].
    Matches `eval_leaf_cluster_card` in `wgsl_codegen.py` identically!
    """
    u = uv[:, 0].astype(np.float32)
    v = uv[:, 1].astype(np.float32)
    n = len(u)

    # Gently curved central woody petiole / twig running v in [0.03, 0.88]
    stem_x = np.float32(0.5) + np.sin(v * np.float32(4.2) + np.float32(seed % 17) * np.float32(0.2)) * np.float32(0.035)
    stem_w = np.float32(0.022) * (np.float32(1.0) - v * np.float32(0.65))
    stem_dist = np.abs(u - stem_x)
    stem_mask = ((stem_dist < stem_w) & (v >= 0.02) & (v <= 0.88)).astype(np.float32)

    alpha = stem_mask.copy()
    vein = stem_mask * np.float32(0.85)
    tint = np.full(n, 0.5, dtype=np.float32)

    # Deterministic arrangement of pairs of lateral leaves + 1 terminal leaf
    k = max(3, min(15, int(leaf_count)))
    # Fixed deterministic leaf specs (attach_v, side, angle_rad, length, width, shade)
    specs: list[tuple[float, float, float, float, float]] = []
    n_pairs = (k - 1) // 2
    for i in range(n_pairs):
        t = (i + 0.5) / float(max(1, n_pairs))
        av = 0.14 + t * 0.64
        size_env = 0.72 + 0.35 * math.sin(t * math.pi)
        ang_base = 0.88 - 0.36 * t
        for side in (-1.0, 1.0):
            # Subtle per-leaf variation
            h = ((i * 73 + (1 if side > 0 else 2) * 19 + seed * 31) & 255) / 255.0
            av_j = av + (h - 0.5) * 0.04
            ang = side * (ang_base + (h - 0.5) * 0.16)
            llen = (0.29 * size_env) * (0.9 + h * 0.22)
            lwid = llen * 0.56
            specs.append((av_j, ang, llen, lwid, h))
    # Terminal top leaf
    specs.append((0.74, 0.0, 0.24, 0.14, 0.65))

    ser = np.float32(serration)
    for av, ang, llen, lwid, shade in specs:
        sx0 = 0.5 + math.sin(av * 4.2 + (seed % 17) * 0.2) * 0.035
        dx = u - np.float32(sx0)
        dy = v - np.float32(av)
        ca = np.float32(math.cos(-ang))
        sa = np.float32(math.sin(-ang))
        # Rotate into leaf-local frame: ly along leaf length [0, llen], lx across [-lwid, lwid]
        lx = dx * ca - dy * sa
        ly = dx * sa + dy * ca
        lt = ly / np.float32(max(llen, 1e-4))
        # Ovate leaf profile: rounded base, tapered tip, optional serrated teeth!
        profile = np.sin(np.clip(lt, 0.0, 1.0) * np.float32(math.pi)) * np.power(
            np.clip(np.float32(1.0) - lt * np.float32(0.28), 0.1, 1.0), np.float32(0.7)
        )
        teeth = np.float32(1.0) + ser * np.sin(lt * np.float32(28.0))
        half_w = np.float32(lwid * 0.5) * profile * teeth
        in_leaf = (lt >= 0.0) & (lt <= 1.0) & (np.abs(lx) <= half_w)

        # Midrib + diagonal lateral veins
        midrib = np.exp(-np.square(lx / np.float32(max(lwid * 0.04, 1e-4)))) * np.clip(1.0 - lt * 0.7, 0.0, 1.0)
        lat_v = np.power(np.clip(np.sin((lt * np.float32(16.0) - np.abs(lx) * np.float32(32.0)) * np.float32(math.pi)) * 0.5 + 0.5, 0.0, 1.0), np.float32(6.0))
        edge_soft = np.clip((half_w - np.abs(lx)) / np.float32(max(lwid * 0.08, 1e-4)), 0.0, 1.0)
        leaf_h = np.clip(np.float32(0.35) + midrib * np.float32(0.45) + lat_v * np.float32(0.18) * edge_soft, 0.0, 1.0)

        alpha = np.where(in_leaf, np.maximum(alpha, np.float32(1.0)), alpha)
        vein = np.where(in_leaf, np.maximum(vein, leaf_h), vein)
        tint = np.where(in_leaf, np.float32(0.25 + shade * 0.55 + lt * 0.2), tint)

    return alpha.astype(np.float32), vein.astype(np.float32), np.clip(tint, 0.0, 1.0).astype(np.float32), stem_mask.astype(np.float32)


def _to_scalar(val: np.ndarray) -> np.ndarray:
    if val.ndim == 1:
        return val.astype(np.float32, copy=False)
    if val.shape[1] == 2:
        return val[:, 0].astype(np.float32, copy=False)
    return (val[:, 0] * 0.2126 + val[:, 1] * 0.7152 + val[:, 2] * 0.0722).astype(np.float32)


def _to_vec3(val: np.ndarray) -> np.ndarray:
    if val.ndim == 2 and val.shape[1] == 3:
        return val.astype(np.float32, copy=False)
    if val.ndim == 2 and val.shape[1] == 2:
        return np.column_stack([val[:, 0], val[:, 1], np.zeros(len(val), dtype=np.float32)]).astype(np.float32)
    return np.repeat(val[:, None], 3, axis=1).astype(np.float32)


def _to_vec2(val: np.ndarray) -> np.ndarray:
    if val.ndim == 2 and val.shape[1] == 2:
        return val.astype(np.float32, copy=False)
    if val.ndim == 2 and val.shape[1] >= 2:
        return val[:, :2].astype(np.float32, copy=False)
    return np.repeat(val[:, None], 2, axis=1).astype(np.float32)


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    h = np.zeros_like(cmax)
    nz = delta > 1e-6
    rm = nz & (cmax == r)
    gm = nz & (~rm) & (cmax == g)
    bm = nz & (~rm) & (~gm)
    h[rm] = (((g[rm] - b[rm]) / delta[rm]) % 6.0) / 6.0
    h[gm] = (((b[gm] - r[gm]) / delta[gm]) + 2.0) / 6.0
    h[bm] = (((r[bm] - g[bm]) / delta[bm]) + 4.0) / 6.0
    s = np.where(cmax > 1e-6, delta / np.where(cmax > 1e-6, cmax, 1.0), 0.0)
    return np.stack([h, s, cmax], axis=1).astype(np.float32)


def _hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    h = (hsv[:, 0] % 1.0) * 6.0
    s = np.clip(hsv[:, 1], 0.0, 1.0)
    v = np.clip(hsv[:, 2], 0.0, 1.0)
    c = v * s
    x = c * (1.0 - np.abs((h % 2.0) - 1.0))
    m = v - c
    i = np.floor(h).astype(np.int32) % 6
    r = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [c, x, 0, 0, x, c]) + m
    g = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [x, c, c, x, 0, 0]) + m
    b = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [0, 0, x, c, c, x]) + m
    return np.clip(np.stack([r, g, b], axis=1), 0.0, 1.0).astype(np.float32)


@dataclass
class MaterialEvalResult:
    base_color: np.ndarray  # float32 (N, 3) sRGB [0, 1]
    alpha: np.ndarray  # float32 (N,) [0, 1]
    roughness: np.ndarray  # float32 (N,) [0, 1]
    metallic: np.ndarray  # float32 (N,) [0, 1]
    height: np.ndarray  # float32 (N,) [0, 1]
    emissive: np.ndarray  # float32 (N, 3) sRGB [0, 1]
    backend_used: str = "cpu"


def evaluate_material_graph_cpu(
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
    """Execute a CompiledMaterialIR on CPU over N texels with exact parity to WGSL ShaderGen."""
    n = int(world_pos.shape[0])
    if n == 0:
        return MaterialEvalResult(
            base_color=np.zeros((0, 3), dtype=np.float32),
            alpha=np.ones(0, dtype=np.float32),
            roughness=np.full(0, 0.7, dtype=np.float32),
            metallic=np.zeros(0, dtype=np.float32),
            height=np.full(0, 0.5, dtype=np.float32),
            emissive=np.zeros((0, 3), dtype=np.float32),
            backend_used="cpu",
        )

    flow = flow_map.astype(np.float32) if flow_map is not None else np.zeros(n, dtype=np.float32)
    regs: dict[tuple[str, str], np.ndarray] = {}

    def get_in(inst: SSAInstruction, sock: str, default_val: np.ndarray) -> np.ndarray:
        if sock in inst.inputs:
            return regs[inst.inputs[sock]]
        return default_val

    out_base = np.full((n, 3), 0.5, dtype=np.float32)
    out_alpha = np.ones(n, dtype=np.float32)
    out_rough = np.full(n, 0.65, dtype=np.float32)
    out_metal = np.zeros(n, dtype=np.float32)
    out_height = np.full(n, 0.5, dtype=np.float32)
    out_emissive = np.zeros((n, 3), dtype=np.float32)

    for inst in ir.instructions:
        nid = inst.node_id
        nt = inst.node_type
        p = inst.params

        if nt == "input.world_pos":
            regs[(nid, "vec3")] = world_pos.astype(np.float32)
        elif nt == "input.uv":
            regs[(nid, "vec2")] = uv.astype(np.float32)
            regs[(nid, "vec3")] = _to_vec3(uv)
        elif nt == "input.world_normal":
            regs[(nid, "vec3")] = world_normal.astype(np.float32)
        elif nt == "input.slope":
            regs[(nid, "scalar")] = slope.astype(np.float32)
        elif nt == "input.height":
            regs[(nid, "scalar")] = height.astype(np.float32)
        elif nt == "input.curvature":
            regs[(nid, "scalar")] = curvature.astype(np.float32)
        elif nt == "input.geo_ao":
            regs[(nid, "scalar")] = geo_ao.astype(np.float32)
        elif nt == "input.part_seed":
            regs[(nid, "scalar")] = part_seed.astype(np.float32)
        elif nt == "input.flow_map":
            regs[(nid, "scalar")] = flow
        elif nt == "const.scalar":
            regs[(nid, "scalar")] = np.full(n, float(p.get("value", 0.0)), dtype=np.float32)
        elif nt == "const.color":
            col = srgb_hex_or_rgb(p.get("color", "#808080"))
            arr = np.broadcast_to(col[None, :], (n, 3)).astype(np.float32).copy()
            regs[(nid, "rgb")] = arr
            regs[(nid, "vec3")] = arr
        elif nt == "const.vec3":
            v = np.asarray(p.get("value", [0.0, 0.0, 0.0]), dtype=np.float32)
            regs[(nid, "vec3")] = np.broadcast_to(v[None, :], (n, 3)).astype(np.float32).copy()
        elif nt == "vec.split":
            v = _to_vec3(get_in(inst, "vec", world_pos))
            regs[(nid, "x")] = v[:, 0]
            regs[(nid, "y")] = v[:, 1]
            regs[(nid, "z")] = v[:, 2]
        elif nt == "vec.combine":
            vx = _to_scalar(get_in(inst, "x", np.full(n, float(p.get("x", 0.0)), dtype=np.float32)))
            vy = _to_scalar(get_in(inst, "y", np.full(n, float(p.get("y", 0.0)), dtype=np.float32)))
            vz = _to_scalar(get_in(inst, "z", np.full(n, float(p.get("z", 0.0)), dtype=np.float32)))
            regs[(nid, "vec3")] = np.stack([vx, vy, vz], axis=1).astype(np.float32)
        elif nt == "vec.scale_offset":
            c = _to_vec3(get_in(inst, "coord", world_pos))
            sc = np.asarray(p.get("scale", [1.0, 1.0, 1.0]), dtype=np.float32)
            of = np.asarray(p.get("offset", [0.0, 0.0, 0.0]), dtype=np.float32)
            regs[(nid, "vec3")] = (c * sc[None, :] + of[None, :]).astype(np.float32)
        elif nt == "vec.domain_warp":
            c = _to_vec3(get_in(inst, "coord", world_pos))
            sc = float(p.get("scale", 2.0))
            st = float(p.get("strength", 0.25))
            oc = int(p.get("octaves", 3))
            so = int(p.get("seed_offset", 0))
            wx = _fbm3(c, sc, oc, 2.03, 0.5, seed + so + 11)
            wy = _fbm3(c, sc, oc, 2.03, 0.5, seed + so + 37)
            wz = _fbm3(c, sc, oc, 2.03, 0.5, seed + so + 73)
            regs[(nid, "vec3")] = (c + np.stack([wx, wy, wz], axis=1) * np.float32(st)).astype(np.float32)
        elif nt == "noise.value":
            c = _to_vec3(get_in(inst, "coord", world_pos))
            regs[(nid, "scalar")] = _vnoise3(c, float(p.get("scale", 2.0)), seed + int(p.get("seed_offset", 0)))
        elif nt == "noise.fbm":
            c = _to_vec3(get_in(inst, "coord", world_pos))
            val = _fbm3(
                c,
                float(p.get("scale", 3.0)),
                int(p.get("octaves", 4)),
                float(p.get("lacunarity", 2.03)),
                float(p.get("gain", 0.5)),
                seed + int(p.get("seed_offset", 0)),
            )
            if bool(p.get("normalize01", False)):
                val = np.clip(val * 0.5 + 0.5, 0.0, 1.0)
            regs[(nid, "scalar")] = val.astype(np.float32)
        elif nt == "noise.ridged":
            c = _to_vec3(get_in(inst, "coord", world_pos))
            regs[(nid, "scalar")] = _ridged3(
                c,
                float(p.get("scale", 3.0)),
                int(p.get("octaves", 4)),
                float(p.get("sharpness", 1.8)),
                seed + int(p.get("seed_offset", 0)),
            )
        elif nt == "noise.worley":
            c = _to_vec3(get_in(inst, "coord", world_pos))
            f1, ed, cid = _worley3(c, float(p.get("scale", 4.0)), seed + int(p.get("seed_offset", 0)))
            regs[(nid, "scalar")] = f1
            regs[(nid, "edge")] = ed
            regs[(nid, "cell")] = cid
        elif nt == "pattern.wood_grain":
            cspace = str(p.get("coord_space", "uv")).lower()
            sc = float(p.get("scale", 1.0))
            ring_f = float(p.get("ring_freq", 14.0))
            warp = float(p.get("warp", 0.75))
            so = int(p.get("seed_offset", 0))
            c3 = _to_vec3(get_in(inst, "coord", world_pos))
            n_w = _fbm3(c3, 3.8 * sc, 4, 2.03, 0.5, seed + so)
            if cspace == "uv":
                uv_in = _to_vec2(get_in(inst, "uv", uv))
                across = uv_in[:, 0] * np.float32(ring_f * sc)
                along = uv_in[:, 1] * np.float32(3.2 * sc)
            elif cspace == "world_x":
                across = (c3[:, 1] + c3[:, 2] * 0.4) * np.float32(ring_f * sc)
                along = c3[:, 0] * np.float32(3.2 * sc)
            elif cspace == "world_z":
                across = (c3[:, 0] + c3[:, 1] * 0.4) * np.float32(ring_f * sc)
                along = c3[:, 2] * np.float32(3.2 * sc)
            else:  # world_y (default timber planks / vertical trunk)
                across = (c3[:, 0] * 0.75 + c3[:, 2] * 0.75) * np.float32(ring_f * sc)
                along = c3[:, 1] * np.float32(3.2 * sc)
            rings = np.clip(np.sin((across + n_w * np.float32(warp) + np.sin(along) * np.float32(0.25)) * np.float32(math.pi)) * 0.5 + 0.5, 0.0, 1.0)
            fibers = np.clip(np.sin((across * np.float32(3.6) + n_w * np.float32(1.1)) * np.float32(math.pi)) * 0.5 + 0.5, 0.0, 1.0)
            regs[(nid, "scalar")] = np.clip(np.power(rings, np.float32(0.7)) * 0.65 + fibers * 0.35, 0.0, 1.0).astype(np.float32)
        elif nt == "pattern.bark_furrows":
            uv_in = _to_vec2(get_in(inst, "uv", uv))
            c3 = _to_vec3(get_in(inst, "coord", world_pos))
            su = float(p.get("scale_u", 18.0))
            sv = float(p.get("scale_v", 3.5))
            so = int(p.get("seed_offset", 0))
            # Longitudinal bark ridges stretched strongly along UV V (trunk/branch arc length!)
            bark_coord = np.stack([uv_in[:, 0] * np.float32(su), uv_in[:, 1] * np.float32(sv), c3[:, 0] * np.float32(0.35)], axis=1)
            warp_n = _fbm3(bark_coord, 1.4, 3, 2.0, 0.5, seed + so + 19)
            warped = bark_coord.copy()
            warped[:, 0] += warp_n * np.float32(1.15)
            ridges = _ridged3(warped, 1.6, 4, 2.1, seed + so + 43)
            f1, ed, _ = _worley3(warped, 1.9, seed + so + 89)
            # Deep vertical fissures + rough bark plates
            furrow = np.clip(ridges * 0.58 + np.clip(ed * 2.2, 0.0, 1.0) * 0.42, 0.0, 1.0)
            regs[(nid, "scalar")] = furrow.astype(np.float32)
        elif nt == "pattern.leaf_cluster_card":
            uv_in = _to_vec2(get_in(inst, "uv", uv))
            al, vn, tn, sm = _eval_leaf_cluster_card_cpu(
                uv_in,
                leaf_count=int(p.get("leaf_count", 9)),
                serration=float(p.get("serration", 0.08)),
                seed=seed + int(p.get("seed_offset", 0)),
            )
            regs[(nid, "alpha")] = al
            regs[(nid, "vein")] = vn
            regs[(nid, "tint")] = tn
            regs[(nid, "stem")] = sm
        elif nt == "pattern.brick":
            c3 = _to_vec3(get_in(inst, "coord", world_pos))
            sx = float(p.get("scale_x", 4.0))
            sy = float(p.get("scale_y", 8.0))
            mw = float(p.get("mortar_width", 0.06))
            ro = float(p.get("row_offset", 0.5))
            bx = (c3[:, 0] + c3[:, 2]) * np.float32(sx)
            by = c3[:, 1] * np.float32(sy)
            row = np.floor(by).astype(np.int32)
            bx_s = bx + (np.mod(row, 2).astype(np.float32) * np.float32(ro))
            col = np.floor(bx_s).astype(np.int32)
            fx = bx_s - col.astype(np.float32)
            fy = by - row.astype(np.float32)
            in_x = (fx > mw * 0.5) & (fx < 1.0 - mw * 0.5)
            in_y = (fy > mw) & (fy < 1.0 - mw)
            regs[(nid, "brick")] = (in_x & in_y).astype(np.float32)
            regs[(nid, "cell")] = _hash3_f(col, row, np.zeros_like(row), seed + int(p.get("seed_offset", 0)))
        elif nt == "pattern.weave":
            c3 = _to_vec3(get_in(inst, "coord", world_pos))
            sc = float(p.get("scale", 90.0))
            wx = np.sin((c3[:, 0] + c3[:, 2]) * np.float32(sc)) * 0.5 + 0.5
            wy = np.sin((c3[:, 1] + c3[:, 2] * 0.7) * np.float32(sc)) * 0.5 + 0.5
            regs[(nid, "scalar")] = np.clip((wx + wy) * 0.5, 0.0, 1.0).astype(np.float32)
        elif nt == "pattern.checker":
            c3 = _to_vec3(get_in(inst, "coord", world_pos))
            sc = float(p.get("scale", 4.0))
            ix = np.floor(c3[:, 0] * sc).astype(np.int32)
            iy = np.floor(c3[:, 1] * sc).astype(np.int32)
            iz = np.floor(c3[:, 2] * sc).astype(np.int32)
            regs[(nid, "scalar")] = np.mod(ix + iy + iz, 2).astype(np.float32)
        elif nt == "pattern.stripes":
            c3 = _to_vec3(get_in(inst, "coord", world_pos))
            ax = {"x": 0, "y": 1, "z": 2}.get(str(p.get("axis", "y")).lower(), 1)
            sc = float(p.get("scale", 10.0))
            regs[(nid, "scalar")] = (np.sin(c3[:, ax] * np.float32(sc * math.pi)) * 0.5 + 0.5).astype(np.float32)
        elif nt == "math.op":
            op = str(p.get("op", "add")).lower()
            va = _to_scalar(get_in(inst, "a", np.full(n, float(p.get("a", 0.0)), dtype=np.float32)))
            vb = _to_scalar(get_in(inst, "b", np.full(n, float(p.get("b", 0.0)), dtype=np.float32)))
            if op == "add":
                r = va + vb
            elif op == "sub":
                r = va - vb
            elif op == "mul":
                r = va * vb
            elif op == "div":
                r = va / np.where(np.abs(vb) > 1e-6, vb, np.float32(1.0))
            elif op == "pow":
                r = np.power(np.maximum(va, np.float32(0.0)), vb)
            elif op == "abs":
                r = np.abs(va)
            elif op == "sin":
                r = np.sin(va)
            elif op == "cos":
                r = np.cos(va)
            elif op == "min":
                r = np.minimum(va, vb)
            elif op == "max":
                r = np.maximum(va, vb)
            elif op == "clamp":
                r = np.clip(va, float(p.get("lo", 0.0)), float(p.get("hi", 1.0)))
            elif op == "invert":
                r = np.float32(1.0) - va
            elif op == "sqrt":
                r = np.sqrt(np.maximum(va, np.float32(0.0)))
            else:
                raise MaterialGraphError(f"Unknown math.op {op!r} on node {nid!r}")
            regs[(nid, "scalar")] = r.astype(np.float32)
        elif nt == "math.smoothstep":
            x = _to_scalar(get_in(inst, "x", np.zeros(n, dtype=np.float32)))
            e0 = float(p.get("edge0", 0.0))
            e1 = float(p.get("edge1", 1.0))
            span = e1 - e0
            t = np.clip((x - np.float32(e0)) / np.float32(span if abs(span) > 1e-8 else 1.0), 0.0, 1.0)
            regs[(nid, "scalar")] = (t * t * (np.float32(3.0) - np.float32(2.0) * t)).astype(np.float32)
        elif nt == "math.map_range":
            x = _to_scalar(get_in(inst, "x", np.zeros(n, dtype=np.float32)))
            f0, f1 = float(p.get("from_min", 0.0)), float(p.get("from_max", 1.0))
            t0, t1 = float(p.get("to_min", 0.0)), float(p.get("to_max", 1.0))
            span = f1 - f0
            t = (x - np.float32(f0)) / np.float32(span if abs(span) > 1e-8 else 1.0)
            if bool(p.get("clamp", True)):
                t = np.clip(t, 0.0, 1.0)
            regs[(nid, "scalar")] = (np.float32(t0) + t * np.float32(t1 - t0)).astype(np.float32)
        elif nt == "color.mix":
            def_a = np.broadcast_to(srgb_hex_or_rgb(p.get("a", "#000000"))[None, :], (n, 3))
            def_b = np.broadcast_to(srgb_hex_or_rgb(p.get("b", "#ffffff"))[None, :], (n, 3))
            va = _to_vec3(get_in(inst, "a", def_a))
            vb = _to_vec3(get_in(inst, "b", def_b))
            vt = np.clip(_to_scalar(get_in(inst, "t", np.full(n, float(p.get("t", 0.5)), dtype=np.float32))), 0.0, 1.0)
            res_c = (va * (np.float32(1.0) - vt[:, None]) + vb * vt[:, None]).astype(np.float32)
            regs[(nid, "rgb")] = res_c
            regs[(nid, "vec3")] = res_c
        elif nt == "color.ramp":
            vt = np.clip(_to_scalar(get_in(inst, "t", np.zeros(n, dtype=np.float32))), 0.0, 1.0)
            stops = sorted(p.get("stops", [[0.0, "#000000"], [1.0, "#ffffff"]]), key=lambda s: float(s[0]))
            xs = np.array([float(s[0]) for s in stops], dtype=np.float32)
            cols = np.stack([srgb_hex_or_rgb(s[1]) for s in stops], axis=0)
            res_c = np.stack(
                [np.interp(vt, xs, cols[:, c]) for c in range(3)],
                axis=1,
            ).astype(np.float32)
            regs[(nid, "rgb")] = res_c
            regs[(nid, "vec3")] = res_c
        elif nt == "color.hsv_shift":
            vc = _to_vec3(get_in(inst, "color", np.broadcast_to(srgb_hex_or_rgb(p.get("color", "#808080"))[None, :], (n, 3))))
            hs = _to_scalar(get_in(inst, "hue", np.full(n, float(p.get("hue_shift", 0.0)), dtype=np.float32)))
            hsv = _rgb_to_hsv(vc)
            hsv[:, 0] = (hsv[:, 0] + hs) % 1.0
            hsv[:, 1] = np.clip(hsv[:, 1] * float(p.get("sat_scale", 1.0)), 0.0, 1.0)
            hsv[:, 2] = np.clip(hsv[:, 2] * float(p.get("val_scale", 1.0)), 0.0, 1.0)
            regs[(nid, "rgb")] = _hsv_to_rgb(hsv)
        elif nt == "output.principled":
            def_bc = np.broadcast_to(srgb_hex_or_rgb(p.get("base_color", "#808080"))[None, :], (n, 3))
            def_em = np.broadcast_to(srgb_hex_or_rgb(p.get("emissive_color", "#000000"))[None, :], (n, 3))
            out_base = np.clip(_to_vec3(get_in(inst, "base_color", def_bc)), 0.0, 1.0)
            out_alpha = np.clip(_to_scalar(get_in(inst, "alpha", np.full(n, float(p.get("alpha", 1.0)), dtype=np.float32))), 0.0, 1.0)
            out_rough = np.clip(_to_scalar(get_in(inst, "roughness", np.full(n, float(p.get("roughness", 0.65)), dtype=np.float32))), 0.04, 1.0)
            out_metal = np.clip(_to_scalar(get_in(inst, "metallic", np.full(n, float(p.get("metallic", 0.0)), dtype=np.float32))), 0.0, 1.0)
            out_height = np.clip(_to_scalar(get_in(inst, "height", np.full(n, float(p.get("height", 0.5)), dtype=np.float32))), 0.0, 1.0)
            out_emissive = np.clip(_to_vec3(get_in(inst, "emissive_color", def_em)), 0.0, 1.0)

    return MaterialEvalResult(
        base_color=out_base,
        alpha=out_alpha,
        roughness=out_rough,
        metallic=out_metal,
        height=out_height,
        emissive=out_emissive,
        backend_used="cpu",
    )
