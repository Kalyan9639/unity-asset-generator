"""8 starter parametric catalog props compiling cleanly into explicit AssetGraph JSON.

Catalog: crate, barrel, table, chair, chest, bookshelf, door, rock.
Because every builder emits a pure AssetGraph JSON DAG, `--spec` and `--dump-graph`
followed by `--graph` always produce byte-identical geometry hashes!
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from assetforge.core.graph import AssetGraph, EdgeSpec, MaterialOverride, NodeSpec
from assetforge.core.registry import CatalogDef, registry
from assetforge.core.rng import PCG32
from assetforge.core.types import ColliderMode, UVMode


def _add_part(
    nodes: list[NodeSpec],
    edges: list[EdgeSpec],
    out_id: str,
    pid: str,
    mesh_node_id: str,
    mesh_type: str,
    mesh_params: dict[str, Any],
    *,
    name: str,
    material: str,
    role: str = "body",
    translate: list[float] | None = None,
    rotate_deg: list[float] | None = None,
    smooth_angle_deg: float = 40.0,
) -> None:
    nodes.append(NodeSpec(id=mesh_node_id, type=mesh_type, params=mesh_params))
    p_params: dict[str, Any] = {
        "name": name,
        "material": material,
        "role": role,
        "smooth_angle_deg": smooth_angle_deg,
    }
    if translate:
        p_params["translate"] = [round(float(x), 5) for x in translate]
    if rotate_deg:
        p_params["rotate_deg"] = [round(float(x), 4) for x in rotate_deg]
    nodes.append(NodeSpec(id=pid, type="scene.part", params=p_params))
    edges.append(EdgeSpec(**{"from": f"{mesh_node_id}:mesh", "to": f"{pid}:mesh"}))
    edges.append(EdgeSpec(**{"from": f"{pid}:part", "to": f"{out_id}:parts"}))


def _mat_map(slot_map: dict[str, str]) -> dict[str, MaterialOverride]:
    return {slot: MaterialOverride(preset=preset) for slot, preset in slot_map.items()}


# ==============================================================================
# 1. CRATE
# ==============================================================================
class CrateSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prop: Literal["crate"] = "crate"
    name: str = "wooden_crate"
    width_m: float = Field(0.8, ge=0.25, le=2.5)
    height_m: float = Field(0.75, ge=0.25, le=2.5)
    depth_m: float = Field(0.8, ge=0.25, le=2.5)
    plank_count: int | None = Field(None, ge=2, le=10)
    frame_style: Literal["corner_posts", "full_frame"] = "full_frame"
    lid: Literal["closed", "none"] = "closed"
    body_material: str = "aged_wood"
    band_material: str = "rusted_metal"
    texture_size: int = 1024
    collider: ColliderMode = ColliderMode.BOX
    seed: int = 42


def compile_crate(spec: CrateSpec) -> AssetGraph:
    w, h, d = spec.width_m, spec.height_m, spec.depth_m
    pt = min(0.032, min(w, h, d) * 0.065)
    pc = spec.plank_count if spec.plank_count is not None else max(3, min(7, int(round(h / 0.145))))
    post = min(0.068, min(w, d) * 0.11)
    rng = PCG32.from_key(spec.seed, "crate")

    nodes: list[NodeSpec] = []
    edges: list[EdgeSpec] = []
    out_id = "out"

    # Floor slab slightly recessed inside posts
    _add_part(nodes, edges, out_id, "p_floor", "m_floor", "prim.beveled_box",
              {"size": [w - 2 * pt, pt * 1.1, d - 2 * pt], "bevel": 0.003, "segments": 1},
              name="crate_floor", material="body", role="floor", translate=[0.0, pt * 0.55, 0.0])

    # 4 vertical plank walls
    plank_h = (h - 0.015 * (pc - 1)) / pc
    # Front/back walls (along X, facing ±Z)
    for side, sz in (("front", d * 0.5 - pt * 0.5), ("back", -(d * 0.5 - pt * 0.5))):
        for i in range(pc):
            y = (i + 0.5) * plank_h + i * 0.015
            _add_part(nodes, edges, out_id, f"p_{side}_{i}", f"m_{side}_{i}", "part.plank",
                      {"length": w - 0.01, "height": plank_h, "thickness": pt, "bevel": 0.004, "jitter_amp": 0.0025},
                      name=f"plank_{side}_{i}", material="body", role="wall", translate=[0.0, y, sz])
    # Left/right walls (along Z, facing ±X)
    for side, sx in (("right", w * 0.5 - pt * 0.5), ("left", -(w * 0.5 - pt * 0.5))):
        for i in range(pc):
            y = (i + 0.5) * plank_h + i * 0.015
            _add_part(nodes, edges, out_id, f"p_{side}_{i}", f"m_{side}_{i}", "part.plank",
                      {"length": d - 2 * pt, "height": plank_h, "thickness": pt, "bevel": 0.004, "jitter_amp": 0.0025},
                      name=f"plank_{side}_{i}", material="body", role="wall", translate=[sx, y, 0.0], rotate_deg=[0.0, 90.0, 0.0])

    # Corner posts
    px_off = w * 0.5 - post * 0.35
    pz_off = d * 0.5 - post * 0.35
    for ci, (sx, sz) in enumerate([(-px_off, pz_off), (px_off, pz_off), (px_off, -pz_off), (-px_off, -pz_off)]):
        _add_part(nodes, edges, out_id, f"p_post_{ci}", f"m_post_{ci}", "prim.beveled_box",
                  {"size": [post, h + 0.006, post], "bevel": 0.006, "segments": 1, "base_at_zero": True},
                  name=f"corner_post_{ci}", material="body", role="frame", translate=[sx, 0.0, sz])

    # Full-frame rails + diagonal braces on front & back
    if spec.frame_style == "full_frame":
        for fi, (sz, rot) in enumerate([(d * 0.5 + 0.012, 0.0), (-(d * 0.5 + 0.012), 0.0)]):
            for ri, ry in enumerate([post * 0.5, h - post * 0.5]):
                _add_part(nodes, edges, out_id, f"p_rail_{fi}_{ri}", f"m_rail_{fi}_{ri}", "prim.beveled_box",
                          {"size": [w + 0.018, post * 0.9, pt * 0.9], "bevel": 0.005, "segments": 1},
                          name=f"rail_{fi}_{ri}", material="body", role="frame", translate=[0.0, ry, sz], rotate_deg=[0.0, rot, 0.0])
            # Diagonal brace tucked neatly inside the frame corner rails
            _add_part(nodes, edges, out_id, f"p_diag_{fi}", f"m_diag_{fi}", "dist.beam_between",
                      {"p0": [-(w * 0.5 - post * 1.15), post * 0.95, sz], "p1": [w * 0.5 - post * 1.15, h - post * 0.95, sz], "thickness": pt * 0.85, "bevel": 0.004},
                      name=f"diag_brace_{fi}", material="body", role="brace")

    # Closed lid planks
    if spec.lid == "closed":
        lid_pc = max(3, min(6, int(round(d / 0.16))))
        lid_w = (d - 0.012 * (lid_pc - 1)) / lid_pc
        for li in range(lid_pc):
            z = -d * 0.5 + (li + 0.5) * lid_w + li * 0.012
            _add_part(nodes, edges, out_id, f"p_lid_{li}", f"m_lid_{li}", "part.plank",
                      {"length": w + 0.014, "height": lid_w, "thickness": pt * 1.1, "bevel": 0.004, "jitter_amp": 0.002},
                      name=f"lid_plank_{li}", material="body", role="lid", translate=[0.0, h + pt * 0.5, z], rotate_deg=[90.0, 0.0, 0.0])

    # Rusted metal corner bands + bolts
    bw = min(0.055, h * 0.09)
    bt = 0.009
    for bi, by in enumerate([h * 0.16, h * 0.84]):
        # Wrap bands front/back/left/right
        for s_name, sz in (("fb", d * 0.5 + 0.022), ("bb", -(d * 0.5 + 0.022))):
            _add_part(nodes, edges, out_id, f"p_band_{s_name}_{bi}", f"m_band_{s_name}_{bi}", "part.band",
                      {"length": w + 0.056, "width": bw, "thickness": bt},
                      name=f"iron_band_{s_name}_{bi}", material="bands", role="hardware", translate=[0.0, by, sz])
        for s_name, sx in (("rb", w * 0.5 + 0.022), ("lb", -(w * 0.5 + 0.022))):
            _add_part(nodes, edges, out_id, f"p_band_{s_name}_{bi}", f"m_band_{s_name}_{bi}", "part.band",
                      {"length": d + 0.056, "width": bw, "thickness": bt},
                      name=f"iron_band_{s_name}_{bi}", material="bands", role="hardware", translate=[sx, by, 0.0], rotate_deg=[0.0, 90.0, 0.0])
        # Corner rivets on front/back
        for ri, sx in enumerate([-(w * 0.5 - post * 0.5), w * 0.5 - post * 0.5]):
            _add_part(nodes, edges, out_id, f"p_bolt_{bi}_{ri}", f"m_bolt_{bi}_{ri}", "part.bolt",
                      {"radius": 0.011, "height": 0.010, "sides": 6},
                      name=f"bolt_{bi}_{ri}", material="bands", role="hardware",
                      translate=[sx, by, d * 0.5 + 0.026], rotate_deg=[90.0, 0.0, 0.0])

    nodes.append(NodeSpec(id=out_id, type="scene.output", params={"name": spec.name, "collider": spec.collider.value}))
    return AssetGraph(
        name=spec.name,
        seed=spec.seed,
        texture_size=spec.texture_size,
        collider=spec.collider,
        nodes=nodes,
        edges=edges,
        materials=_mat_map({"body": spec.body_material, "bands": spec.band_material}),
        metadata={"catalog_prop": "crate", "spec": spec.model_dump(mode="json")},
    )


# ==============================================================================
# 2. BARREL
# ==============================================================================
class BarrelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prop: Literal["barrel"] = "barrel"
    name: str = "wooden_barrel"
    height_m: float = Field(0.92, ge=0.4, le=2.2)
    top_radius_m: float = Field(0.27, ge=0.14, le=0.8)
    belly_radius_m: float = Field(0.34, ge=0.16, le=0.95)
    hoop_count: int = Field(4, ge=2, le=6)
    body_material: str = "aged_wood"
    hoop_material: str = "rusted_metal"
    texture_size: int = 1024
    collider: ColliderMode = ColliderMode.CONVEX_HULL
    seed: int = 42


def compile_barrel(spec: BarrelSpec) -> AssetGraph:
    h = spec.height_m
    rt = spec.top_radius_m
    rb = max(spec.belly_radius_m, rt + 0.02)
    # Build smooth barrel outer profile with chime lip & recessed heads
    prof: list[list[float]] = [
        [rt * 0.88, 0.045],
        [rt * 0.94, 0.045],
        [rt * 0.94, 0.0],
        [rt, 0.0],
    ]
    n_arc = 9
    for i in range(1, n_arc):
        t = i / n_arc
        bulge = math.sin(t * math.pi)
        r = rt + (rb - rt) * bulge
        prof.append([round(r, 5), round(t * h, 5)])
    prof.extend([
        [rt, h],
        [rt * 0.94, h],
        [rt * 0.94, h - 0.048],
        [rt * 0.88, h - 0.048],
    ])

    nodes: list[NodeSpec] = []
    edges: list[EdgeSpec] = []
    out_id = "out"

    _add_part(nodes, edges, out_id, "p_body", "m_body", "prim.lathe",
              {"profile": prof, "segments": 28, "cap_top": True, "cap_bottom": True, "base_at_zero": True},
              name="barrel_staves", material="body", role="body", smooth_angle_deg=48.0)

    # Bung plug on top lid
    _add_part(nodes, edges, out_id, "p_bung", "m_bung", "prim.cylinder",
              {"radius": rt * 0.095, "radius_top": rt * 0.08, "height": 0.022, "segments": 12, "base_at_zero": True},
              name="barrel_bung", material="body", role="detail", translate=[rt * 0.38, h - 0.052, 0.0])

    # Metal hoops conformed to barrel belly radius at each height
    fracs = [0.09, 0.27, 0.73, 0.91] if spec.hoop_count == 4 else [0.08 + (i / max(1, spec.hoop_count - 1)) * 0.84 for i in range(spec.hoop_count)]
    for hi, t in enumerate(fracs):
        hy = t * h
        hr = rt + (rb - rt) * math.sin(t * math.pi) + 0.008
        _add_part(nodes, edges, out_id, f"p_hoop_{hi}", f"m_hoop_{hi}", "prim.torus",
                  {"major_radius": hr, "minor_radius": 0.014, "major_segments": 32, "minor_segments": 10},
                  name=f"iron_hoop_{hi}", material="hoops", role="hardware", translate=[0.0, hy, 0.0], smooth_angle_deg=65.0)

    # Stave groove ribs (subtle vertical ridges around belly give strong silhouette & AO!)
    stave_count = 16
    _add_part(nodes, edges, out_id, "p_rim_bot", "m_rim_bot", "prim.torus",
              {"major_radius": rt + 0.006, "minor_radius": 0.010, "major_segments": stave_count * 2, "minor_segments": 8},
              name="chime_rim_bottom", material="hoops", role="hardware", translate=[0.0, 0.016, 0.0], smooth_angle_deg=65.0)

    nodes.append(NodeSpec(id=out_id, type="scene.output", params={"name": spec.name, "collider": spec.collider.value}))
    return AssetGraph(
        name=spec.name,
        seed=spec.seed,
        texture_size=spec.texture_size,
        collider=spec.collider,
        nodes=nodes,
        edges=edges,
        materials=_mat_map({"body": spec.body_material, "hoops": spec.hoop_material}),
        metadata={"catalog_prop": "barrel", "spec": spec.model_dump(mode="json")},
    )


# ==============================================================================
# 3. TABLE
# ==============================================================================
class TableSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prop: Literal["table"] = "table"
    name: str = "wooden_table"
    width_m: float = Field(1.5, ge=0.6, le=3.2)
    depth_m: float = Field(0.85, ge=0.4, le=2.0)
    height_m: float = Field(0.76, ge=0.4, le=1.2)
    leg_style: Literal["straight", "tapered", "turned"] = "tapered"
    drawer_count: int = Field(2, ge=0, le=3)
    body_material: str = "clean_wood"
    hardware_material: str = "rusted_metal"
    texture_size: int = 1024
    collider: ColliderMode = ColliderMode.COMPOUND_BOXES
    seed: int = 42


def compile_table(spec: TableSpec) -> AssetGraph:
    w, d, h = spec.width_m, spec.depth_m, spec.height_m
    top_t = 0.042
    apron_h = min(0.11, h * 0.16)
    leg_w = min(0.068, min(w, d) * 0.09)
    leg_h = h - top_t

    nodes: list[NodeSpec] = []
    edges: list[EdgeSpec] = []
    out_id = "out"

    # Beveled plank tabletop
    n_planks = max(3, min(6, int(round(d / 0.18))))
    pw = (d - 0.005 * (n_planks - 1)) / n_planks
    for i in range(n_planks):
        z = -d * 0.5 + (i + 0.5) * pw + i * 0.005
        _add_part(nodes, edges, out_id, f"p_top_{i}", f"m_top_{i}", "part.plank",
                  {"length": w, "height": pw, "thickness": top_t, "bevel": 0.005, "jitter_amp": 0.0012},
                  name=f"tabletop_plank_{i}", material="body", role="top", translate=[0.0, h - top_t * 0.5, z], rotate_deg=[90.0, 0.0, 0.0])

    # 4 legs
    lx = w * 0.5 - 0.09
    lz = d * 0.5 - 0.08
    for li, (sx, sz) in enumerate([(-lx, lz), (lx, lz), (lx, -lz), (-lx, -lz)]):
        _add_part(nodes, edges, out_id, f"p_leg_{li}", f"m_leg_{li}", "part.leg",
                  {"height": leg_h, "width": leg_w, "style": spec.leg_style},
                  name=f"table_leg_{li}", material="body", role="leg", translate=[sx, 0.0, sz])

    # Apron frame rails under tabletop
    ap_y = leg_h - apron_h * 0.5
    ap_t = 0.028
    _add_part(nodes, edges, out_id, "p_ap_f", "m_ap_f", "prim.beveled_box",
              {"size": [lx * 2.0 - leg_w * 0.5, apron_h, ap_t], "bevel": 0.003, "segments": 1},
              name="apron_front", material="body", role="frame", translate=[0.0, ap_y, lz])
    _add_part(nodes, edges, out_id, "p_ap_b", "m_ap_b", "prim.beveled_box",
              {"size": [lx * 2.0 - leg_w * 0.5, apron_h, ap_t], "bevel": 0.003, "segments": 1},
              name="apron_back", material="body", role="frame", translate=[0.0, ap_y, -lz])
    _add_part(nodes, edges, out_id, "p_ap_l", "m_ap_l", "prim.beveled_box",
              {"size": [ap_t, apron_h, lz * 2.0 - leg_w * 0.5], "bevel": 0.003, "segments": 1},
              name="apron_left", material="body", role="frame", translate=[-lx, ap_y, 0.0])
    _add_part(nodes, edges, out_id, "p_ap_r", "m_ap_r", "prim.beveled_box",
              {"size": [ap_t, apron_h, lz * 2.0 - leg_w * 0.5], "bevel": 0.003, "segments": 1},
              name="apron_right", material="body", role="frame", translate=[lx, ap_y, 0.0])

    # Optional front drawers with swept curved handles
    if spec.drawer_count > 0:
        span_w = lx * 2.0 - leg_w * 1.4
        dw = (span_w - 0.02 * (spec.drawer_count - 1)) / spec.drawer_count
        for di in range(spec.drawer_count):
            dx = -span_w * 0.5 + (di + 0.5) * dw + di * 0.02
            _add_part(nodes, edges, out_id, f"p_drw_{di}", f"m_drw_{di}", "part.panel",
                      {"width": dw, "height": apron_h * 0.82, "depth": 0.026, "inset_margin": 0.018, "recess_depth": 0.006},
                      name=f"drawer_front_{di}", material="body", role="drawer", translate=[dx, ap_y, lz + ap_t * 0.5 + 0.008])
            _add_part(nodes, edges, out_id, f"p_hdl_{di}", f"m_hdl_{di}", "part.handle",
                      {"span": min(0.14, dw * 0.42), "projection": 0.036, "tube_radius": 0.007},
                      name=f"drawer_handle_{di}", material="hardware", role="hardware", translate=[dx, ap_y, lz + ap_t * 0.5 + 0.02])

    nodes.append(NodeSpec(id=out_id, type="scene.output", params={"name": spec.name, "collider": spec.collider.value}))
    return AssetGraph(
        name=spec.name,
        seed=spec.seed,
        texture_size=spec.texture_size,
        collider=spec.collider,
        nodes=nodes,
        edges=edges,
        materials=_mat_map({"body": spec.body_material, "hardware": spec.hardware_material}),
        metadata={"catalog_prop": "table", "spec": spec.model_dump(mode="json")},
    )


# ==============================================================================
# 4. CHAIR
# ==============================================================================
class ChairSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prop: Literal["chair"] = "chair"
    name: str = "wooden_chair"
    seat_width_m: float = Field(0.46, ge=0.35, le=0.75)
    seat_depth_m: float = Field(0.44, ge=0.35, le=0.7)
    seat_height_m: float = Field(0.46, ge=0.32, le=0.65)
    back_height_m: float = Field(0.48, ge=0.3, le=0.75)
    leg_style: Literal["straight", "tapered", "turned"] = "tapered"
    frame_material: str = "clean_wood"
    cushion_material: str = "fabric"
    texture_size: int = 1024
    collider: ColliderMode = ColliderMode.COMPOUND_BOXES
    seed: int = 42


def compile_chair(spec: ChairSpec) -> AssetGraph:
    sw, sd, sh, bh = spec.seat_width_m, spec.seat_depth_m, spec.seat_height_m, spec.back_height_m
    lw = 0.042
    lx = sw * 0.5 - lw * 0.85
    lz = sd * 0.5 - lw * 0.85

    nodes: list[NodeSpec] = []
    edges: list[EdgeSpec] = []
    out_id = "out"

    # Front legs
    for i, sx in enumerate([-lx, lx]):
        _add_part(nodes, edges, out_id, f"p_fleg_{i}", f"m_fleg_{i}", "part.leg",
                  {"height": sh - 0.025, "width": lw, "style": spec.leg_style},
                  name=f"front_leg_{i}", material="frame", role="leg", translate=[sx, 0.0, lz])
    # Tall back stiles continuing up into backrest
    for i, sx in enumerate([-lx, lx]):
        _add_part(nodes, edges, out_id, f"p_bleg_{i}", f"m_bleg_{i}", "prim.beveled_box",
                  {"size": [lw, sh + bh, lw], "bevel": 0.005, "segments": 1, "base_at_zero": True},
                  name=f"back_post_{i}", material="frame", role="frame", translate=[sx, 0.0, -lz])

    # Seat frame
    _add_part(nodes, edges, out_id, "p_seat_f", "m_seat_f", "prim.beveled_box",
              {"size": [sw, 0.036, sd], "bevel": 0.006, "segments": 1},
              name="seat_base", material="frame", role="frame", translate=[0.0, sh - 0.022, 0.0])

    # Subdivided cushion pad (real Catmull-Clark subdiv + gentle domed upholstery puff!)
    nodes.append(NodeSpec(id="m_cush_raw", type="prim.box", params={"size": [sw * 0.92, 0.072, sd * 0.92]}))
    nodes.append(NodeSpec(id="m_cush_sub", type="topo.subdivide", params={"levels": 2}))
    nodes.append(NodeSpec(id="m_cush_puff", type="deform.displace", params={"amount": 0.012, "field": {"type": "normal", "axis": "y"}}))
    edges.append(EdgeSpec(**{"from": "m_cush_raw:mesh", "to": "m_cush_sub:mesh"}))
    edges.append(EdgeSpec(**{"from": "m_cush_sub:mesh", "to": "m_cush_puff:mesh"}))
    nodes.append(NodeSpec(id="p_cush", type="scene.part", params={"name": "seat_cushion", "material": "cushion", "role": "cushion", "translate": [0.0, sh + 0.018, 0.01], "smooth_angle_deg": 65.0}))
    edges.append(EdgeSpec(**{"from": "m_cush_puff:mesh", "to": "p_cush:mesh"}))
    edges.append(EdgeSpec(**{"from": "p_cush:part", "to": f"{out_id}:parts"}))

    # Curved top crest rail + 2 lower slats
    nodes.append(NodeSpec(id="m_crest_raw", type="prim.beveled_box", params={"size": [sw - lw * 0.2, 0.075, 0.028], "bevel": 0.005, "segments": 1}))
    nodes.append(NodeSpec(id="m_crest_b", type="deform.bend", params={"angle_deg": -14.0, "axis": "x", "bend_dir": "z"}))
    edges.append(EdgeSpec(**{"from": "m_crest_raw:mesh", "to": "m_crest_b:mesh"}))
    nodes.append(NodeSpec(id="p_crest", type="scene.part", params={"name": "crest_rail", "material": "frame", "role": "back", "translate": [0.0, sh + bh - 0.05, -lz]}))
    edges.append(EdgeSpec(**{"from": "m_crest_b:mesh", "to": "p_crest:mesh"}))
    edges.append(EdgeSpec(**{"from": "p_crest:part", "to": f"{out_id}:parts"}))

    for si in range(3):
        sx = -sw * 0.24 + si * (sw * 0.24)
        _add_part(nodes, edges, out_id, f"p_slat_{si}", f"m_slat_{si}", "prim.beveled_box",
                  {"size": [0.048, bh * 0.72, 0.016], "bevel": 0.003, "segments": 1},
                  name=f"back_slat_{si}", material="frame", role="back", translate=[sx, sh + bh * 0.45, -lz + 0.002])

    # Cross stretchers linking legs
    for si, (p0, p1) in enumerate([
        ([-lx, sh * 0.28, -lz], [-lx, sh * 0.28, lz]),
        ([lx, sh * 0.28, -lz], [lx, sh * 0.28, lz]),
        ([-lx, sh * 0.32, 0.0], [lx, sh * 0.32, 0.0]),
    ]):
        _add_part(nodes, edges, out_id, f"p_str_{si}", f"m_str_{si}", "dist.beam_between",
                  {"p0": p0, "p1": p1, "thickness": 0.024, "bevel": 0.003},
                  name=f"stretcher_{si}", material="frame", role="brace")

    nodes.append(NodeSpec(id=out_id, type="scene.output", params={"name": spec.name, "collider": spec.collider.value}))
    return AssetGraph(
        name=spec.name,
        seed=spec.seed,
        texture_size=spec.texture_size,
        collider=spec.collider,
        nodes=nodes,
        edges=edges,
        materials=_mat_map({"frame": spec.frame_material, "cushion": spec.cushion_material}),
        metadata={"catalog_prop": "chair", "spec": spec.model_dump(mode="json")},
    )


# ==============================================================================
# 5. CHEST
# ==============================================================================
class ChestSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prop: Literal["chest"] = "chest"
    name: str = "treasure_chest"
    width_m: float = Field(0.95, ge=0.45, le=2.0)
    height_m: float = Field(0.62, ge=0.35, le=1.3)
    depth_m: float = Field(0.56, ge=0.32, le=1.1)
    lid_curvature: float = Field(0.55, ge=0.1, le=1.0)
    body_material: str = "aged_wood"
    band_material: str = "rusted_metal"
    texture_size: int = 1024
    collider: ColliderMode = ColliderMode.BOX
    seed: int = 42


def compile_chest(spec: ChestSpec) -> AssetGraph:
    w, h, d = spec.width_m, spec.height_m, spec.depth_m
    base_h = h * 0.66
    arch_h = h * 0.34 * max(0.35, spec.lid_curvature + 0.35)

    nodes: list[NodeSpec] = []
    edges: list[EdgeSpec] = []
    out_id = "out"

    # Inset base body using real topological box + panel
    _add_part(nodes, edges, out_id, "p_base", "m_base", "prim.beveled_box",
              {"size": [w, base_h, d], "bevel": 0.012, "segments": 1, "base_at_zero": True},
              name="chest_base", material="body", role="body")

    # Arched extruded lid polygon (in XY, rotated 90 deg around Y so arch runs along X)
    n_arc = 11
    poly = [[-d * 0.52, 0.0]]
    for i in range(n_arc):
        ang = math.pi * (1.0 - i / (n_arc - 1))
        poly.append([round(math.cos(ang) * d * 0.52, 5), round(math.sin(ang) * arch_h, 5)])
    poly.append([d * 0.52, 0.0])

    _add_part(nodes, edges, out_id, "p_lid", "m_lid", "prim.extrude_polygon",
              {"polygon": poly, "depth": w + 0.02, "centered": True},
              name="chest_lid", material="body", role="lid", translate=[0.0, base_h, 0.0], rotate_deg=[0.0, 90.0, 0.0])

    # Iron reinforcing straps wrapping front/back + curved lid ribs
    for si, sx in enumerate([-w * 0.36, 0.0, w * 0.36]):
        # Base strap front/back
        _add_part(nodes, edges, out_id, f"p_stf_{si}", f"m_stf_{si}", "part.band",
                  {"length": 0.055, "width": base_h + 0.01, "thickness": 0.016},
                  name=f"strap_front_{si}", material="bands", role="hardware", translate=[sx, base_h * 0.5, d * 0.5 + 0.008])
        _add_part(nodes, edges, out_id, f"p_stb_{si}", f"m_stb_{si}", "part.band",
                  {"length": 0.055, "width": base_h + 0.01, "thickness": 0.016},
                  name=f"strap_back_{si}", material="bands", role="hardware", translate=[sx, base_h * 0.5, -(d * 0.5 + 0.008)])
        # Arch band along lid
        arch_pts = [[sx, base_h + math.sin(math.pi * (i / 8.0)) * (arch_h + 0.008), math.cos(math.pi * (i / 8.0)) * (d * 0.53)] for i in range(9)]
        _add_part(nodes, edges, out_id, f"p_arch_{si}", f"m_arch_{si}", "curve.sweep",
                  {"curve_type": "catmull_rom", "points": arch_pts, "radius": 0.018, "radial_segments": 8, "samples": 16},
                  name=f"lid_band_{si}", material="bands", role="hardware", smooth_angle_deg=55.0)

    # Front lock plate + clasp
    _add_part(nodes, edges, out_id, "p_lock", "m_lock", "part.lock",
              {"width": 0.09, "height": 0.12, "depth": 0.02},
              name="front_lock", material="bands", role="hardware", translate=[0.0, base_h - 0.02, d * 0.5 + 0.015])

    # Side pull handles
    for hi, (sx, rot_y) in enumerate([(-(w * 0.5 + 0.004), -90.0), (w * 0.5 + 0.004, 90.0)]):
        _add_part(nodes, edges, out_id, f"p_hdl_{hi}", f"m_hdl_{hi}", "part.handle",
                  {"span": 0.15, "projection": 0.048, "tube_radius": 0.011},
                  name=f"side_handle_{hi}", material="bands", role="hardware", translate=[sx, base_h * 0.62, 0.0], rotate_deg=[0.0, rot_y, 0.0])

    # Back hinges
    for hi, sx in enumerate([-w * 0.28, w * 0.28]):
        _add_part(nodes, edges, out_id, f"p_hng_{hi}", f"m_hng_{hi}", "part.hinge",
                  {"length": 0.12, "width": 0.05, "thickness": 0.008},
                  name=f"rear_hinge_{hi}", material="bands", role="hardware", translate=[sx, base_h, -(d * 0.5 + 0.012)])

    nodes.append(NodeSpec(id=out_id, type="scene.output", params={"name": spec.name, "collider": spec.collider.value}))
    return AssetGraph(
        name=spec.name,
        seed=spec.seed,
        texture_size=spec.texture_size,
        collider=spec.collider,
        nodes=nodes,
        edges=edges,
        materials=_mat_map({"body": spec.body_material, "bands": spec.band_material}),
        metadata={"catalog_prop": "chest", "spec": spec.model_dump(mode="json")},
    )


# ==============================================================================
# 6. BOOKSHELF
# ==============================================================================
class BookshelfSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prop: Literal["bookshelf"] = "bookshelf"
    name: str = "wooden_bookshelf"
    width_m: float = Field(0.95, ge=0.45, le=2.2)
    height_m: float = Field(1.85, ge=0.9, le=2.8)
    depth_m: float = Field(0.32, ge=0.2, le=0.6)
    shelf_count: int = Field(5, ge=2, le=8)
    book_density: float = Field(0.75, ge=0.0, le=1.0)
    wood_material: str = "clean_wood"
    book_material: str = "leather"
    texture_size: int = 1024
    collider: ColliderMode = ColliderMode.BOX
    seed: int = 42


def compile_bookshelf(spec: BookshelfSpec) -> AssetGraph:
    w, h, d = spec.width_m, spec.height_m, spec.depth_m
    bt = 0.032
    back_t = 0.018
    rng = PCG32.from_key(spec.seed, "bookshelf")

    nodes: list[NodeSpec] = []
    edges: list[EdgeSpec] = []
    out_id = "out"

    # Outer side walls
    for si, sx in enumerate([-(w - bt) * 0.5, (w - bt) * 0.5]):
        _add_part(nodes, edges, out_id, f"p_side_{si}", f"m_side_{si}", "prim.beveled_box",
                  {"size": [bt, h, d], "bevel": 0.004, "segments": 1, "base_at_zero": True},
                  name=f"side_wall_{si}", material="wood", role="frame", translate=[sx, 0.0, 0.0])

    # Back panel
    _add_part(nodes, edges, out_id, "p_back", "m_back", "prim.beveled_box",
              {"size": [w - bt * 0.5, h - 0.02, back_t], "bevel": 0.002, "segments": 1, "base_at_zero": True},
              name="back_panel", material="wood", role="panel", translate=[0.0, 0.01, -d * 0.5 + back_t * 0.5])

    # Crown molding top overhang
    _add_part(nodes, edges, out_id, "p_crown", "m_crown", "prim.beveled_box",
              {"size": [w + 0.05, 0.048, d + 0.04], "bevel": 0.007, "segments": 1},
              name="crown_top", material="wood", role="frame", translate=[0.0, h - 0.01, 0.01])

    # Shelves
    inner_w = w - 2.0 * bt
    usable_h = h - 0.14
    shelf_ys: list[float] = []
    for si in range(spec.shelf_count):
        sy = 0.08 + (si / max(1, spec.shelf_count - 1)) * usable_h
        shelf_ys.append(sy)
        _add_part(nodes, edges, out_id, f"p_shelf_{si}", f"m_shelf_{si}", "prim.beveled_box",
                  {"size": [inner_w, bt * 0.85, d - back_t], "bevel": 0.003, "segments": 1},
                  name=f"shelf_{si}", material="wood", role="shelf", translate=[0.0, sy, back_t * 0.5])

    # Scatter randomized books across shelves using isolated PCG32 streams
    if spec.book_density > 0.0 and len(shelf_ys) >= 2:
        b_idx = 0
        for si in range(len(shelf_ys) - 1):
            srng = rng.fork("shelf", si)
            gap_h = shelf_ys[si + 1] - shelf_ys[si] - bt * 0.85
            if gap_h < 0.16:
                continue
            cursor = -inner_w * 0.48
            max_x = inner_w * 0.48
            # Limit per-shelf books for clean UV atlas texel density
            while cursor < max_x - 0.05 and b_idx < 28:
                if srng.uniform01() > spec.book_density:
                    cursor += srng.uniform(0.06, 0.14)
                    continue
                thick = srng.truncated_normal(0.042, 0.012, 0.024, 0.064)
                bh = min(gap_h * 0.86, srng.truncated_normal(gap_h * 0.72, 0.03, 0.14, gap_h * 0.88))
                bd = min(d - 0.05, srng.uniform(0.16, 0.22))
                if cursor + thick > max_x:
                    break
                bx = cursor + thick * 0.5
                by = shelf_ys[si] + bt * 0.425
                bz = d * 0.5 - bd * 0.5 - srng.uniform(0.015, 0.045)
                tilt = srng.jitter(3.0)
                _add_part(nodes, edges, out_id, f"p_book_{b_idx}", f"m_book_{b_idx}", "part.book",
                          {"height": bh, "depth": bd, "thickness": thick},
                          name=f"book_{b_idx}", material="books", role="prop", translate=[bx, by, bz], rotate_deg=[0.0, 0.0, tilt])
                cursor += thick + srng.uniform(0.004, 0.014)
                b_idx += 1

    nodes.append(NodeSpec(id=out_id, type="scene.output", params={"name": spec.name, "collider": spec.collider.value}))
    mats = _mat_map({"wood": spec.wood_material, "books": spec.book_material})
    mats["books"] = MaterialOverride(preset=spec.book_material, params={"vary_palette": True})
    return AssetGraph(
        name=spec.name,
        seed=spec.seed,
        texture_size=spec.texture_size,
        collider=spec.collider,
        nodes=nodes,
        edges=edges,
        materials=mats,
        metadata={"catalog_prop": "bookshelf", "spec": spec.model_dump(mode="json")},
    )


# ==============================================================================
# 7. DOOR
# ==============================================================================
class DoorSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prop: Literal["door"] = "door"
    name: str = "wooden_door"
    width_m: float = Field(0.92, ge=0.6, le=1.6)
    height_m: float = Field(2.1, ge=1.5, le=3.0)
    thickness_m: float = Field(0.055, ge=0.035, le=0.12)
    panel_count: Literal[2, 4, 6] = 4
    handle_side: Literal["left", "right"] = "right"
    body_material: str = "painted_wood"
    hardware_material: str = "rusted_metal"
    texture_size: int = 1024
    collider: ColliderMode = ColliderMode.BOX
    seed: int = 42


def compile_door(spec: DoorSpec) -> AssetGraph:
    w, h, t = spec.width_m, spec.height_m, spec.thickness_m
    nodes: list[NodeSpec] = []
    edges: list[EdgeSpec] = []
    out_id = "out"

    # Outer door frame jamb
    _add_part(nodes, edges, out_id, "p_jamb", "m_jamb", "part.frame",
              {"width": w + 0.14, "height": h + 0.08, "bar_width": 0.07, "depth": t + 0.06, "bevel": 0.005},
              name="door_frame", material="body", role="frame", translate=[0.0, (h + 0.08) * 0.5, 0.0])

    # Recessed door panels using real topological `inset_faces`
    rows = spec.panel_count // 2
    cols = 2
    pad_x = 0.08
    pad_y = 0.09
    # Door core slab
    _add_part(nodes, edges, out_id, "p_slab", "m_slab", "prim.beveled_box",
              {"size": [w, h, t * 0.72], "bevel": 0.004, "segments": 1, "base_at_zero": True},
              name="door_slab", material="body", role="body")

    cell_w = (w - pad_x * (cols + 1)) / cols
    cell_h = (h - pad_y * (rows + 1)) / rows
    for r in range(rows):
        for c in range(cols):
            px = -w * 0.5 + pad_x * (c + 1) + cell_w * (c + 0.5)
            py = pad_y * (r + 1) + cell_h * (r + 0.5)
            _add_part(nodes, edges, out_id, f"p_pan_{r}_{c}", f"m_pan_{r}_{c}", "part.panel",
                      {"width": cell_w, "height": cell_h, "depth": t, "inset_margin": min(0.055, min(cell_w, cell_h) * 0.22), "recess_depth": 0.012},
                      name=f"door_panel_{r}_{c}", material="body", role="panel", translate=[px, py, 0.0])

    # Handles on both faces + escutcheon lock
    hx = (w * 0.5 - 0.11) * (1.0 if spec.handle_side == "right" else -1.0)
    hy = h * 0.48
    for side_n, sz, rot_y in (("front", t * 0.5 + 0.002, 0.0), ("back", -(t * 0.5 + 0.002), 180.0)):
        _add_part(nodes, edges, out_id, f"p_hdl_{side_n}", f"m_hdl_{side_n}", "part.handle",
                  {"span": 0.16, "projection": 0.06, "tube_radius": 0.011},
                  name=f"handle_{side_n}", material="hardware", role="hardware",
                  translate=[hx, hy, sz], rotate_deg=[0.0, rot_y, 90.0])
        _add_part(nodes, edges, out_id, f"p_lck_{side_n}", f"m_lck_{side_n}", "part.lock",
                  {"width": 0.065, "height": 0.09, "depth": 0.014},
                  name=f"lock_{side_n}", material="hardware", role="hardware",
                  translate=[hx, hy - 0.14, sz], rotate_deg=[0.0, rot_y, 0.0])

    # 3 hinges on opposite side
    hinge_x = -w * 0.5 if spec.handle_side == "right" else w * 0.5
    for hi, fy in enumerate([0.16, 0.5, 0.84]):
        _add_part(nodes, edges, out_id, f"p_hng_{hi}", f"m_hng_{hi}", "part.hinge",
                  {"length": 0.12, "width": 0.055, "thickness": 0.009},
                  name=f"hinge_{hi}", material="hardware", role="hardware",
                  translate=[hinge_x, h * fy, t * 0.5 + 0.005], rotate_deg=[0.0, 0.0, 90.0])

    nodes.append(NodeSpec(id=out_id, type="scene.output", params={"name": spec.name, "collider": spec.collider.value}))
    return AssetGraph(
        name=spec.name,
        seed=spec.seed,
        texture_size=spec.texture_size,
        collider=spec.collider,
        nodes=nodes,
        edges=edges,
        materials=_mat_map({"body": spec.body_material, "hardware": spec.hardware_material}),
        metadata={"catalog_prop": "door", "spec": spec.model_dump(mode="json")},
    )


# ==============================================================================
# 8. ROCK
# ==============================================================================
class RockSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prop: Literal["rock"] = "rock"
    name: str = "mossy_rock"
    size_m: float = Field(0.95, ge=0.2, le=4.0)
    irregularity: float = Field(0.45, ge=0.05, le=0.85)
    flatness: float = Field(0.32, ge=0.0, le=0.7)
    resolution: int = Field(22, ge=14, le=34)
    material: str = "stone"
    texture_size: int = 1024
    collider: ColliderMode = ColliderMode.CONVEX_HULL
    seed: int = 42


def compile_rock(spec: RockSpec) -> AssetGraph:
    nodes: list[NodeSpec] = []
    edges: list[EdgeSpec] = []
    out_id = "out"
    _add_part(nodes, edges, out_id, "p_rock", "m_rock", "implicit.rock",
              {"size": spec.size_m, "irregularity": spec.irregularity, "flatness": spec.flatness, "resolution": spec.resolution, "seed": spec.seed},
              name="rock_body", material="stone", role="body", smooth_angle_deg=24.0)
    nodes.append(NodeSpec(id=out_id, type="scene.output", params={"name": spec.name, "collider": spec.collider.value}))
    return AssetGraph(
        name=spec.name,
        seed=spec.seed,
        texture_size=spec.texture_size,
        collider=spec.collider,
        nodes=nodes,
        edges=edges,
        materials=_mat_map({"stone": spec.material}),
        metadata={"catalog_prop": "rock", "spec": spec.model_dump(mode="json")},
    )


def compile_spec_dict(raw: dict[str, Any]) -> AssetGraph:
    """Validate a raw JSON catalog spec dict and compile it into an explicit AssetGraph DAG."""
    prop = str(raw.get("prop", "")).lower()
    if prop not in registry.catalog:
        valid = ", ".join(sorted(registry.catalog.keys()))
        raise KeyError(f"Unknown catalog prop {prop!r}. Available: {valid}")
    cat_def = registry.get_catalog(prop)
    parsed = cat_def.spec_model.model_validate(raw)
    return cat_def.compile_fn(parsed)


def register_default_catalog() -> None:
    registry.register_catalog(CatalogDef("crate", "Wooden shipping crate with plank walls, frame braces, optional lid, iron corner bands, and bolts.", CrateSpec, compile_crate, ("aged_wood", "rusted_metal"), CrateSpec().model_dump(mode="json")))
    registry.register_catalog(CatalogDef("barrel", "Lathed wooden barrel with curved belly profile, recessed heads, bung plug, and iron hoops.", BarrelSpec, compile_barrel, ("aged_wood", "rusted_metal"), BarrelSpec().model_dump(mode="json")))
    registry.register_catalog(CatalogDef("table", "Wooden table with beveled plank top, apron frame, configurable legs, and inset drawers with handles.", TableSpec, compile_table, ("clean_wood", "rusted_metal"), TableSpec().model_dump(mode="json")))
    registry.register_catalog(CatalogDef("chair", "Chair with subdivided seat cushion, bent crest rail, slatted backrest, and cross stretchers.", ChairSpec, compile_chair, ("clean_wood", "fabric"), ChairSpec().model_dump(mode="json")))
    registry.register_catalog(CatalogDef("chest", "Arched-lid treasure chest with swept iron bands, front lock clasp, rear hinges, and side handles.", ChestSpec, compile_chest, ("aged_wood", "rusted_metal"), ChestSpec().model_dump(mode="json")))
    registry.register_catalog(CatalogDef("bookshelf", "Bookshelf frame with crown molding, adjustable shelves, and deterministically scattered books.", BookshelfSpec, compile_bookshelf, ("clean_wood", "leather"), BookshelfSpec().model_dump(mode="json")))
    registry.register_catalog(CatalogDef("door", "Framed paneled door using topological inset panels, rear hinges, locks, and swept handles.", DoorSpec, compile_door, ("painted_wood", "rusted_metal"), DoorSpec().model_dump(mode="json")))
    registry.register_catalog(CatalogDef("rock", "Organic faceted stone boulder generated via 3D SDF + fBm/Worley + Marching Tetrahedra.", RockSpec, compile_rock, ("stone",), RockSpec().model_dump(mode="json")))
    from assetforge.library.catalog_v2 import register_v2_catalog

    register_v2_catalog()
