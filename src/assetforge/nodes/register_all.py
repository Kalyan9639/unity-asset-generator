"""Registers all core AssetForge DAG nodes (primitives, topology, curves, deform, boolean, SDF, parts, scene)."""

from __future__ import annotations

import numpy as np

from assetforge.core.fields import (
    ColorRampField,
    CompareField,
    ConstantField,
    DistanceField,
    MapRangeField,
    MathField,
    MixField,
    Noise3DField,
    NormalField,
    PositionField,
    RidgedMultifractalField,
    SlopeField,
    SmoothstepField,
    VoronoiField,
    field_from_spec,
)
from assetforge.core.graph import SocketDef
from assetforge.core.registry import registry
from assetforge.core.rng import PCG32
from assetforge.core.types import ColliderMode, InstanceCollection, SocketType, UVMode, mat4_trs
from assetforge.geometry.architecture import (
    build_arch_opening,
    build_cga_building,
    build_roof,
    build_stairs,
)
from assetforge.geometry.boolean_ops import boolean_op
from assetforge.geometry.decimate import decimate_editable_mesh
from assetforge.geometry.curves import (
    eval_bspline,
    eval_catmull_rom,
    eval_cubic_bezier,
    make_curve_data,
    make_profile_2d,
    sweep_circle,
    sweep_profile_along_curve,
)
from assetforge.geometry.deform_ops import bend, displace_along_normal, noise_warp, taper, twist
from assetforge.geometry.distribute_ops import (
    array_linear,
    array_radial,
    beam_between,
    copy_to_points,
    poisson_disk_points_2d,
    scatter_on_faces,
    snap_to_surface,
)
from assetforge.geometry.editable_mesh import EditableMesh
from assetforge.geometry.implicit_ops import (
    SDFBox,
    SDFCapsule,
    SDFCSG,
    SDFCylinder,
    SDFDisplace,
    SDFPlane,
    SDFSphere,
    SDFTorus,
    SDFTransform,
    extract_sdf_mesh,
    make_sdf_rock,
)
from assetforge.geometry.primitives import (
    make_beveled_box,
    make_box,
    make_cone,
    make_cylinder,
    make_extrude_polygon_2d,
    make_lathe,
    make_plane_grid,
    make_sphere,
    make_torus,
)
from assetforge.geometry.terrain import (
    HeightField,
    apply_hydraulic_erosion,
    apply_thermal_erosion,
    generate_heightfield,
    heightfield_to_mesh,
)
from assetforge.geometry.topology_ops import (
    bevel_edges,
    extrude_faces,
    inset_faces,
    loft_profiles,
    loop_cut,
    mirror_mesh,
    select_faces_by_field,
    select_faces_by_normal,
    smooth_laplacian,
    solidify,
    subdivide_catmull_clark,
    weld_vertices,
)
from assetforge.geometry.vegetation import (
    build_space_colonization_skeleton,
    build_weber_penn_pine_skeleton,
    make_leaf_card_mesh,
    skin_tree_skeleton,
)
from assetforge.library.parts import (
    build_band,
    build_bolt,
    build_book,
    build_frame,
    build_handle,
    build_hinge,
    build_leg,
    build_lock,
    build_panel,
    build_plank,
)
from assetforge.scene.scene import Part, Scene

_REGISTERED = False


def register_all_nodes() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    # ---- Primitives ----
    @registry.register_node(
        "prim.box",
        category="primitive",
        description="Axis-aligned box with 6 world-scale UV charts.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"size": "[sx, sy, sz]", "base_at_zero": "bool"},
    )
    def _prim_box(inputs, params, rng, graph, node_id):
        sz = tuple(float(x) for x in params.get("size", [1.0, 1.0, 1.0]))
        return {"mesh": make_box(size=sz, base_at_zero=bool(params.get("base_at_zero", False)))}

    @registry.register_node(
        "prim.beveled_box",
        category="primitive",
        description="Box with real polygonal beveled edges.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"size": "[sx, sy, sz]", "bevel": "float", "segments": "int", "base_at_zero": "bool"},
    )
    def _prim_bbox(inputs, params, rng, graph, node_id):
        sz = tuple(float(x) for x in params.get("size", [1.0, 1.0, 1.0]))
        return {
            "mesh": make_beveled_box(
                size=sz,
                bevel=float(params.get("bevel", 0.02)),
                segments=int(params.get("segments", 2)),
                base_at_zero=bool(params.get("base_at_zero", False)),
            )
        }

    @registry.register_node(
        "prim.cylinder",
        category="primitive",
        description="Cylinder/frustum with chord-error segment sizing.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"radius": "float", "radius_top": "float?", "height": "float", "segments": "int?", "base_at_zero": "bool"},
    )
    def _prim_cyl(inputs, params, rng, graph, node_id):
        return {
            "mesh": make_cylinder(
                radius=float(params.get("radius", 0.4)),
                radius_top=float(params["radius_top"]) if params.get("radius_top") is not None else None,
                height=float(params.get("height", 1.0)),
                segments=int(params["segments"]) if params.get("segments") is not None else None,
                cap_top=bool(params.get("cap_top", True)),
                cap_bottom=bool(params.get("cap_bottom", True)),
                base_at_zero=bool(params.get("base_at_zero", False)),
            )
        }

    @registry.register_node(
        "prim.cone",
        category="primitive",
        description="Cone with analytic cylindrical UVs.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"radius": "float", "height": "float", "segments": "int?"},
    )
    def _prim_cone(inputs, params, rng, graph, node_id):
        return {
            "mesh": make_cone(
                radius=float(params.get("radius", 0.4)),
                height=float(params.get("height", 0.8)),
                segments=int(params["segments"]) if params.get("segments") is not None else None,
                base_at_zero=bool(params.get("base_at_zero", False)),
            )
        }

    @registry.register_node(
        "prim.sphere",
        category="primitive",
        description="UV sphere revolved around +Y.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"radius": "float", "segments": "int?", "rings": "int?"},
    )
    def _prim_sphere(inputs, params, rng, graph, node_id):
        return {
            "mesh": make_sphere(
                radius=float(params.get("radius", 0.5)),
                segments=int(params["segments"]) if params.get("segments") is not None else None,
                rings=int(params["rings"]) if params.get("rings") is not None else None,
                base_at_zero=bool(params.get("base_at_zero", False)),
            )
        }

    @registry.register_node(
        "prim.torus",
        category="primitive",
        description="Horizontal torus lying in the XZ plane.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"major_radius": "float", "minor_radius": "float", "major_segments": "int?", "minor_segments": "int?"},
    )
    def _prim_torus(inputs, params, rng, graph, node_id):
        return {
            "mesh": make_torus(
                major_radius=float(params.get("major_radius", 0.4)),
                minor_radius=float(params.get("minor_radius", 0.05)),
                major_segments=int(params["major_segments"]) if params.get("major_segments") is not None else None,
                minor_segments=int(params["minor_segments"]) if params.get("minor_segments") is not None else None,
            )
        }

    @registry.register_node(
        "prim.plane_grid",
        category="primitive",
        description="Subdivided horizontal XZ plane facing +Y.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"size": "[sx, sz]", "subdivs": "[nx, nz]"},
    )
    def _prim_plane(inputs, params, rng, graph, node_id):
        sz = tuple(float(x) for x in params.get("size", [1.0, 1.0]))
        sd = tuple(int(x) for x in params.get("subdivs", [4, 4]))
        return {"mesh": make_plane_grid(size=sz, subdivs=sd)}

    @registry.register_node(
        "prim.lathe",
        category="primitive",
        description="Revolve a 2D [(radius, y), ...] profile around +Y.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"profile": "[[r, y], ...]", "segments": "int?", "cap_top": "bool", "cap_bottom": "bool"},
    )
    def _prim_lathe(inputs, params, rng, graph, node_id):
        prof = [(float(p[0]), float(p[1])) for p in params["profile"]]
        return {
            "mesh": make_lathe(
                prof,
                segments=int(params["segments"]) if params.get("segments") is not None else None,
                cap_top=bool(params.get("cap_top", True)),
                cap_bottom=bool(params.get("cap_bottom", True)),
                base_at_zero=bool(params.get("base_at_zero", False)),
            )
        }

    @registry.register_node(
        "prim.extrude_polygon",
        category="primitive",
        description="Extrude a 2D XY polygon along Z.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"polygon": "[[x, y], ...]", "depth": "float", "centered": "bool"},
    )
    def _prim_ext_poly(inputs, params, rng, graph, node_id):
        poly = [(float(p[0]), float(p[1])) for p in params["polygon"]]
        return {"mesh": make_extrude_polygon_2d(poly, depth=float(params.get("depth", 0.2)), centered=bool(params.get("centered", True)))}

    # ---- Topology (Tier-1 EditableMesh / BMesh-style) ----
    @registry.register_node(
        "topo.bevel",
        category="topology",
        description="Bevel (chamfer or rounded fillet) sharp edges on an EditableMesh.",
        inputs=(SocketDef("mesh", SocketType.MESH),),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"width": "float", "segments": "int", "angle_min_deg": "float"},
    )
    def _topo_bevel(inputs, params, rng, graph, node_id):
        return {
            "mesh": bevel_edges(
                inputs["mesh"],
                width=float(params.get("width", 0.02)),
                segments=int(params.get("segments", 1)),
                angle_min_deg=float(params.get("angle_min_deg", 40.0)),
            )
        }

    @registry.register_node(
        "topo.extrude",
        category="topology",
        description="Extrude faces selected by normal direction or lazy Field socket/predicate.",
        inputs=(
            SocketDef("mesh", SocketType.MESH),
            SocketDef("field", SocketType.FIELD, required=False),
        ),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"direction": "[x,y,z]?", "max_angle_deg": "float", "field": "dict?", "distance": "float", "scale": "float"},
    )
    def _topo_extrude(inputs, params, rng, graph, node_id):
        m: EditableMesh = inputs["mesh"]
        fld = inputs.get("field")
        if fld is None and "field" in params and params["field"] is not None:
            fld = field_from_spec(params["field"])
        if fld is not None:
            sel = select_faces_by_field(m, fld, threshold=float(params.get("threshold", 0.5)), seed=graph.seed)
        elif "direction" in params and params["direction"] is not None:
            sel = select_faces_by_normal(m, tuple(params["direction"]), max_angle_deg=float(params.get("max_angle_deg", 30.0)))
        else:
            sel = list(range(m.num_faces))
        return {"mesh": extrude_faces(m, sel, distance=float(params.get("distance", 0.1)), scale_factor=float(params.get("scale", 1.0)))}

    @registry.register_node(
        "topo.inset",
        category="topology",
        description="Inset selected faces (optionally recessed inward) to form panels/frames.",
        inputs=(SocketDef("mesh", SocketType.MESH),),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"direction": "[x,y,z]?", "max_angle_deg": "float", "thickness": "float", "depth": "float"},
    )
    def _topo_inset(inputs, params, rng, graph, node_id):
        m: EditableMesh = inputs["mesh"]
        if "direction" in params and params["direction"] is not None:
            sel = select_faces_by_normal(m, tuple(params["direction"]), max_angle_deg=float(params.get("max_angle_deg", 30.0)))
        else:
            sel = list(range(m.num_faces))
        return {"mesh": inset_faces(m, sel, thickness=float(params.get("thickness", 0.05)), depth=float(params.get("depth", 0.0)))}

    @registry.register_node(
        "topo.subdivide",
        category="topology",
        description="Catmull-Clark subdivision surface with sharp-edge crease support.",
        inputs=(SocketDef("mesh", SocketType.MESH),),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"levels": "int"},
    )
    def _topo_subdiv(inputs, params, rng, graph, node_id):
        return {"mesh": subdivide_catmull_clark(inputs["mesh"], levels=int(params.get("levels", 1)))}

    @registry.register_node(
        "topo.loop_cut",
        category="topology",
        description="Slice mesh cleanly along an axis-aligned plane.",
        inputs=(SocketDef("mesh", SocketType.MESH),),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"axis": "x|y|z", "position": "float"},
    )
    def _topo_loop_cut(inputs, params, rng, graph, node_id):
        return {"mesh": loop_cut(inputs["mesh"], axis=str(params.get("axis", "y")), position=float(params.get("position", 0.0)))}

    @registry.register_node(
        "topo.weld",
        category="topology",
        description="Merge coincident vertices within tolerance.",
        inputs=(SocketDef("mesh", SocketType.MESH),),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"tolerance": "float"},
    )
    def _topo_weld(inputs, params, rng, graph, node_id):
        return {"mesh": weld_vertices(inputs["mesh"], tolerance=float(params.get("tolerance", 1e-5)))}

    @registry.register_node(
        "topo.mirror",
        category="topology",
        description="Mirror mesh across axis with corrected outward winding.",
        inputs=(SocketDef("mesh", SocketType.MESH),),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"axis": "x|y|z", "merge_original": "bool"},
    )
    def _topo_mirror(inputs, params, rng, graph, node_id):
        return {"mesh": mirror_mesh(inputs["mesh"], axis=str(params.get("axis", "x")), merge_original=bool(params.get("merge_original", True)))}

    @registry.register_node(
        "topo.solidify",
        category="topology",
        description="Thicken an open surface into a closed watertight manifold solid with rim walls.",
        inputs=(SocketDef("mesh", SocketType.MESH),),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"thickness": "float", "offset": "float", "flat_bottom_y": "float?"},
    )
    def _topo_solidify(inputs, params, rng, graph, node_id):
        fby = float(params["flat_bottom_y"]) if params.get("flat_bottom_y") is not None else None
        return {
            "mesh": solidify(
                inputs["mesh"],
                thickness=float(params.get("thickness", 0.08)),
                offset=float(params.get("offset", -1.0)),
                flat_bottom_y=fby,
            )
        }

    @registry.register_node(
        "topo.loft",
        category="topology",
        description="Skin a sequence of 3D cross-section rings into a smooth quad mesh.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"profiles": "[[[x,y,z],...], ...]", "closed_u": "bool", "closed_v": "bool", "cap_ends": "bool"},
    )
    def _topo_loft(inputs, params, rng, graph, node_id):
        profs = [np.asarray(p, dtype=np.float32) for p in params["profiles"]]
        return {
            "mesh": loft_profiles(
                profs,
                closed_u=bool(params.get("closed_u", True)),
                closed_v=bool(params.get("closed_v", False)),
                cap_ends=bool(params.get("cap_ends", True)),
            )
        }

    @registry.register_node(
        "topo.smooth",
        category="topology",
        description="Taubin shrink-free or Laplacian mesh smoothing.",
        inputs=(SocketDef("mesh", SocketType.MESH),),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"iterations": "int", "factor": "float", "preserve_boundary": "bool", "taubin": "bool"},
    )
    def _topo_smooth(inputs, params, rng, graph, node_id):
        return {
            "mesh": smooth_laplacian(
                inputs["mesh"],
                iterations=int(params.get("iterations", 2)),
                factor=float(params.get("factor", 0.45)),
                preserve_boundary=bool(params.get("preserve_boundary", True)),
                taubin=bool(params.get("taubin", True)),
            )
        }

    @registry.register_node(
        "topo.decimate_lod",
        category="topology",
        description="Seam-preserving Garland-Heckbert QEM mesh simplification for LODs and lightweight geometry.",
        inputs=(SocketDef("mesh", SocketType.MESH),),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"ratio": "float", "target_triangles": "int?", "min_triangles": "int"},
    )
    def _topo_decimate(inputs, params, rng, graph, node_id):
        tt = int(params["target_triangles"]) if params.get("target_triangles") is not None else None
        return {
            "mesh": decimate_editable_mesh(
                inputs["mesh"],
                target_ratio=float(params.get("ratio", 0.5)),
                target_triangles=tt,
                min_triangles=int(params.get("min_triangles", 12)),
            )
        }

    # ---- Curves & Sweeps ----
    @registry.register_node(
        "curve.create",
        category="curve",
        description="Create a first-class 3D CurveData spline (catmull_rom|bezier|bspline|polyline) with optional tapered radii.",
        outputs=(SocketDef("curve", SocketType.CURVE),),
        param_schema={"curve_type": "catmull_rom|bezier|bspline|polyline", "points": "[[x,y,z],...]", "samples": "int", "radii": "[r,...]?", "radius_start": "float?", "radius_end": "float?", "taper_power": "float", "closed": "bool"},
    )
    def _curve_create(inputs, params, rng, graph, node_id):
        return {
            "curve": make_curve_data(
                params["points"],
                curve_type=str(params.get("curve_type", "catmull_rom")),
                samples=int(params.get("samples", 16)),
                radii=params.get("radii"),
                radius_start=float(params["radius_start"]) if params.get("radius_start") is not None else None,
                radius_end=float(params["radius_end"]) if params.get("radius_end") is not None else None,
                taper_power=float(params.get("taper_power", 1.0)),
                closed=bool(params.get("closed", False)),
            )
        }

    @registry.register_node(
        "curve.profile_2d",
        category="curve",
        description="Create a 2D cross-section Profile2D (circle|rect|i_beam|fluted_trunk|custom points).",
        outputs=(SocketDef("profile", SocketType.PROFILE),),
        param_schema={"shape": "circle|rect|i_beam|fluted_trunk", "radius": "float", "width": "float", "height": "float", "segments": "int", "points": "[[x,y],...]?"},
    )
    def _curve_prof(inputs, params, rng, graph, node_id):
        return {
            "profile": make_profile_2d(
                shape=str(params.get("shape", "circle")),
                radius=float(params.get("radius", 0.05)),
                width=float(params.get("width", 0.1)),
                height=float(params.get("height", 0.1)),
                segments=int(params.get("segments", 12)),
                flutes=int(params.get("flutes", 6)),
                flute_depth=float(params.get("flute_depth", 0.18)),
                points=params.get("points"),
                closed=bool(params.get("closed", True)),
            )
        }

    @registry.register_node(
        "curve.to_mesh",
        category="curve",
        description="Sweep a Profile2D (or default circle) along a CurveData using parallel-transport frames with tapering and twist.",
        inputs=(
            SocketDef("curve", SocketType.CURVE),
            SocketDef("profile", SocketType.PROFILE, required=False),
        ),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"radius": "float", "radial_segments": "int", "scale_start": "float", "scale_end": "float", "taper_power": "float", "twist_deg": "float", "cap_ends": "bool"},
    )
    def _curve_to_mesh(inputs, params, rng, graph, node_id):
        prof = inputs.get("profile")
        if prof is None:
            prof = make_profile_2d(
                "circle",
                radius=float(params.get("radius", 0.04)),
                segments=int(params.get("radial_segments", 12)),
            )
        return {
            "mesh": sweep_profile_along_curve(
                inputs["curve"],
                prof,
                scale_start=float(params.get("scale_start", 1.0)),
                scale_end=float(params.get("scale_end", 1.0)),
                taper_power=float(params.get("taper_power", 1.0)),
                twist_deg=float(params.get("twist_deg", 0.0)),
                cap_ends=bool(params.get("cap_ends", True)),
            )
        }

    @registry.register_node(
        "curve.sweep",
        category="curve",
        description="Sweep a circular or tapered profile along Bezier, Catmull-Rom, or B-spline via parallel-transport frames.",
        inputs=(
            SocketDef("curve", SocketType.CURVE, required=False),
            SocketDef("profile", SocketType.PROFILE, required=False),
        ),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"curve_type": "catmull_rom|bezier|bspline", "points": "[[x,y,z],...]", "radius": "float|[r,...]", "radius_start": "float?", "radius_end": "float?", "radial_segments": "int", "samples": "int"},
    )
    def _curve_sweep(inputs, params, rng, graph, node_id):
        curve_in = inputs.get("curve")
        prof_in = inputs.get("profile")
        if curve_in is not None:
            if prof_in is None:
                prof_in = make_profile_2d(
                    "circle",
                    radius=float(params.get("radius", 0.02)) if isinstance(params.get("radius", 0.02), (int, float)) else 0.02,
                    segments=int(params.get("radial_segments", 12)),
                )
            return {
                "mesh": sweep_profile_along_curve(
                    curve_in,
                    prof_in,
                    scale_start=float(params.get("scale_start", 1.0)),
                    scale_end=float(params.get("scale_end", 1.0)),
                    twist_deg=float(params.get("twist_deg", 0.0)),
                    cap_ends=bool(params.get("cap_ends", True)),
                )
            }
        pts = np.asarray(params["points"], dtype=np.float32)
        ctype = str(params.get("curve_type", "catmull_rom")).lower()
        samples = int(params.get("samples", 12))
        if ctype == "bezier":
            path = eval_cubic_bezier(pts[0], pts[1], pts[2], pts[3], samples=samples)
        elif ctype == "bspline":
            path = eval_bspline(pts, degree=int(params.get("degree", 3)), samples=samples)
        else:
            path = eval_catmull_rom(pts, samples_per_seg=max(3, samples // max(1, len(pts) - 1)))
        raw_r = params.get("radius", 0.02)
        rad_val: float | list[float] = [float(x) for x in raw_r] if isinstance(raw_r, (list, tuple)) else float(raw_r)
        return {
            "mesh": sweep_circle(
                path,
                radius=rad_val,
                radial_segments=int(params.get("radial_segments", 12)),
                radius_start=float(params["radius_start"]) if params.get("radius_start") is not None else None,
                radius_end=float(params["radius_end"]) if params.get("radius_end") is not None else None,
                taper_power=float(params.get("taper_power", 1.0)),
                cap_ends=bool(params.get("cap_ends", True)),
            )
        }

    # ---- Deform ----
    @registry.register_node(
        "deform.bend",
        category="deform",
        description="Bend geometry smoothly along an axis.",
        inputs=(SocketDef("mesh", SocketType.MESH),),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"angle_deg": "float", "axis": "x|y|z", "bend_dir": "x|y|z"},
    )
    def _def_bend(inputs, params, rng, graph, node_id):
        return {"mesh": bend(inputs["mesh"], angle_deg=float(params.get("angle_deg", 25.0)), axis=str(params.get("axis", "y")), bend_dir=str(params.get("bend_dir", "x")))}

    @registry.register_node(
        "deform.taper",
        category="deform",
        description="Linearly taper cross-section along an axis.",
        inputs=(SocketDef("mesh", SocketType.MESH),),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"factor": "float", "axis": "x|y|z"},
    )
    def _def_taper(inputs, params, rng, graph, node_id):
        return {"mesh": taper(inputs["mesh"], factor=float(params.get("factor", 0.6)), axis=str(params.get("axis", "y")))}

    @registry.register_node(
        "deform.twist",
        category="deform",
        description="Twist geometry around an axis.",
        inputs=(SocketDef("mesh", SocketType.MESH),),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"angle_deg": "float", "axis": "x|y|z"},
    )
    def _def_twist(inputs, params, rng, graph, node_id):
        return {"mesh": twist(inputs["mesh"], angle_deg=float(params.get("angle_deg", 45.0)), axis=str(params.get("axis", "y")))}

    @registry.register_node(
        "deform.noise_warp",
        category="deform",
        description="Organic 3D fBm vertex displacement.",
        inputs=(SocketDef("mesh", SocketType.MESH),),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"amplitude": "float", "scale": "float", "octaves": "int"},
    )
    def _def_warp(inputs, params, rng, graph, node_id):
        return {"mesh": noise_warp(inputs["mesh"], amplitude=float(params.get("amplitude", 0.02)), scale=float(params.get("scale", 3.0)), octaves=int(params.get("octaves", 3)), seed=graph.seed)}

    @registry.register_node(
        "deform.displace",
        category="deform",
        description="Displace vertices along normals driven by a constant, inline Field spec, or connected FIELD socket.",
        inputs=(
            SocketDef("mesh", SocketType.MESH),
            SocketDef("field", SocketType.FIELD, required=False),
        ),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"amount": "float", "field": "dict?"},
    )
    def _def_disp(inputs, params, rng, graph, node_id):
        fld = inputs.get("field")
        if fld is None and params.get("field") is not None:
            fld = field_from_spec(params["field"])
        return {"mesh": displace_along_normal(inputs["mesh"], amount=float(params.get("amount", 0.02)), field=fld, seed=graph.seed)}

    # ---- Booleans & Implicit SDF ----
    @registry.register_node(
        "boolean.op",
        category="boolean",
        description="Watertight CSG boolean (union/difference/intersection) via Apache-2.0 manifold3d.",
        inputs=(SocketDef("a", SocketType.MESH), SocketDef("b", SocketType.MESH)),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"op": "union|difference|intersection"},
    )
    def _bool_op(inputs, params, rng, graph, node_id):
        return {"mesh": boolean_op(inputs["a"], inputs["b"], op=str(params.get("op", "difference")), tile_size_m=graph.tile_size_m)}

    @registry.register_node(
        "implicit.rock",
        category="implicit",
        description="3D SDF rock with fBm + Voronoi chipping extracted via watertight Marching Tetrahedra.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"size": "float", "irregularity": "float", "flatness": "float", "resolution": "int"},
    )
    def _imp_rock(inputs, params, rng, graph, node_id):
        return {
            "mesh": make_sdf_rock(
                size=float(params.get("size", 0.8)),
                irregularity=float(params.get("irregularity", 0.4)),
                flatness=float(params.get("flatness", 0.3)),
                resolution=int(params.get("resolution", 24)),
                seed=int(params.get("seed", graph.seed)),
            )
        }

    # ---- Composable General 3D SDF Volume Nodes (v2.0) ----
    @registry.register_node(
        "sdf.sphere", category="sdf", description="Composable 3D sphere SDF volume.",
        outputs=(SocketDef("sdf", SocketType.SDF_VOLUME),),
        param_schema={"radius": "float", "center": "[x,y,z]"},
    )
    def _sdf_sphere(inputs, params, rng, graph, node_id):
        c = tuple(float(x) for x in params.get("center", [0.0, 0.0, 0.0]))
        return {"sdf": SDFSphere(radius=float(params.get("radius", 0.5)), center=c)}

    @registry.register_node(
        "sdf.box", category="sdf", description="Composable 3D (rounded) box SDF volume.",
        outputs=(SocketDef("sdf", SocketType.SDF_VOLUME),),
        param_schema={"size": "[sx,sy,sz]", "center": "[x,y,z]", "rounding": "float"},
    )
    def _sdf_box(inputs, params, rng, graph, node_id):
        sz = tuple(float(x) for x in params.get("size", [1.0, 1.0, 1.0]))
        c = tuple(float(x) for x in params.get("center", [0.0, 0.0, 0.0]))
        return {"sdf": SDFBox(size=sz, center=c, rounding=float(params.get("rounding", 0.0)))}

    @registry.register_node(
        "sdf.capsule", category="sdf", description="Composable 3D capsule SDF volume.",
        outputs=(SocketDef("sdf", SocketType.SDF_VOLUME),),
        param_schema={"a": "[x,y,z]", "b": "[x,y,z]", "radius": "float"},
    )
    def _sdf_cap(inputs, params, rng, graph, node_id):
        a = tuple(float(x) for x in params.get("a", [0.0, -0.4, 0.0]))
        b = tuple(float(x) for x in params.get("b", [0.0, 0.4, 0.0]))
        return {"sdf": SDFCapsule(a=a, b=b, radius=float(params.get("radius", 0.2)))}

    @registry.register_node(
        "sdf.torus", category="sdf", description="Composable 3D torus SDF volume.",
        outputs=(SocketDef("sdf", SocketType.SDF_VOLUME),),
        param_schema={"major_radius": "float", "minor_radius": "float", "center": "[x,y,z]"},
    )
    def _sdf_torus(inputs, params, rng, graph, node_id):
        c = tuple(float(x) for x in params.get("center", [0.0, 0.0, 0.0]))
        return {"sdf": SDFTorus(major_radius=float(params.get("major_radius", 0.4)), minor_radius=float(params.get("minor_radius", 0.12)), center=c)}

    @registry.register_node(
        "sdf.cylinder", category="sdf", description="Composable 3D cylinder SDF volume.",
        outputs=(SocketDef("sdf", SocketType.SDF_VOLUME),),
        param_schema={"radius": "float", "height": "float", "center": "[x,y,z]"},
    )
    def _sdf_cyl(inputs, params, rng, graph, node_id):
        c = tuple(float(x) for x in params.get("center", [0.0, 0.0, 0.0]))
        return {"sdf": SDFCylinder(radius=float(params.get("radius", 0.35)), height=float(params.get("height", 1.0)), center=c)}

    @registry.register_node(
        "sdf.plane", category="sdf", description="Composable 3D half-space plane SDF volume.",
        outputs=(SocketDef("sdf", SocketType.SDF_VOLUME),),
        param_schema={"normal": "[x,y,z]", "offset": "float"},
    )
    def _sdf_plane(inputs, params, rng, graph, node_id):
        n = tuple(float(x) for x in params.get("normal", [0.0, 1.0, 0.0]))
        return {"sdf": SDFPlane(normal=n, offset=float(params.get("offset", 0.0)))}

    @registry.register_node(
        "sdf.op", category="sdf", description="Combine two SDF volumes via sharp or smooth CSG (union|subtract|intersect|smooth_union|smooth_subtract).",
        inputs=(SocketDef("a", SocketType.SDF_VOLUME), SocketDef("b", SocketType.SDF_VOLUME)),
        outputs=(SocketDef("sdf", SocketType.SDF_VOLUME),),
        param_schema={"op": "union|subtract|intersect|smooth_union|smooth_subtract|smooth_intersect", "k": "float"},
    )
    def _sdf_op(inputs, params, rng, graph, node_id):
        return {"sdf": SDFCSG(a=inputs["a"], b=inputs["b"], op=str(params.get("op", "smooth_union")), k=float(params.get("k", 0.12)))}

    @registry.register_node(
        "sdf.displace", category="sdf", description="Displace an SDF volume with 3D fBm or Voronoi noise.",
        inputs=(SocketDef("sdf", SocketType.SDF_VOLUME),),
        outputs=(SocketDef("sdf", SocketType.SDF_VOLUME),),
        param_schema={"mode": "fbm|voronoi", "amplitude": "float", "scale": "float", "octaves": "int"},
    )
    def _sdf_disp(inputs, params, rng, graph, node_id):
        return {
            "sdf": SDFDisplace(
                source=inputs["sdf"],
                mode=str(params.get("mode", "fbm")),
                amplitude=float(params.get("amplitude", 0.08)),
                scale=float(params.get("scale", 2.5)),
                octaves=int(params.get("octaves", 4)),
                seed=int(params.get("seed", graph.seed)),
            )
        }

    @registry.register_node(
        "sdf.transform", category="sdf", description="Transform an SDF volume by TRS.",
        inputs=(SocketDef("sdf", SocketType.SDF_VOLUME),),
        outputs=(SocketDef("sdf", SocketType.SDF_VOLUME),),
        param_schema={"translate": "[x,y,z]", "rotate_deg": "[rx,ry,rz]", "scale": "[sx,sy,sz]"},
    )
    def _sdf_xform(inputs, params, rng, graph, node_id):
        t = tuple(float(x) for x in params.get("translate", [0.0, 0.0, 0.0]))
        r = tuple(float(x) for x in params.get("rotate_deg", [0.0, 0.0, 0.0]))
        s = tuple(float(x) for x in params.get("scale", [1.0, 1.0, 1.0]))
        return {"sdf": SDFTransform(source=inputs["sdf"], matrix=mat4_trs(t, r, s))}

    @registry.register_node(
        "sdf.to_mesh", category="sdf", description="Extract EditableMesh from an SDFVolume via marching_tetrahedra or sharp-feature dual_contouring.",
        inputs=(SocketDef("sdf", SocketType.SDF_VOLUME),),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"bounds_min": "[x,y,z]", "bounds_max": "[x,y,z]", "resolution": "int", "method": "marching_tetrahedra|dual_contouring", "iso": "float"},
    )
    def _sdf_to_mesh(inputs, params, rng, graph, node_id):
        bmin = tuple(float(x) for x in params.get("bounds_min", [-1.2, -1.2, -1.2]))
        bmax = tuple(float(x) for x in params.get("bounds_max", [1.2, 1.2, 1.2]))
        return {
            "mesh": extract_sdf_mesh(
                inputs["sdf"],
                bounds_min=bmin,
                bounds_max=bmax,
                resolution=int(params.get("resolution", 28)),
                method=str(params.get("method", "marching_tetrahedra")),
                iso=float(params.get("iso", 0.0)),
            )
        }

    # ---- Transform, Combine, Distribute ----
    @registry.register_node(
        "xform.trs",
        category="transform",
        description="Apply translation, Euler rotation (degrees), and scale to a mesh.",
        inputs=(SocketDef("mesh", SocketType.MESH),),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"translate": "[x,y,z]", "rotate_deg": "[rx,ry,rz]", "scale": "[sx,sy,sz]"},
    )
    def _xform_trs(inputs, params, rng, graph, node_id):
        t = tuple(float(x) for x in params.get("translate", [0.0, 0.0, 0.0]))
        r = tuple(float(x) for x in params.get("rotate_deg", [0.0, 0.0, 0.0]))
        s = tuple(float(x) for x in params.get("scale", [1.0, 1.0, 1.0]))
        return {"mesh": inputs["mesh"].transformed(mat4_trs(t, r, s))}

    @registry.register_node(
        "mesh.merge",
        category="combine",
        description="Merge multiple EditableMeshes into one mesh.",
        inputs=(SocketDef("meshes", SocketType.MESH, multi=True),),
        outputs=(SocketDef("mesh", SocketType.MESH),),
    )
    def _mesh_merge(inputs, params, rng, graph, node_id):
        return {"mesh": EditableMesh.merge(list(inputs["meshes"]))}

    @registry.register_node(
        "dist.array_linear",
        category="distribute",
        description="Duplicate a mesh linearly along a step vector.",
        inputs=(SocketDef("mesh", SocketType.MESH),),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"count": "int", "step": "[dx,dy,dz]", "centered": "bool"},
    )
    def _dist_lin(inputs, params, rng, graph, node_id):
        step = tuple(float(x) for x in params.get("step", [0.2, 0.0, 0.0]))
        return {"mesh": array_linear(inputs["mesh"], int(params.get("count", 3)), step, centered=bool(params.get("centered", False)))}

    @registry.register_node(
        "dist.array_radial",
        category="distribute",
        description="Duplicate a mesh radially around +Y.",
        inputs=(SocketDef("mesh", SocketType.MESH),),
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"count": "int", "radius": "float", "start_angle_deg": "float"},
    )
    def _dist_rad(inputs, params, rng, graph, node_id):
        return {"mesh": array_radial(inputs["mesh"], int(params.get("count", 6)), float(params.get("radius", 0.4)), float(params.get("start_angle_deg", 0.0)))}

    @registry.register_node(
        "dist.beam_between",
        category="distribute",
        description="Beveled structural beam connecting two 3D points.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"p0": "[x,y,z]", "p1": "[x,y,z]", "thickness": "float", "bevel": "float"},
    )
    def _dist_beam(inputs, params, rng, graph, node_id):
        return {
            "mesh": beam_between(
                tuple(float(x) for x in params["p0"]),
                tuple(float(x) for x in params["p1"]),
                thickness=float(params.get("thickness", 0.05)),
                bevel=float(params.get("bevel", 0.004)),
            )
        }

    # ---- First-Class Lazy Field Nodes ----
    @registry.register_node(
        "field.position", category="field", description="World position (or single axis) Field.",
        outputs=(SocketDef("field", SocketType.FIELD),),
        param_schema={"axis": "x|y|z?"},
    )
    def _f_pos(inputs, params, rng, graph, node_id):
        return {"field": PositionField(axis=params.get("axis"))}

    @registry.register_node(
        "field.normal", category="field", description="Surface normal (or single axis) Field.",
        outputs=(SocketDef("field", SocketType.FIELD),),
        param_schema={"axis": "x|y|z?"},
    )
    def _f_nrm(inputs, params, rng, graph, node_id):
        return {"field": NormalField(axis=params.get("axis"))}

    @registry.register_node(
        "field.slope", category="field", description="Surface steepness Field (0=flat, 1=vertical).",
        outputs=(SocketDef("field", SocketType.FIELD),),
        param_schema={"up_axis": "[x,y,z]"},
    )
    def _f_slope(inputs, params, rng, graph, node_id):
        up = tuple(float(x) for x in params.get("up_axis", [0.0, 1.0, 0.0]))
        return {"field": SlopeField(up_axis=up)}

    @registry.register_node(
        "field.noise3d", category="field", description="3D fBm noise Field.",
        outputs=(SocketDef("field", SocketType.FIELD),),
        param_schema={"scale": "float", "octaves": "int", "lacunarity": "float", "gain": "float", "seed_offset": "int"},
    )
    def _f_noise(inputs, params, rng, graph, node_id):
        return {
            "field": Noise3DField(
                scale=float(params.get("scale", 2.0)),
                octaves=int(params.get("octaves", 4)),
                lacunarity=float(params.get("lacunarity", 2.03)),
                gain=float(params.get("gain", 0.5)),
                seed_offset=int(params.get("seed_offset", 0)),
            )
        }

    @registry.register_node(
        "field.ridged", category="field", description="3D Ridged Multifractal noise Field.",
        outputs=(SocketDef("field", SocketType.FIELD),),
        param_schema={"scale": "float", "octaves": "int", "sharpness": "float", "seed_offset": "int"},
    )
    def _f_ridged(inputs, params, rng, graph, node_id):
        return {
            "field": RidgedMultifractalField(
                scale=float(params.get("scale", 2.0)),
                octaves=int(params.get("octaves", 4)),
                lacunarity=float(params.get("lacunarity", 2.05)),
                gain=float(params.get("gain", 0.5)),
                sharpness=float(params.get("sharpness", 1.8)),
                seed_offset=int(params.get("seed_offset", 0)),
            )
        }

    @registry.register_node(
        "field.voronoi", category="field", description="3D Voronoi/Worley Field (f1, f2_minus_f1, cell_id).",
        outputs=(SocketDef("field", SocketType.FIELD),),
        param_schema={"scale": "float", "mode": "f1|f2_minus_f1|cell_id", "jitter": "float", "seed_offset": "int"},
    )
    def _f_voronoi(inputs, params, rng, graph, node_id):
        return {
            "field": VoronoiField(
                scale=float(params.get("scale", 2.0)),
                mode=str(params.get("mode", "f1")),
                jitter=float(params.get("jitter", 0.85)),
                seed_offset=int(params.get("seed_offset", 0)),
            )
        }

    @registry.register_node(
        "field.distance", category="field", description="Euclidean distance Field from point, XZ radial axis, or Y plane.",
        outputs=(SocketDef("field", SocketType.FIELD),),
        param_schema={"origin": "[x,y,z]", "mode": "point|radial_xz|plane_y"},
    )
    def _f_dist(inputs, params, rng, graph, node_id):
        o = tuple(float(x) for x in params.get("origin", [0.0, 0.0, 0.0]))
        return {"field": DistanceField(origin=o, mode=str(params.get("mode", "point")))}

    @registry.register_node(
        "field.math", category="field", description="Unary or binary math operation combining Fields.",
        inputs=(
            SocketDef("a", SocketType.FIELD),
            SocketDef("b", SocketType.FIELD, required=False),
        ),
        outputs=(SocketDef("field", SocketType.FIELD),),
        param_schema={"op": "add|sub|mul|div|pow|abs|sin|cos|min|max|clamp01", "b_const": "float?"},
    )
    def _f_math(inputs, params, rng, graph, node_id):
        b = inputs.get("b")
        if b is None and "b_const" in params and params["b_const"] is not None:
            b = ConstantField(float(params["b_const"]))
        return {"field": MathField(op=str(params.get("op", "add")), a=inputs["a"], b=b)}

    @registry.register_node(
        "field.map_range", category="field", description="Remap Field range linearly with optional clamping.",
        inputs=(SocketDef("source", SocketType.FIELD),),
        outputs=(SocketDef("field", SocketType.FIELD),),
        param_schema={"from_min": "float", "from_max": "float", "to_min": "float", "to_max": "float", "clamp": "bool"},
    )
    def _f_map_range(inputs, params, rng, graph, node_id):
        return {
            "field": MapRangeField(
                source=inputs["source"],
                from_min=float(params.get("from_min", 0.0)),
                from_max=float(params.get("from_max", 1.0)),
                to_min=float(params.get("to_min", 0.0)),
                to_max=float(params.get("to_max", 1.0)),
                clamp=bool(params.get("clamp", True)),
            )
        }

    @registry.register_node(
        "field.smoothstep", category="field", description="Hermite smoothstep transition on a Field.",
        inputs=(SocketDef("source", SocketType.FIELD),),
        outputs=(SocketDef("field", SocketType.FIELD),),
        param_schema={"edge0": "float", "edge1": "float"},
    )
    def _f_smoothstep(inputs, params, rng, graph, node_id):
        return {
            "field": SmoothstepField(
                source=inputs["source"],
                edge0=float(params.get("edge0", 0.0)),
                edge1=float(params.get("edge1", 1.0)),
            )
        }

    @registry.register_node(
        "field.compare", category="field", description="Boolean comparison predicate Field returning 0.0 or 1.0.",
        inputs=(SocketDef("source", SocketType.FIELD),),
        outputs=(SocketDef("field", SocketType.FIELD),),
        param_schema={"op": "gt|ge|lt|le|abs_lt", "threshold": "float"},
    )
    def _f_cmp(inputs, params, rng, graph, node_id):
        return {
            "field": CompareField(
                source=inputs["source"],
                op=str(params.get("op", "gt")),
                threshold=float(params.get("threshold", 0.0)),
            )
        }

    @registry.register_node(
        "field.ramp", category="field", description="Piecewise-linear scalar ramp over a Field.",
        inputs=(SocketDef("source", SocketType.FIELD),),
        outputs=(SocketDef("field", SocketType.FIELD),),
        param_schema={"stops": "[[pos, val], ...]"},
    )
    def _f_ramp(inputs, params, rng, graph, node_id):
        stops = tuple((float(p), float(v)) for p, v in params.get("stops", [[0.0, 0.0], [1.0, 1.0]]))
        return {"field": ColorRampField(source=inputs["source"], stops=stops)}

    @registry.register_node(
        "field.mix", category="field", description="Linearly blend two Fields by a factor Field.",
        inputs=(
            SocketDef("a", SocketType.FIELD),
            SocketDef("b", SocketType.FIELD),
            SocketDef("t", SocketType.FIELD),
        ),
        outputs=(SocketDef("field", SocketType.FIELD),),
    )
    def _f_mix(inputs, params, rng, graph, node_id):
        return {"field": MixField(a=inputs["a"], b=inputs["b"], t=inputs["t"])}

    # ---- First-Class Point Cloud Nodes ----
    @registry.register_node(
        "points.poisson_disk_2d", category="points", description="Bridson Poisson-disk 2D XZ point cloud.",
        outputs=(SocketDef("points", SocketType.POINTS),),
        param_schema={"width": "float", "depth": "float", "min_dist": "float", "y": "float", "scale_min": "float", "scale_max": "float", "max_points": "int?"},
    )
    def _pts_poisson(inputs, params, rng, graph, node_id):
        return {
            "points": poisson_disk_points_2d(
                width=float(params.get("width", 10.0)),
                depth=float(params.get("depth", 10.0)),
                min_dist=float(params.get("min_dist", 1.0)),
                rng=rng,
                y=float(params.get("y", 0.0)),
                centered=bool(params.get("centered", True)),
                scale_min=float(params.get("scale_min", 0.85)),
                scale_max=float(params.get("scale_max", 1.15)),
                random_yaw=bool(params.get("random_yaw", True)),
                max_points=int(params["max_points"]) if params.get("max_points") is not None else None,
            )
        }

    @registry.register_node(
        "points.scatter_on_faces", category="points", description="Area-weighted surface point scatter with slope, altitude, spacing, and Field density.",
        inputs=(
            SocketDef("mesh", SocketType.MESH),
            SocketDef("density", SocketType.FIELD, required=False),
        ),
        outputs=(SocketDef("points", SocketType.POINTS),),
        param_schema={"count": "int", "min_spacing": "float", "slope_max_deg": "float", "align_normal": "bool", "normal_blend": "float", "scale_min": "float", "scale_max": "float", "y_min": "float?", "y_max": "float?"},
    )
    def _pts_scatter(inputs, params, rng, graph, node_id):
        return {
            "points": scatter_on_faces(
                inputs["mesh"],
                count=int(params.get("count", 25)),
                rng=rng,
                density_field=inputs.get("density"),
                min_spacing=float(params.get("min_spacing", 0.0)),
                slope_max_deg=float(params.get("slope_max_deg", 45.0)),
                align_normal=bool(params.get("align_normal", True)),
                normal_blend=float(params.get("normal_blend", 0.7)),
                scale_min=float(params.get("scale_min", 0.8)),
                scale_max=float(params.get("scale_max", 1.2)),
                random_yaw=bool(params.get("random_yaw", True)),
                y_min=float(params["y_min"]) if params.get("y_min") is not None else None,
                y_max=float(params["y_max"]) if params.get("y_max") is not None else None,
                seed=graph.seed,
            )
        }

    @registry.register_node(
        "points.snap_to_surface", category="points", description="BVH raycast-snap a PointCloud cleanly onto a surface Mesh.",
        inputs=(
            SocketDef("points", SocketType.POINTS),
            SocketDef("surface", SocketType.MESH),
        ),
        outputs=(SocketDef("points", SocketType.POINTS),),
        param_schema={"ray_axis": "[x,y,z]", "align_normal": "bool", "normal_blend": "float", "offset": "float", "drop_missed": "bool"},
    )
    def _pts_snap(inputs, params, rng, graph, node_id):
        rdir = tuple(float(x) for x in params.get("ray_axis", [0.0, -1.0, 0.0]))
        return {
            "points": snap_to_surface(
                inputs["points"],
                inputs["surface"],
                ray_axis=rdir,
                align_normal=bool(params.get("align_normal", True)),
                normal_blend=float(params.get("normal_blend", 0.7)),
                offset=float(params.get("offset", 0.0)),
                drop_missed=bool(params.get("drop_missed", True)),
            )
        }

    @registry.register_node(
        "points.copy_to_points", category="points", description="Copy and transform a Mesh onto every point in a PointCloud, merging into one Mesh.",
        inputs=(
            SocketDef("mesh", SocketType.MESH),
            SocketDef("points", SocketType.POINTS),
        ),
        outputs=(SocketDef("mesh", SocketType.MESH),),
    )
    def _pts_copy(inputs, params, rng, graph, node_id):
        return {"mesh": copy_to_points(inputs["mesh"], inputs["points"])}

    # ---- Reusable Semantic Part Nodes ----
    @registry.register_node(
        "part.plank", category="part", description="Beveled wooden plank with optional jitter.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"length": "float", "height": "float", "thickness": "float", "bevel": "float", "jitter_amp": "float"},
    )
    def _p_plank(inputs, params, rng, graph, node_id):
        return {"mesh": build_plank(float(params.get("length", 0.8)), float(params.get("height", 0.14)), float(params.get("thickness", 0.032)), float(params.get("bevel", 0.004)), float(params.get("jitter_amp", 0.0)), rng=rng)}

    @registry.register_node(
        "part.leg", category="part", description="Furniture leg (straight/tapered/turned).",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"height": "float", "width": "float", "style": "straight|tapered|turned"},
    )
    def _p_leg(inputs, params, rng, graph, node_id):
        return {"mesh": build_leg(float(params.get("height", 0.72)), float(params.get("width", 0.055)), str(params.get("style", "tapered")))}

    @registry.register_node(
        "part.handle", category="part", description="Swept curved pull handle with mount plates.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"span": "float", "projection": "float", "tube_radius": "float"},
    )
    def _p_handle(inputs, params, rng, graph, node_id):
        return {"mesh": build_handle(float(params.get("span", 0.16)), float(params.get("projection", 0.055)), float(params.get("tube_radius", 0.011)))}

    @registry.register_node(
        "part.hinge", category="part", description="Metal strap hinge with knuckle.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"length": "float", "width": "float", "thickness": "float"},
    )
    def _p_hinge(inputs, params, rng, graph, node_id):
        return {"mesh": build_hinge(float(params.get("length", 0.1)), float(params.get("width", 0.045)), float(params.get("thickness", 0.007)))}

    @registry.register_node(
        "part.bolt", category="part", description="Hex/round fastener bolt with washer.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"radius": "float", "height": "float", "sides": "int"},
    )
    def _p_bolt(inputs, params, rng, graph, node_id):
        return {"mesh": build_bolt(float(params.get("radius", 0.012)), float(params.get("height", 0.01)), int(params.get("sides", 6)))}

    @registry.register_node(
        "part.band", category="part", description="Metal reinforcing strap.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"length": "float", "width": "float", "thickness": "float"},
    )
    def _p_band(inputs, params, rng, graph, node_id):
        return {"mesh": build_band(float(params.get("length", 0.82)), float(params.get("width", 0.055)), float(params.get("thickness", 0.009)))}

    @registry.register_node(
        "part.lock", category="part", description="Escutcheon plate with hasp clasp.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"width": "float", "height": "float", "depth": "float"},
    )
    def _p_lock(inputs, params, rng, graph, node_id):
        return {"mesh": build_lock(float(params.get("width", 0.085)), float(params.get("height", 0.11)), float(params.get("depth", 0.018)))}

    @registry.register_node(
        "part.frame", category="part", description="4-sided timber frame (stiles + rails).",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"width": "float", "height": "float", "bar_width": "float", "depth": "float"},
    )
    def _p_frame(inputs, params, rng, graph, node_id):
        return {"mesh": build_frame(float(params.get("width", 0.8)), float(params.get("height", 0.8)), float(params.get("bar_width", 0.06)), float(params.get("depth", 0.05)))}

    @registry.register_node(
        "part.panel", category="part", description="Recessed inset door/chest panel.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"width": "float", "height": "float", "depth": "float", "inset_margin": "float", "recess_depth": "float"},
    )
    def _p_panel(inputs, params, rng, graph, node_id):
        return {"mesh": build_panel(float(params.get("width", 0.65)), float(params.get("height", 0.55)), float(params.get("depth", 0.042)), float(params.get("inset_margin", 0.06)), float(params.get("recess_depth", 0.014)))}

    @registry.register_node(
        "part.book", category="part", description="Hardcover book with spine and recessed page block.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"height": "float", "depth": "float", "thickness": "float"},
    )
    def _p_book(inputs, params, rng, graph, node_id):
        return {"mesh": build_book(float(params.get("height", 0.24)), float(params.get("depth", 0.17)), float(params.get("thickness", 0.036)))}

    # ---- Scene Assembly Nodes ----
    @registry.register_node(
        "scene.part",
        category="scene",
        description="Wrap a mesh into a named Part with material slot and transform.",
        inputs=(SocketDef("mesh", SocketType.MESH),),
        outputs=(SocketDef("part", SocketType.PART),),
        param_schema={"name": "str", "material": "str", "role": "str", "translate": "[x,y,z]", "rotate_deg": "[rx,ry,rz]", "scale": "[sx,sy,sz]", "smooth_angle_deg": "float"},
    )
    def _scene_part(inputs, params, rng, graph, node_id):
        t = tuple(float(x) for x in params.get("translate", [0.0, 0.0, 0.0]))
        r = tuple(float(x) for x in params.get("rotate_deg", [0.0, 0.0, 0.0]))
        s = tuple(float(x) for x in params.get("scale", [1.0, 1.0, 1.0]))
        return {
            "part": Part(
                name=str(params.get("name", node_id)),
                mesh=inputs["mesh"],
                material_slot=str(params.get("material", "aged_wood")),
                transform=mat4_trs(t, r, s),
                role=str(params.get("role", "body")),
                smooth_angle_deg=float(params.get("smooth_angle_deg", 40.0)),
            )
        }

    @registry.register_node(
        "inst.on_points",
        category="instance",
        description="Create a lightweight GPU-instanced InstanceCollection placing a prototype Mesh on every PointCloud transform.",
        inputs=(
            SocketDef("mesh", SocketType.MESH),
            SocketDef("points", SocketType.POINTS),
        ),
        outputs=(SocketDef("instances", SocketType.INSTANCE),),
        param_schema={"name": "str", "material": "str", "role": "str", "smooth_angle_deg": "float", "double_sided": "bool"},
    )
    def _inst_on_pts(inputs, params, rng, graph, node_id):
        pts = inputs["points"]
        return {
            "instances": InstanceCollection(
                name=str(params.get("name", node_id)),
                prototype_mesh=inputs["mesh"],
                material_slot=str(params.get("material", "foliage_leaf_card")),
                transforms=pts.transforms(),
                smooth_angle_deg=float(params.get("smooth_angle_deg", 40.0)),
                double_sided=bool(params.get("double_sided", False)),
                role=str(params.get("role", "instance")),
            )
        }

    # ---- Procedural Vegetation Nodes (v2.0) ----
    @registry.register_node(
        "veg.tree_generator",
        category="vegetation",
        description="Generate a procedural branching tree (Space Colonization oak/gnarl or Weber-Penn pine) outputting bark mesh + leaf attachment PointCloud.",
        outputs=(
            SocketDef("bark_mesh", SocketType.MESH),
            SocketDef("leaf_points", SocketType.POINTS),
        ),
        param_schema={
            "species": "oak|pine|umbrella|dead_gnarled",
            "height_m": "float",
            "crown_radius_m": "float",
            "trunk_radius_m": "float",
            "trunk_ratio": "float",
            "leaf_cards_per_tip": "int",
            "leaf_scale_m": "float",
            "gnarl": "float",
        },
    )
    def _veg_tree(inputs, params, rng, graph, node_id):
        species = str(params.get("species", "oak")).lower()
        h = float(params.get("height_m", 5.5))
        cr = float(params.get("crown_radius_m", 2.2))
        tr = float(params.get("trunk_radius_m", 0.22))
        if species == "pine":
            skel = build_weber_penn_pine_skeleton(
                height_m=h,
                crown_radius_m=cr,
                trunk_radius_m=tr,
                whorl_tiers=int(params.get("whorl_tiers", 11)),
                branches_per_whorl=int(params.get("branches_per_whorl", 5)),
                droop=float(params.get("droop", 0.26)),
                rng=rng,
                seed=graph.seed,
            )
        else:
            shape = "umbrella" if species == "umbrella" else ("gnarl" if species == "dead_gnarled" else "dome")
            skel = build_space_colonization_skeleton(
                height_m=h,
                crown_radius_m=cr,
                trunk_ratio=float(params.get("trunk_ratio", 0.36)),
                trunk_radius_m=tr,
                crown_shape=shape,
                attractor_count=int(params.get("attractor_count", 420)),
                max_steps=int(params.get("max_steps", 65)),
                gnarl=float(params.get("gnarl", 0.35 if species == "dead_gnarled" else 0.22)),
                rng=rng,
                seed=graph.seed,
            )
        cards_per_tip = 0 if species == "dead_gnarled" else int(params.get("leaf_cards_per_tip", 3))
        bark_mesh, leaf_pts = skin_tree_skeleton(
            skel,
            trunk_segments=int(params.get("trunk_segments", 10)),
            branch_segments=int(params.get("branch_segments", 6)),
            leaf_cards_per_tip=cards_per_tip,
            leaf_scale_m=float(params.get("leaf_scale_m", 0.62 if species != "pine" else 0.52)),
            rng=rng,
            seed=graph.seed,
        )
        return {"bark_mesh": bark_mesh, "leaf_points": leaf_pts}

    @registry.register_node(
        "veg.leaf_card",
        category="vegetation",
        description="3D multi-vane arched botanical foliage sprig card prototype mapped cleanly to [0, 1]^2 UVs.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"width": "float", "height": "float", "vanes": "int", "bend_amount": "float"},
    )
    def _veg_leaf_card(inputs, params, rng, graph, node_id):
        return {
            "mesh": make_leaf_card_mesh(
                width=float(params.get("width", 1.0)),
                height=float(params.get("height", 1.0)),
                vanes=int(params.get("vanes", 3)),
                bend_amount=float(params.get("bend_amount", 0.14)),
            )
        }

    # ---- Procedural Terrain HeightField Nodes (v2.0) ----
    @registry.register_node(
        "terrain.heightfield",
        category="terrain",
        description="Generate a 2D procedural terrain HeightField (alpine|canyon|island|rolling_hills).",
        outputs=(SocketDef("heightfield", SocketType.HEIGHTFIELD),),
        param_schema={"size_x_m": "float", "size_z_m": "float", "resolution": "int", "max_height_m": "float", "archetype": "alpine|canyon|island|rolling_hills", "frequency": "float", "octaves": "int"},
    )
    def _terr_hf(inputs, params, rng, graph, node_id):
        return {
            "heightfield": generate_heightfield(
                size_x_m=float(params.get("size_x_m", 24.0)),
                size_z_m=float(params.get("size_z_m", 24.0)),
                resolution=int(params.get("resolution", 129)),
                max_height_m=float(params.get("max_height_m", 6.5)),
                archetype=str(params.get("archetype", "alpine")),
                frequency=float(params.get("frequency", 1.0)),
                octaves=int(params.get("octaves", 5)),
                seed=int(params.get("seed", graph.seed)),
            )
        }

    @registry.register_node(
        "terrain.thermal_erosion",
        category="terrain",
        description="Apply talus angle-of-repose thermal erosion slumping to a HeightField.",
        inputs=(SocketDef("heightfield", SocketType.HEIGHTFIELD),),
        outputs=(SocketDef("heightfield", SocketType.HEIGHTFIELD),),
        param_schema={"iterations": "int", "talus_angle_deg": "float", "rate": "float"},
    )
    def _terr_thermal(inputs, params, rng, graph, node_id):
        return {
            "heightfield": apply_thermal_erosion(
                inputs["heightfield"],
                iterations=int(params.get("iterations", 35)),
                talus_angle_deg=float(params.get("talus_angle_deg", 40.0)),
                rate=float(params.get("rate", 0.35)),
            )
        }

    @registry.register_node(
        "terrain.hydraulic_erosion",
        category="terrain",
        description="Simulate rain droplets carving dendritic valleys, gullies, and flow_map on a HeightField.",
        inputs=(SocketDef("heightfield", SocketType.HEIGHTFIELD),),
        outputs=(SocketDef("heightfield", SocketType.HEIGHTFIELD),),
        param_schema={"droplets": "int", "max_steps": "int", "erode_speed": "float", "deposit_speed": "float"},
    )
    def _terr_hyd(inputs, params, rng, graph, node_id):
        return {
            "heightfield": apply_hydraulic_erosion(
                inputs["heightfield"],
                droplets=int(params.get("droplets", 24000)),
                max_steps=int(params.get("max_steps", 42)),
                erode_speed=float(params.get("erode_speed", 0.28)),
                deposit_speed=float(params.get("deposit_speed", 0.28)),
                seed=int(params.get("seed", graph.seed)),
            )
        }

    @registry.register_node(
        "terrain.to_mesh",
        category="terrain",
        description="Convert a HeightField into an EditableMesh (with optional watertight solid skirt for cave booleans).",
        inputs=(SocketDef("heightfield", SocketType.HEIGHTFIELD),),
        outputs=(SocketDef("mesh", SocketType.MESH), SocketDef("heightfield", SocketType.HEIGHTFIELD)),
        param_schema={"solid_skirt": "bool", "skirt_depth_m": "float", "detail_uv_tile_m": "float"},
    )
    def _terr_to_mesh(inputs, params, rng, graph, node_id):
        hf: HeightField = inputs["heightfield"]
        mesh = heightfield_to_mesh(
            hf,
            solid_skirt=bool(params.get("solid_skirt", True)),
            skirt_depth_m=float(params.get("skirt_depth_m", 1.2)),
            detail_uv_tile_m=float(params.get("detail_uv_tile_m", 2.0)),
        )
        return {"mesh": mesh, "heightfield": hf}

    # ---- CGA Procedural Architecture Nodes (v2.0) ----
    @registry.register_node(
        "arch.arch_opening",
        category="architecture",
        description="Carved watertight Roman or Gothic stone archway with plinths, imposts, cornice, and keystone.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"width_m": "float", "height_m": "float", "depth_m": "float", "opening_width_m": "float", "spring_height_m": "float", "style": "roman|gothic", "keystone": "bool"},
    )
    def _arch_open(inputs, params, rng, graph, node_id):
        return {
            "mesh": build_arch_opening(
                width_m=float(params.get("width_m", 2.4)),
                height_m=float(params.get("height_m", 2.6)),
                depth_m=float(params.get("depth_m", 0.72)),
                opening_width_m=float(params.get("opening_width_m", 1.15)),
                spring_height_m=float(params.get("spring_height_m", 1.45)),
                style=str(params.get("style", "roman")),
                keystone=bool(params.get("keystone", True)),
            )
        }

    @registry.register_node(
        "arch.stairs",
        category="architecture",
        description="Straight or spiral staircase with treads, risers, posts, and swept handrail.",
        outputs=(SocketDef("mesh", SocketType.MESH),),
        param_schema={"width_m": "float", "total_height_m": "float", "step_count": "int", "step_depth_m": "float", "style": "straight|spiral", "handrail": "bool"},
    )
    def _arch_stairs(inputs, params, rng, graph, node_id):
        return {
            "mesh": build_stairs(
                width_m=float(params.get("width_m", 1.2)),
                total_height_m=float(params.get("total_height_m", 2.6)),
                step_count=int(params.get("step_count", 12)),
                step_depth_m=float(params.get("step_depth_m", 0.28)),
                style=str(params.get("style", "straight")),
                handrail=bool(params.get("handrail", True)),
            )
        }

    @registry.register_node(
        "arch.roof",
        category="architecture",
        description="Pitched gable or hip roof emitting roof slabs and gable wall infill.",
        outputs=(SocketDef("roof", SocketType.MESH), SocketDef("infill", SocketType.MESH)),
        param_schema={"width_m": "float", "depth_m": "float", "height_m": "float", "overhang_m": "float", "style": "gable|hip"},
    )
    def _arch_roof(inputs, params, rng, graph, node_id):
        r, inf = build_roof(
            width_m=float(params.get("width_m", 5.2)),
            depth_m=float(params.get("depth_m", 4.2)),
            height_m=float(params.get("height_m", 1.6)),
            overhang_m=float(params.get("overhang_m", 0.28)),
            style=str(params.get("style", "gable")),
        )
        return {"roof": r, "infill": inf}

    @registry.register_node(
        "arch.building",
        category="architecture",
        description="CGA shape-grammar procedural multi-story building with semantic wall/plinth/trim/glass/roof/door sockets.",
        outputs=(
            SocketDef("walls", SocketType.MESH),
            SocketDef("plinth", SocketType.MESH),
            SocketDef("trim", SocketType.MESH),
            SocketDef("glass", SocketType.MESH),
            SocketDef("roof", SocketType.MESH),
            SocketDef("door", SocketType.MESH),
        ),
        param_schema={"width_m": "float", "depth_m": "float", "floors": "int", "floor_height_m": "float", "bays_x": "int", "bays_z": "int", "roof_height_m": "float", "chimney": "bool"},
    )
    def _arch_bldg(inputs, params, rng, graph, node_id):
        return build_cga_building(
            width_m=float(params.get("width_m", 5.4)),
            depth_m=float(params.get("depth_m", 4.2)),
            floors=int(params.get("floors", 2)),
            floor_height_m=float(params.get("floor_height_m", 2.45)),
            bays_x=int(params.get("bays_x", 3)),
            bays_z=int(params.get("bays_z", 2)),
            roof_height_m=float(params.get("roof_height_m", 1.65)),
            chimney=bool(params.get("chimney", True)),
        )

    @registry.register_node(
        "scene.output",
        category="scene",
        description="Terminal Scene assembly node collecting Parts, optional InstanceCollections, and optional HeightField metadata into a cookable Scene.",
        inputs=(
            SocketDef("parts", SocketType.PARTS, required=False, multi=True),
            SocketDef("instances", SocketType.INSTANCE, required=False, multi=True),
            SocketDef("heightfield", SocketType.HEIGHTFIELD, required=False),
        ),
        outputs=(SocketDef("scene", SocketType.SCENE),),
        param_schema={"name": "str?", "collider": "none|box|compound_boxes|convex_hull|trimesh|heightfield"},
    )
    def _scene_out(inputs, params, rng, graph, node_id):
        col_val = params.get("collider", graph.collider.value)
        parts_in = list(inputs.get("parts") or [])
        inst_in = list(inputs.get("instances") or [])
        meta: dict = {"schema_version": graph.schema_version, "seed": graph.seed}
        hf = inputs.get("heightfield")
        if hf is not None:
            meta["flow_map"] = hf.flow_map
            meta["heightfield"] = hf
            meta["heightfield_meta"] = hf.metadata_dict()
        return {
            "scene": Scene(
                name=str(params.get("name", graph.name)),
                parts=parts_in,
                uv_mode=UVMode(graph.uv_mode.value),
                tile_size_m=graph.tile_size_m,
                collider_mode=ColliderMode(col_val),
                metadata=meta,
                instances=inst_in,
            )
        }
