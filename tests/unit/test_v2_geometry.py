"""Unit tests for AssetForge v2.0 Milestone M1: BoundVert bevel, solidify/loft, curves, SDF Dual Contouring, and zero-clobber UVs."""

from __future__ import annotations

import numpy as np

from assetforge.core.types import UVMode, mat4_rotate_x, mat4_translate
from assetforge.geometry.boolean_ops import boolean_op
from assetforge.geometry.curves import make_curve_data, make_profile_2d, sweep_profile_along_curve
from assetforge.geometry.editable_mesh import EditableMesh, edge_key
from assetforge.geometry.implicit_ops import SDFBox, SDFCSG, SDFSphere, extract_dual_contouring
from assetforge.geometry.primitives import make_box, make_cylinder, make_plane_grid
from assetforge.geometry.topology_ops import (
    bevel_edges,
    extrude_faces,
    loft_profiles,
    loop_cut,
    select_faces_by_normal,
    smooth_laplacian,
    solidify,
)
from assetforge.geometry.uv_ops import check_uv_pixel_overlaps, smart_uv_project, unwrap_xatlas
from assetforge.scene.scene import Part, Scene, compile_scene
from assetforge.scene.validator import validate_compiled_scene


def test_stepped_l_block_bevel_watertight_and_boolean_chain() -> None:
    """Exact Stress-Test #3 reproducer: loop_cut -> extrude -> bevel (1 & 2 segs) -> boolean.op."""
    base = make_box((1.0, 0.5, 1.0), base_at_zero=True)
    cut = loop_cut(base, axis="x", position=0.0)
    top_left = [
        fi
        for fi in select_faces_by_normal(cut, (0.0, 1.0, 0.0), max_angle_deg=15.0)
        if float(cut.face_centers()[fi, 0]) < 0.0
    ]
    stepped = extrude_faces(cut, top_left, distance=0.5)
    assert stepped.is_watertight_manifold()

    for segs in (1, 2):
        bev = bevel_edges(stepped, width=0.04, segments=segs, angle_min_deg=40.0)
        assert bev.boundary_edge_count() == 0, f"segs={segs}: open boundary edges={bev.boundary_edge_count()}"
        assert bev.non_manifold_edge_count() == 0, f"segs={segs}: non-manifold edges={bev.non_manifold_edge_count()}"
        assert bev.is_watertight_manifold(), f"segs={segs}: beveled L-block must stay strictly watertight"

        # Chain directly into manifold3d CSG boolean difference (previously crashed with ManifoldError!)
        cutter = make_cylinder(radius=0.14, height=2.0, segments=16).transformed(
            mat4_rotate_x(np.pi * 0.5) @ mat4_translate(0.25, 0.25, 0.0)
        )
        carved = boolean_op(bev, cutter, op="difference")
        assert carved.is_watertight_manifold()
        assert carved.num_faces > 20


def test_partial_single_edge_bevel_and_local_clamping() -> None:
    """Verify B==1 T-junction partial bevel stays watertight AND 1mm sliver doesn't clamp unrelated bevels."""
    # 1. Partial single-edge bevel on a box
    box = make_box((1.0, 1.0, 1.0), base_at_zero=True)
    top_edges = [
        ek
        for ek in box.adjacency().edge_faces
        if box.positions[ek[0], 1] > 0.9 and box.positions[ek[1], 1] > 0.9
    ]
    single_e = {top_edges[0]}
    for segs in (1, 2):
        pb = bevel_edges(box, width=0.08, segments=segs, edges=single_e)
        assert pb.boundary_edge_count() == 0
        assert pb.non_manifold_edge_count() == 0
        assert pb.is_watertight_manifold()

    # 2. Local per-edge clamping: add a 1mm loop_cut sliver near x = -0.499 on left side,
    #    then bevel at width=0.08 -> right side (+X=0.5) must STILL get full ~0.08m bevel!
    sliver_box = loop_cut(box, axis="x", position=-0.499)
    bev = bevel_edges(sliver_box, width=0.08, segments=1, angle_min_deg=40.0)
    assert bev.is_watertight_manifold()
    # Check vertices on the +X face (x near 0.5): top +X edge should be offset inward by ~0.08m (y ≈ 0.92),
    # NOT clamped to 0.00036m (y ≈ 0.9996) like v0.1!
    right_top_ys = [
        float(p[1])
        for p in bev.positions
        if p[0] > 0.49 and 0.85 < p[1] < 0.96
    ]
    assert len(right_top_ys) >= 2, f"Expected full 0.08m bevel on right side (y~0.92), got ys={right_top_ys}"


def test_solidify_plane_grid_enables_terrain_boolean_cave() -> None:
    grid = make_plane_grid(size=(4.0, 4.0), subdivs=(8, 8))
    assert not grid.is_watertight_manifold()
    solid = solidify(grid, thickness=1.0, offset=-1.0, flat_bottom_y=-1.0)
    assert solid.is_watertight_manifold()
    assert solid.signed_volume() > 15.0

    # Carve a tunnel right through the solidified terrain chunk!
    tunnel = make_cylinder(radius=0.35, height=5.0, segments=16).transformed(
        mat4_rotate_x(np.pi * 0.5) @ mat4_translate(0.0, -0.5, 0.0)
    )
    carved = boolean_op(solid, tunnel, op="difference")
    assert carved.is_watertight_manifold()


def test_hollow_archway_zero_uv_self_clobbering() -> None:
    """Exact Stress-Test #3 archway reproducer: inner tunnel +X wall and outer +X wall MUST NOT overlap in UV0!"""
    wall = make_box((2.0, 2.2, 0.7), base_at_zero=True)
    cut_box = make_box((0.9, 1.3, 1.2), base_at_zero=True).transformed(mat4_translate(0.0, -0.05, 0.0))
    cut_arch = make_cylinder(radius=0.45, height=1.2, segments=24).transformed(
        mat4_rotate_x(np.pi * 0.5) @ mat4_translate(0.0, 1.25, 0.0)
    )
    arch = boolean_op(boolean_op(wall, cut_box, op="difference"), cut_arch, op="difference")
    assert arch.is_watertight_manifold()

    for unwrapper in ("smart", "xatlas", "auto"):
        sc = compile_scene(
            Scene(name="archway", parts=[Part(name="arch", mesh=arch, material_slot="stone")], uv_mode=UVMode.UNIQUE_ATLAS),
            texture_size=512,
            padding_px=8,
            uv_unwrapper=unwrapper,
        )
        assert sc.uv_overlap_count == 0, f"{unwrapper}: chart bbox overlaps={sc.uv_overlap_count}"
        assert sc.uv_pixel_overlaps == 0, f"{unwrapper}: pixel self-overlaps={sc.uv_pixel_overlaps}"
        rep = validate_compiled_scene(sc)
        assert rep.ok, f"{unwrapper}: validation failed: {[i.to_dict() for i in rep.issues]}"


def test_dual_contouring_preserves_sharp_90_deg_edges() -> None:
    sdf = SDFCSG(
        a=SDFBox(size=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0)),
        b=SDFSphere(radius=0.42, center=(0.45, 0.45, 0.45)),
        op="subtract",
    )
    mesh = extract_dual_contouring(sdf, (-0.8, -0.8, -0.8), (0.8, 0.8, 0.8), resolution=20)
    assert mesh.num_faces > 100
    assert mesh.is_watertight_manifold()
    # Verify flat faces of the carved cube have crisp axis-aligned normals (|max component| > 0.98)
    nrms = mesh.face_normals()
    max_axis = np.max(np.abs(nrms), axis=1)
    assert float(np.mean(max_axis > 0.98)) > 0.55


def test_tapered_profile_sweep_loft_and_smooth() -> None:
    curve = make_curve_data(
        [[0.0, 0.0, 0.0], [0.1, 0.6, 0.05], [0.25, 1.3, -0.05], [0.3, 2.0, 0.0]],
        radius_start=0.16,
        radius_end=0.03,
        samples=16,
    )
    prof = make_profile_2d("fluted_trunk", radius=0.1, segments=16, flutes=5, flute_depth=0.15)
    trunk = sweep_profile_along_curve(curve, prof, twist_deg=35.0)
    assert trunk.is_watertight_manifold()
    # Verify bottom is visibly thicker than top
    bot_pts = trunk.positions[trunk.positions[:, 1] < 0.2]
    top_pts = trunk.positions[trunk.positions[:, 1] > 1.8]
    bot_span = float(np.max(bot_pts[:, 0]) - np.min(bot_pts[:, 0]))
    top_span = float(np.max(top_pts[:, 0]) - np.min(top_pts[:, 0]))
    assert bot_span > top_span * 3.0

    # Loft + smooth sanity
    rings = []
    for i, (y, r) in enumerate([(0.0, 0.4), (0.5, 0.25), (1.0, 0.45)]):
        ang = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
        rings.append(np.stack([r * np.cos(ang), np.full(12, y), r * np.sin(ang)], axis=1))
    vase = loft_profiles(rings)
    assert vase.is_watertight_manifold()
    smoothed = smooth_laplacian(vase, iterations=2)
    assert smoothed.num_faces == vase.num_faces
