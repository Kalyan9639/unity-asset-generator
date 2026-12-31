"""Unit tests for geometry kernel: EditableMesh ops, RenderMesh tangents, UV MaxRects, world_tile conflict, colliders."""

from __future__ import annotations

import numpy as np

from assetforge.core.rng import PCG32
from assetforge.core.types import ColliderMode, UVMode
from assetforge.geometry.boolean_ops import boolean_op
from assetforge.geometry.curves import eval_catmull_rom, sweep_circle
from assetforge.geometry.distribute_ops import bridson_poisson_disk_2d
from assetforge.geometry.implicit_ops import make_sdf_rock
from assetforge.geometry.primitives import make_beveled_box, make_box, make_cylinder, make_lathe, segments_from_chord_error
from assetforge.geometry.render_mesh import compile_render_mesh
from assetforge.geometry.topology_ops import (
    bevel_edges,
    extrude_faces,
    inset_faces,
    loop_cut,
    select_faces_by_normal,
    subdivide_catmull_clark,
)
from assetforge.geometry.uv_ops import check_uv_chart_overlaps, pack_meshes_uv_atlas
from assetforge.scene.scene import Part, Scene, compile_scene
from assetforge.scene.validator import validate_compiled_scene


def test_primitives_manifold_and_chord_error() -> None:
    box = make_box((1.0, 0.8, 0.6))
    assert box.is_watertight_manifold()
    assert abs(box.signed_volume() - 0.48) < 1e-4

    cyl = make_cylinder(0.3, 1.0, segments=24)
    assert cyl.is_watertight_manifold()
    assert cyl.signed_volume() > 0.2

    n_small = segments_from_chord_error(0.1, chord_error=0.005)
    n_large = segments_from_chord_error(1.0, chord_error=0.005)
    assert n_large > n_small


def test_topology_ops_bevel_inset_extrude_subdivide_loopcut() -> None:
    box = make_box((0.8, 0.8, 0.8))

    bev1 = bevel_edges(box, width=0.04, segments=1)
    assert bev1.num_faces > box.num_faces
    assert bev1.signed_volume() > 0.0

    bev2 = bevel_edges(box, width=0.04, segments=2)
    assert bev2.num_faces > bev1.num_faces

    top_f = select_faces_by_normal(box, (0.0, 1.0, 0.0), 15.0)
    assert len(top_f) == 1
    ins = inset_faces(box, top_f, thickness=0.1, depth=-0.05)
    assert ins.num_faces == box.num_faces + 4

    ext = extrude_faces(box, top_f, distance=0.25)
    assert ext.bounds().size[1] > 1.0

    sub = subdivide_catmull_clark(box, levels=1)
    assert sub.num_faces == 24
    assert sub.is_watertight_manifold()

    cut = loop_cut(box, axis="y", position=0.0)
    assert cut.num_faces > box.num_faces


def test_boolean_curve_sweep_and_sdf_rock() -> None:
    a = make_box((0.6, 0.6, 0.6))
    b = make_cylinder(0.18, 1.0, segments=16)
    diff = boolean_op(a, b, op="difference")
    assert diff.num_faces > 20
    assert 0.0 < diff.signed_volume() < a.signed_volume()

    path = eval_catmull_rom(np.array([[0, 0, 0], [0.2, 0.2, 0], [0.4, 0.0, 0.1], [0.6, 0.2, 0]], dtype=np.float32), 6)
    tube = sweep_circle(path, radius=0.025, radial_segments=10)
    assert tube.is_watertight_manifold()

    rock = make_sdf_rock(size=0.8, irregularity=0.4, resolution=18, seed=11)
    assert rock.num_faces > 50
    assert abs(float(rock.bounds().min_pt[1])) < 1e-3


def test_render_mesh_vec4_tangents_and_normals() -> None:
    m = make_beveled_box((0.7, 0.5, 0.6), bevel=0.04, segments=2)
    rm = compile_render_mesh(m, smooth_angle_deg=40.0)
    assert rm.num_triangles > 0
    assert np.all(np.isfinite(rm.positions))
    assert np.all(np.isfinite(rm.normals))
    assert np.all(np.isfinite(rm.tangents))
    n_err = np.max(np.abs(np.linalg.norm(rm.normals, axis=1) - 1.0))
    t_err = np.max(np.abs(np.linalg.norm(rm.tangents[:, :3], axis=1) - 1.0))
    nt_dot = np.max(np.abs(np.sum(rm.normals * rm.tangents[:, :3], axis=1)))
    w_err = np.max(np.abs(np.abs(rm.tangents[:, 3]) - 1.0))
    assert n_err < 1e-4
    assert t_err < 1e-4
    assert nt_dot < 1e-4
    assert w_err < 1e-5


def test_maxrects_uv_zero_overlap_and_world_tile_conflict() -> None:
    meshes = [make_beveled_box((0.5, 0.3, 0.4), bevel=0.02, segments=1), make_cylinder(0.2, 0.5, segments=16)]
    packed, stats = pack_meshes_uv_atlas(meshes, texture_size=512, padding_px=8)
    assert stats["chart_count"] > 6
    assert check_uv_chart_overlaps(packed) == 0
    for pm in packed:
        for f_uv in pm.corner_uvs:
            for u, v in f_uv:
                assert 0.0 <= u <= 1.0
                assert 0.0 <= v <= 1.0

    # world_tile + spatial bake conflict must be rejected by validator
    sc_tile = Scene(
        name="wall_tile",
        parts=[Part(name="wall", mesh=make_box((2.0, 2.0, 0.2)), material_slot="concrete")],
        uv_mode=UVMode.WORLD_TILE,
    )
    cs = compile_scene(sc_tile, texture_size=512)
    rep = validate_compiled_scene(cs, requested_spatial_bake=True)
    assert not rep.ok
    assert any(i.code == "UV_BAKE_CONFLICT" for i in rep.issues)

    # Allowing non-spatial tiling passes validation
    rep_ok = validate_compiled_scene(cs, requested_spatial_bake=False)
    assert rep_ok.ok


def test_bridson_poisson_disk_spacing_and_colliders() -> None:
    rng = PCG32(99)
    pts = bridson_poisson_disk_2d(1.0, 1.0, min_dist=0.15, rng=rng)
    assert len(pts) > 10
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = np.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
            assert d >= 0.15 - 1e-5

    sc = Scene(
        name="prop",
        parts=[Part(name="a", mesh=make_box((0.5, 0.5, 0.5))), Part(name="b", mesh=make_cylinder(0.2, 0.8))],
        collider_mode=ColliderMode.CONVEX_HULL,
    )
    cs = compile_scene(sc, texture_size=256)
    assert len(cs.colliders) == 1
    assert cs.colliders[0].name == "COL_prop_00"
    assert cs.colliders[0].kind == "convex_hull"
