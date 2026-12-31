"""10 reusable semantic procedural parts shared across builders and raw JSON graphs.

Parts: plank, leg, handle, hinge, bolt, band, lock, frame, panel, book.
"""

from __future__ import annotations

import math

import numpy as np

from assetforge.core.registry import registry
from assetforge.core.rng import PCG32
from assetforge.core.types import mat4_rotate_euler_deg, mat4_translate
from assetforge.geometry.curves import eval_catmull_rom, sweep_circle
from assetforge.geometry.editable_mesh import EditableMesh
from assetforge.geometry.primitives import make_beveled_box, make_box, make_cylinder, make_lathe
from assetforge.geometry.topology_ops import inset_faces, select_faces_by_normal


def build_plank(
    length: float = 0.8,
    height: float = 0.14,
    thickness: float = 0.032,
    bevel: float = 0.004,
    jitter_amp: float = 0.0,
    rng: PCG32 | None = None,
) -> EditableMesh:
    m = make_beveled_box((length, height, thickness), bevel=min(bevel, min(length, height, thickness) * 0.28), segments=1)
    if rng is not None and jitter_amp > 0.0:
        # Subtle organic tilt/shift so stacked planks feel handcrafted rather than laser-cut
        dz = rng.jitter(jitter_amp)
        rx = rng.jitter(jitter_amp * 40.0)
        rz = rng.jitter(jitter_amp * 15.0)
        m.apply_transform(mat4_translate(0.0, 0.0, dz) @ mat4_rotate_euler_deg(rx, 0.0, rz))
    return m


def build_leg(
    height: float = 0.72,
    width: float = 0.055,
    style: str = "tapered",
) -> EditableMesh:
    """Furniture leg resting at y=0 extending up to y=height (`straight`, `tapered`, `turned`)."""
    st = style.lower()
    if st == "turned":
        r = width * 0.55
        prof = [
            (r * 0.65, 0.0),
            (r * 0.82, height * 0.06),
            (r * 0.55, height * 0.14),
            (r * 0.78, height * 0.34),
            (r * 1.05, height * 0.52),
            (r * 0.68, height * 0.68),
            (r * 0.96, height * 0.78),
            (r * 0.96, height * 1.0),
        ]
        return make_lathe(prof, segments=16, cap_top=True, cap_bottom=True)
    if st == "tapered":
        m = make_beveled_box((width, height, width), bevel=min(0.004, width * 0.12), segments=1, base_at_zero=True)
        # Taper lower end cleanly toward 0.62x width
        t = np.clip(m.positions[:, 1] / max(height, 1e-4), 0.0, 1.0)
        scale_xz = 0.62 + t * 0.38
        m.positions[:, 0] *= scale_xz
        m.positions[:, 2] *= scale_xz
        m.invalidate_topology()
        return m
    return make_beveled_box((width, height, width), bevel=min(0.005, width * 0.12), segments=1, base_at_zero=True)


def build_handle(
    span: float = 0.16,
    projection: float = 0.055,
    tube_radius: float = 0.011,
) -> EditableMesh:
    """Curved metal pull handle swept along Catmull-Rom curve with parallel-transport frames."""
    hs = span * 0.5
    cp = np.array(
        [
            [-hs, 0.0, 0.0],
            [-hs * 0.82, 0.0, projection * 0.92],
            [0.0, 0.0, projection],
            [hs * 0.82, 0.0, projection * 0.92],
            [hs, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    path = eval_catmull_rom(cp, samples_per_seg=6)
    bar = sweep_circle(path, radius=tube_radius, radial_segments=10, cap_ends=True)
    plate_l = make_beveled_box((tube_radius * 2.8, tube_radius * 3.4, 0.008), bevel=0.0015, segments=1)
    plate_l.apply_transform(mat4_translate(-hs, 0.0, 0.004))
    plate_r = make_beveled_box((tube_radius * 2.8, tube_radius * 3.4, 0.008), bevel=0.0015, segments=1)
    plate_r.apply_transform(mat4_translate(hs, 0.0, 0.004))
    return EditableMesh.merge([bar, plate_l, plate_r])


def build_hinge(
    length: float = 0.10,
    width: float = 0.045,
    thickness: float = 0.007,
) -> EditableMesh:
    """Metal strap hinge with barrel knuckle and pin."""
    leaf_a = make_beveled_box((width, length * 0.48, thickness), bevel=0.001, segments=1)
    leaf_a.apply_transform(mat4_translate(0.0, length * 0.25, 0.0))
    leaf_b = make_beveled_box((width, length * 0.48, thickness), bevel=0.001, segments=1)
    leaf_b.apply_transform(mat4_translate(0.0, -length * 0.25, 0.0))
    knuckle = make_cylinder(radius=thickness * 1.4, height=width * 1.08, segments=10)
    knuckle.apply_transform(mat4_rotate_euler_deg(0.0, 0.0, 90.0) @ mat4_translate(0.0, 0.0, thickness * 0.6))
    return EditableMesh.merge([leaf_a, leaf_b, knuckle])


def build_bolt(
    radius: float = 0.012,
    height: float = 0.010,
    sides: int = 6,
) -> EditableMesh:
    """Hex/round fastener bolt with washer ring, base at y=0."""
    washer = make_cylinder(radius=radius * 1.35, height=height * 0.28, segments=12, base_at_zero=True)
    head = make_cylinder(radius=radius, height=height * 0.72, segments=max(6, sides), base_at_zero=True)
    head.apply_transform(mat4_translate(0.0, height * 0.28, 0.0))
    return EditableMesh.merge([washer, head])


def build_band(
    length: float = 0.82,
    width: float = 0.055,
    thickness: float = 0.009,
    bevel: float = 0.0018,
) -> EditableMesh:
    """Flat iron reinforcing strap."""
    return make_beveled_box((length, width, thickness), bevel=min(bevel, thickness * 0.28), segments=1)


def build_lock(
    width: float = 0.085,
    height: float = 0.11,
    depth: float = 0.018,
) -> EditableMesh:
    """Chest/door escutcheon plate with raised hasp clasp and keyhole recess boss."""
    plate = make_beveled_box((width, height, depth * 0.5), bevel=0.003, segments=1)
    hasp = make_beveled_box((width * 0.44, height * 0.72, depth * 0.65), bevel=0.003, segments=1)
    hasp.apply_transform(mat4_translate(0.0, height * 0.12, depth * 0.48))
    loop = make_cylinder(radius=width * 0.14, height=depth * 1.35, segments=10)
    loop.apply_transform(mat4_rotate_euler_deg(90.0, 0.0, 0.0) @ mat4_translate(0.0, -height * 0.12, depth * 0.55))
    return EditableMesh.merge([plate, hasp, loop])


def build_frame(
    width: float = 0.8,
    height: float = 0.8,
    bar_width: float = 0.06,
    depth: float = 0.05,
    bevel: float = 0.004,
) -> EditableMesh:
    """4-sided rectangular timber frame (stiles + rails), centered at origin."""
    left = make_beveled_box((bar_width, height, depth), bevel=bevel, segments=1)
    left.apply_transform(mat4_translate(-(width - bar_width) * 0.5, 0.0, 0.0))
    right = make_beveled_box((bar_width, height, depth), bevel=bevel, segments=1)
    right.apply_transform(mat4_translate((width - bar_width) * 0.5, 0.0, 0.0))
    inner_w = max(0.02, width - 2.0 * bar_width)
    top = make_beveled_box((inner_w, bar_width, depth), bevel=bevel, segments=1)
    top.apply_transform(mat4_translate(0.0, (height - bar_width) * 0.5, 0.0))
    bot = make_beveled_box((inner_w, bar_width, depth), bevel=bevel, segments=1)
    bot.apply_transform(mat4_translate(0.0, -(height - bar_width) * 0.5, 0.0))
    return EditableMesh.merge([left, right, top, bot])


def build_panel(
    width: float = 0.65,
    height: float = 0.55,
    depth: float = 0.042,
    inset_margin: float = 0.06,
    recess_depth: float = 0.014,
) -> EditableMesh:
    """Recessed decorative door/chest panel created using real topological `inset_faces`."""
    base = make_box((width, height, depth))
    fb_faces = select_faces_by_normal(base, (0.0, 0.0, 1.0), 15.0) + select_faces_by_normal(base, (0.0, 0.0, -1.0), 15.0)
    m = inset_faces(base, fb_faces, thickness=min(inset_margin, min(width, height) * 0.25), depth=-recess_depth)
    return m


def build_book(
    height: float = 0.24,
    depth: float = 0.17,
    thickness: float = 0.036,
) -> EditableMesh:
    """Book with recessed page block and overhanging spine/covers (spine faces +Z)."""
    cover_t = max(0.004, thickness * 0.13)
    # Left & right covers
    lc = make_beveled_box((cover_t, height, depth), bevel=0.001, segments=1, base_at_zero=True)
    lc.apply_transform(mat4_translate(-(thickness - cover_t) * 0.5, 0.0, 0.0))
    rc = make_beveled_box((cover_t, height, depth), bevel=0.001, segments=1, base_at_zero=True)
    rc.apply_transform(mat4_translate((thickness - cover_t) * 0.5, 0.0, 0.0))
    # Spine facing +Z
    spine = make_beveled_box((thickness, height, cover_t * 1.4), bevel=0.0015, segments=1, base_at_zero=True)
    spine.apply_transform(mat4_translate(0.0, 0.0, depth * 0.5 - cover_t * 0.7))
    # Page block slightly inset
    pw = max(0.008, thickness - 2.0 * cover_t)
    pages = make_box((pw, height * 0.96, depth * 0.92), base_at_zero=True)
    pages.apply_transform(mat4_translate(0.0, height * 0.02, -depth * 0.02))
    return EditableMesh.merge([lc, rc, spine, pages])


def register_default_parts() -> None:
    for name, fn in (
        ("plank", build_plank),
        ("leg", build_leg),
        ("handle", build_handle),
        ("hinge", build_hinge),
        ("bolt", build_bolt),
        ("band", build_band),
        ("lock", build_lock),
        ("frame", build_frame),
        ("panel", build_panel),
        ("book", build_book),
    ):
        registry.register_part(name, fn)
