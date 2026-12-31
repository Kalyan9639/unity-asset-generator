"""CGA Shape Grammar Procedural Architecture (Müller et al. 2006).

Generates clean, watertight architectural structures with semantic multi-material separation:
- `build_arch_opening`: Roman/Gothic carved stone archway with plinths & keystone
- `build_stairs`: Straight, L-turn, or spiral staircase with stringers and swept handrails
- `build_roof`: Gable or hip pitched roof with overhanging eaves, fascia, and ridge beam
- `build_split_facade`: Multi-story CGA facade splitting walls into floors, bays, recessed
  mullioned windows, glass panes, cornices, quoins, and entrance doorway.
"""

from __future__ import annotations

import math

import numpy as np

from assetforge.core.types import mat4_rotate_x, mat4_rotate_y, mat4_rotate_z, mat4_translate, mat4_trs
from assetforge.geometry.boolean_ops import boolean_op
from assetforge.geometry.curves import eval_catmull_rom, sweep_circle
from assetforge.geometry.editable_mesh import EditableMesh
from assetforge.geometry.primitives import (
    make_beveled_box,
    make_box,
    make_cylinder,
    make_extrude_polygon_2d,
)


def build_arch_opening(
    *,
    width_m: float = 2.4,
    height_m: float = 2.6,
    depth_m: float = 0.72,
    opening_width_m: float = 1.15,
    spring_height_m: float = 1.45,
    style: str = "roman",  # roman | gothic
    keystone: bool = True,
) -> EditableMesh:
    """Carve a clean watertight Roman or Gothic stone archway with plinths and optional keystone."""
    w = max(0.8, float(width_m))
    h = max(1.2, float(height_m))
    d = max(0.25, float(depth_m))
    ow = min(w * 0.72, max(0.4, float(opening_width_m)))
    sh = min(h - ow * 0.55 - 0.15, max(0.5, float(spring_height_m)))

    wall = make_beveled_box((w, h, d), bevel=0.025, segments=1, base_at_zero=True)
    cut_rect = make_box((ow, sh + 0.08, d + 0.4), base_at_zero=True).transformed(mat4_translate(0.0, -0.04, 0.0))

    if style.lower() == "gothic":
        # Pointed lancet arch formed by intersection of two offset cylinders
        r_g = ow * 0.88
        dx_g = r_g - ow * 0.5
        c_left = make_cylinder(radius=r_g, height=d + 0.4, segments=28).transformed(
            mat4_translate(-dx_g, sh, 0.0) @ mat4_rotate_x(math.pi * 0.5)
        )
        c_right = make_cylinder(radius=r_g, height=d + 0.4, segments=28).transformed(
            mat4_translate(dx_g, sh, 0.0) @ mat4_rotate_x(math.pi * 0.5)
        )
        cut_top = boolean_op(c_left, c_right, op="intersection")
    else:
        cut_top = make_cylinder(radius=ow * 0.5, height=d + 0.4, segments=28).transformed(
            mat4_translate(0.0, sh, 0.0) @ mat4_rotate_x(math.pi * 0.5)
        )

    arch = boolean_op(boolean_op(wall, cut_rect, op="difference"), cut_top, op="difference")

    pieces = [arch]
    # Add stone pier plinths & impost blocks flanking the opening for architectural polish
    pier_w = (w - ow) * 0.5
    for side in (-1.0, 1.0):
        px = side * (ow * 0.5 + pier_w * 0.5)
        plinth = make_beveled_box((pier_w + 0.08, 0.16, d + 0.10), bevel=0.015, segments=1, base_at_zero=True).transformed(
            mat4_translate(px, 0.0, 0.0)
        )
        impost = make_beveled_box((pier_w + 0.07, 0.09, d + 0.08), bevel=0.012, segments=1).transformed(
            mat4_translate(px, sh, 0.0)
        )
        pieces.extend([plinth, impost])

    # Top cornice molding
    cornice = make_beveled_box((w + 0.12, 0.12, d + 0.12), bevel=0.016, segments=1).transformed(
        mat4_translate(0.0, h - 0.04, 0.0)
    )
    pieces.append(cornice)

    if keystone:
        arch_apex_y = sh + (math.sqrt(max(0.01, (ow * 0.88) ** 2 - (ow * 0.38) ** 2)) if style.lower() == "gothic" else ow * 0.5)
        ks = make_beveled_box((0.18, 0.24, d + 0.07), bevel=0.012, segments=1).transformed(
            mat4_translate(0.0, min(h - 0.18, arch_apex_y + 0.06), 0.0)
        )
        pieces.append(ks)

    return EditableMesh.merge(pieces)


def build_stairs(
    *,
    width_m: float = 1.2,
    total_height_m: float = 2.6,
    step_count: int = 12,
    step_depth_m: float = 0.28,
    style: str = "straight",  # straight | spiral
    handrail: bool = True,
) -> EditableMesh:
    """Generate a straight or spiral staircase with beveled treads, stringers, and swept handrail."""
    n = max(3, min(48, int(step_count)))
    w = max(0.5, float(width_m))
    h = max(0.5, float(total_height_m))
    sd = max(0.18, float(step_depth_m))
    rise = h / float(n)
    pieces: list[EditableMesh] = []

    if style.lower() == "spiral":
        core_r = max(0.12, w * 0.14)
        pieces.append(make_cylinder(radius=core_r, height=h + 0.85, segments=18, base_at_zero=True))
        rail_pts = []
        for i in range(n):
            ang = i * (math.pi * 2.0 / max(12, n)) * 1.15
            y = (i + 1) * rise
            tread = make_beveled_box((w, max(0.045, rise * 0.32), sd * 1.15), bevel=0.008, segments=1).transformed(
                mat4_rotate_y(ang) @ mat4_translate(core_r + w * 0.45, y - rise * 0.16, 0.0)
            )
            pieces.append(tread)
            r_out = core_r + w * 0.92
            rail_pts.append([math.cos(ang) * r_out, y + 0.85, -math.sin(ang) * r_out])
            if handrail:
                post = make_cylinder(radius=0.018, height=0.85, segments=8, base_at_zero=True).transformed(
                    mat4_translate(math.cos(ang) * r_out, y, -math.sin(ang) * r_out)
                )
                pieces.append(post)
        if handrail and len(rail_pts) >= 2:
            path = eval_catmull_rom(np.asarray(rail_pts, dtype=np.float32), samples_per_seg=4)
            pieces.append(sweep_circle(path, radius=0.026, radial_segments=10))
        return EditableMesh.merge(pieces)

    # Straight staircase with solid stepped carriage & side stringers
    for i in range(n):
        y_top = (i + 1) * rise
        z_ctr = i * sd
        # Treads overhang slightly
        tread = make_beveled_box((w, 0.045, sd + 0.03), bevel=0.006, segments=1).transformed(
            mat4_translate(0.0, y_top - 0.0225, z_ctr)
        )
        riser = make_beveled_box((w - 0.02, rise, sd), bevel=0.005, segments=1).transformed(
            mat4_translate(0.0, y_top - rise * 0.5 - 0.02, z_ctr + 0.01)
        )
        pieces.extend([tread, riser])

    if handrail:
        for side in (-1.0, 1.0):
            rx = side * (w * 0.46)
            rail_pts = [[rx, rise + 0.88, 0.0], [rx, h * 0.5 + 0.88, (n - 1) * sd * 0.5], [rx, h + 0.88, (n - 1) * sd]]
            path = eval_catmull_rom(np.asarray(rail_pts, dtype=np.float32), samples_per_seg=6)
            pieces.append(sweep_circle(path, radius=0.025, radial_segments=10))
            for pi in range(0, n, max(1, n // 4)):
                py = (pi + 1) * rise
                pz = pi * sd
                pieces.append(
                    make_cylinder(radius=0.018, height=0.88, segments=8, base_at_zero=True).transformed(
                        mat4_translate(rx, py, pz)
                    )
                )
            pieces.append(
                make_cylinder(radius=0.022, height=0.90, segments=8, base_at_zero=True).transformed(
                    mat4_translate(rx, h, (n - 1) * sd)
                )
            )
    return EditableMesh.merge(pieces)


def build_roof(
    *,
    width_m: float = 5.2,
    depth_m: float = 4.2,
    height_m: float = 1.6,
    overhang_m: float = 0.28,
    thickness_m: float = 0.14,
    style: str = "gable",  # gable | hip
) -> tuple[EditableMesh, EditableMesh]:
    """Build a pitched gable or hip roof returning (roof_slabs_mesh, gable_infill_mesh)."""
    w = max(1.0, float(width_m))
    d = max(1.0, float(depth_m))
    rh = max(0.35, float(height_m))
    ov = max(0.05, float(overhang_m))
    th = max(0.06, float(thickness_m))

    half_d = d * 0.5 + ov
    slope_len = math.hypot(half_d, rh)
    pitch = math.atan2(rh, half_d)
    roof_w = w + ov * 2.0

    roof_pieces: list[EditableMesh] = []
    # Two pitched roof slopes (ridge runs along X)
    for side in (-1.0, 1.0):
        ang = side * pitch
        cx = 0.0
        cy = rh * 0.5 + th * 0.35
        cz = side * (half_d * 0.5)
        slab = make_beveled_box((roof_w, th, slope_len + 0.08), bevel=0.016, segments=1).transformed(
            mat4_translate(cx, cy, cz) @ mat4_rotate_x(ang)
        )
        roof_pieces.append(slab)

    # Ridge cap beam along top apex
    ridge = make_beveled_box((roof_w + 0.06, th * 1.15, th * 1.35), bevel=0.016, segments=1).transformed(
        mat4_translate(0.0, rh + th * 0.45, 0.0)
    )
    roof_pieces.append(ridge)

    # Gable end triangular wall infills at x = ±w/2
    infill_pieces: list[EditableMesh] = []
    if style.lower() == "gable":
        # Extruded triangle along X (use XY polygon rotated 90 deg around Y)
        tri_poly = [(-d * 0.5, 0.0), (d * 0.5, 0.0), (0.0, rh)]
        for side in (-1.0, 1.0):
            gable = make_extrude_polygon_2d(tri_poly, depth=0.24, centered=True).transformed(
                mat4_translate(side * (w * 0.5 - 0.12), 0.0, 0.0) @ mat4_rotate_y(math.pi * 0.5)
            )
            infill_pieces.append(gable)

    return EditableMesh.merge(roof_pieces), (
        EditableMesh.merge(infill_pieces) if infill_pieces else EditableMesh(positions=np.zeros((0, 3), dtype=np.float32), faces=[])
    )


def build_cga_building(
    *,
    width_m: float = 5.4,
    depth_m: float = 4.2,
    floors: int = 2,
    floor_height_m: float = 2.45,
    bays_x: int = 3,
    bays_z: int = 2,
    roof_height_m: float = 1.65,
    chimney: bool = True,
) -> dict[str, EditableMesh]:
    """CGA shape-grammar procedural building emitting separated semantic material meshes.

    Returns dict with keys: `walls`, `plinth`, `trim`, `glass`, `roof`, `door`.
    """
    w = max(2.6, float(width_m))
    d = max(2.4, float(depth_m))
    fl = max(1, min(4, int(floors)))
    fh = max(2.0, float(floor_height_m))
    bx = max(2, min(6, int(bays_x)))
    bz = max(1, min(4, int(bays_z)))
    total_h = fl * fh
    wall_t = 0.28

    plinth_h = 0.34
    plinth = make_beveled_box((w + 0.16, plinth_h, d + 0.16), bevel=0.02, segments=1, base_at_zero=True)

    # Start with main masonry mass and carve recessed window/door alcoves via watertight boolean!
    body = make_box((w, total_h, d), base_at_zero=True).transformed(mat4_translate(0.0, plinth_h, 0.0))
    cutters: list[EditableMesh] = []
    trim_parts: list[EditableMesh] = []
    glass_parts: list[EditableMesh] = []
    door_parts: list[EditableMesh] = []

    win_w = min(0.86, (w / bx) * 0.46)
    win_h = min(1.18, fh * 0.48)
    recess = 0.15

    # Front (+Z) and Back (-Z) facades split by floor -> bays_x
    for z_sign in (1.0, -1.0):
        z_surf = z_sign * (d * 0.5)
        for fi in range(fl):
            fy0 = plinth_h + fi * fh
            # Horizontal floor stringcourse cornice
            if fi > 0:
                trim_parts.append(
                    make_beveled_box((w + 0.14, 0.10, d + 0.14), bevel=0.014, segments=1).transformed(
                        mat4_translate(0.0, fy0, 0.0)
                    )
                )
            for bi in range(bx):
                cx = -w * 0.5 + (bi + 0.5) * (w / bx)
                is_door = (z_sign > 0 and fi == 0 and bi == bx // 2)
                if is_door:
                    dw = min(1.05, (w / bx) * 0.56)
                    dh = min(2.05, fh * 0.84)
                    cutters.append(
                        make_box((dw, dh, recess * 2.0)).transformed(
                            mat4_translate(cx, fy0 + dh * 0.5, z_surf)
                        )
                    )
                    # Stone doorway surround + wooden door slab
                    door_parts.append(
                        make_beveled_box((dw - 0.06, dh - 0.04, 0.07), bevel=0.008, segments=1).transformed(
                            mat4_translate(cx, fy0 + dh * 0.5, z_surf - z_sign * (recess - 0.04))
                        )
                    )
                    trim_parts.append(
                        make_beveled_box((dw + 0.18, 0.11, 0.18), bevel=0.014, segments=1).transformed(
                            mat4_translate(cx, fy0 + dh + 0.055, z_surf + z_sign * 0.03)
                        )
                    )
                    # Doorstep
                    trim_parts.append(
                        make_beveled_box((dw + 0.34, 0.16, 0.42), bevel=0.016, segments=1, base_at_zero=True).transformed(
                            mat4_translate(cx, 0.0, z_surf + z_sign * 0.22)
                        )
                    )
                else:
                    wy = fy0 + fh * 0.54
                    cutters.append(
                        make_box((win_w, win_h, recess * 2.0)).transformed(
                            mat4_translate(cx, wy, z_surf)
                        )
                    )
                    # Sill + header lintel + window frame + cross mullions
                    trim_parts.append(
                        make_beveled_box((win_w + 0.14, 0.07, 0.18), bevel=0.01, segments=1).transformed(
                            mat4_translate(cx, wy - win_h * 0.5 - 0.03, z_surf + z_sign * 0.03)
                        )
                    )
                    trim_parts.append(
                        make_beveled_box((win_w + 0.14, 0.09, 0.16), bevel=0.01, segments=1).transformed(
                            mat4_translate(cx, wy + win_h * 0.5 + 0.04, z_surf + z_sign * 0.02)
                        )
                    )
                    gz = z_surf - z_sign * (recess - 0.03)
                    # Cross mullions
                    trim_parts.append(
                        make_box((0.045, win_h, 0.05)).transformed(mat4_translate(cx, wy, gz + z_sign * 0.015))
                    )
                    trim_parts.append(
                        make_box((win_w, 0.045, 0.05)).transformed(mat4_translate(cx, wy, gz + z_sign * 0.015))
                    )
                    glass_parts.append(
                        make_box((win_w - 0.04, win_h - 0.04, 0.02)).transformed(mat4_translate(cx, wy, gz))
                    )
                    # Dark interior room backing recessed directly behind glass so brick never shows through!
                    door_parts.append(
                        make_box((win_w - 0.02, win_h - 0.02, 0.015)).transformed(
                            mat4_translate(cx, wy, gz - z_sign * 0.028)
                        )
                    )

    # Side (±X) facades split by floor -> bays_z
    for x_sign in (-1.0, 1.0):
        x_surf = x_sign * (w * 0.5)
        for fi in range(fl):
            fy0 = plinth_h + fi * fh
            for bi in range(bz):
                cz = -d * 0.5 + (bi + 0.5) * (d / bz)
                wy = fy0 + fh * 0.54
                cutters.append(
                    make_box((recess * 2.0, win_h, win_w)).transformed(
                        mat4_translate(x_surf, wy, cz)
                    )
                )
                trim_parts.append(
                    make_beveled_box((0.18, 0.07, win_w + 0.14), bevel=0.01, segments=1).transformed(
                        mat4_translate(x_surf + x_sign * 0.03, wy - win_h * 0.5 - 0.03, cz)
                    )
                )
                trim_parts.append(
                    make_beveled_box((0.16, 0.09, win_w + 0.14), bevel=0.01, segments=1).transformed(
                        mat4_translate(x_surf + x_sign * 0.02, wy + win_h * 0.5 + 0.04, cz)
                    )
                )
                gx = x_surf - x_sign * (recess - 0.03)
                trim_parts.append(make_box((0.05, win_h, 0.045)).transformed(mat4_translate(gx + x_sign * 0.015, wy, cz)))
                trim_parts.append(make_box((0.05, 0.045, win_w)).transformed(mat4_translate(gx + x_sign * 0.015, wy, cz)))
                glass_parts.append(make_box((0.02, win_h - 0.04, win_w - 0.04)).transformed(mat4_translate(gx, wy, cz)))
                door_parts.append(make_box((0.015, win_h - 0.02, win_w - 0.02)).transformed(mat4_translate(gx - x_sign * 0.028, wy, cz)))

    # Corner stone pilasters/quoins framing the building silhouette cleanly
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            trim_parts.append(
                make_beveled_box((0.20, total_h, 0.20), bevel=0.015, segments=1, base_at_zero=True).transformed(
                    mat4_translate(sx * (w * 0.5 - 0.06), plinth_h, sz * (d * 0.5 - 0.06))
                )
            )

    # Execute single merged CSG boolean difference carving all window/door recesses cleanly!
    walls = boolean_op(body, EditableMesh.merge(cutters), op="difference") if cutters else body

    # Pitched gable roof + gable wall triangles merged cleanly with walls
    roof_y = plinth_h + total_h
    roof_slabs, gable_infill = build_roof(width_m=w, depth_m=d, height_m=roof_height_m, overhang_m=0.32, style="gable")
    roof_slabs.apply_transform(mat4_translate(0.0, roof_y, 0.0))
    if gable_infill.num_faces > 0:
        gable_infill.apply_transform(mat4_translate(0.0, roof_y, 0.0))
        walls = EditableMesh.merge([walls, gable_infill])

    if chimney:
        ch_h = roof_height_m + 0.85
        ch = make_beveled_box((0.62, ch_h, 0.62), bevel=0.018, segments=1, base_at_zero=True).transformed(
            mat4_translate(w * 0.28, roof_y - 0.15, -d * 0.22)
        )
        ch_cap = make_beveled_box((0.76, 0.10, 0.76), bevel=0.014, segments=1).transformed(
            mat4_translate(w * 0.28, roof_y - 0.15 + ch_h, -d * 0.22)
        )
        plinth = EditableMesh.merge([plinth, ch, ch_cap])

    return {
        "walls": walls,
        "plinth": plinth,
        "trim": EditableMesh.merge(trim_parts) if trim_parts else make_box((0.1, 0.1, 0.1)),
        "glass": EditableMesh.merge(glass_parts) if glass_parts else make_box((0.1, 0.1, 0.1)),
        "roof": roof_slabs,
        "door": EditableMesh.merge(door_parts) if door_parts else make_box((0.1, 0.1, 0.1)),
    }
