"""Strict pre-export validation gates preventing corrupt or contradictory assets."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from assetforge.core.types import UVMode
from assetforge.scene.scene import CompiledScene


@dataclass
class ValidationIssue:
    severity: str  # "error" | "warning"
    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"severity": self.severity, "code": self.code, "message": self.message}


@dataclass
class ValidationReport:
    ok: bool
    issues: list[ValidationIssue] = field(default_factory=list)
    stats: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "stats": self.stats,
            "issues": [i.to_dict() for i in self.issues],
        }


def validate_compiled_scene(
    scene: CompiledScene,
    *,
    max_triangles: int = 150000,
    allow_spatial_bake_in_world_tile: bool = False,
    requested_spatial_bake: bool = True,
) -> ValidationReport:
    """Validate compiled geometry, tangents, normals, bounds, pivot, UV mode rules, and budgets."""
    issues: list[ValidationIssue] = []

    if not scene.parts and not getattr(scene, "instances", []):
        issues.append(ValidationIssue("error", "EMPTY_SCENE", "Scene contains zero parts and zero instances"))
        return ValidationReport(ok=False, issues=issues, stats={"parts": 0, "triangles": 0})

    total_tris = scene.total_triangles
    total_verts = scene.total_vertices
    if total_tris == 0:
        issues.append(ValidationIssue("error", "ZERO_TRIANGLES", "Scene contains zero triangles"))
    if total_tris > max_triangles:
        issues.append(
            ValidationIssue(
                "error",
                "TRIANGLE_BUDGET",
                f"Triangle count {total_tris} exceeds budget {max_triangles}",
            )
        )

    # Dual-mode UV rule enforcement
    if scene.uv_mode == UVMode.WORLD_TILE and requested_spatial_bake and not allow_spatial_bake_in_world_tile:
        issues.append(
            ValidationIssue(
                "error",
                "UV_BAKE_CONFLICT",
                "Cannot run spatial 3D baking (world height / geometric AO / curvature) onto overlapping "
                "world_tile UVs. Switch uv_mode to 'unique_atlas' or disable spatial baking.",
            )
        )

    max_n_err = 0.0
    max_nt_dot = 0.0
    degen_tris = 0

    for cp in scene.parts:
        m = cp.mesh
        if m.num_vertices == 0 or m.num_triangles == 0:
            issues.append(ValidationIssue("warning", "EMPTY_PART", f"Part {cp.name!r} has no triangles"))
            continue
        # NaN / Inf checks
        for arr_name, arr in (
            ("positions", m.positions),
            ("normals", m.normals),
            ("tangents", m.tangents),
            ("uvs", m.uvs),
        ):
            if not np.all(np.isfinite(arr)):
                issues.append(
                    ValidationIssue("error", "NON_FINITE", f"Part {cp.name!r} has NaN/Inf in {arr_name}")
                )

        # Index range check
        if int(np.max(m.indices)) >= m.num_vertices:
            issues.append(ValidationIssue("error", "BAD_INDEX", f"Part {cp.name!r} has out-of-range index"))

        # Unit normals
        n_lens = np.linalg.norm(m.normals, axis=1)
        err = float(np.max(np.abs(n_lens - 1.0)))
        max_n_err = max(max_n_err, err)
        if err > 1e-2:
            issues.append(
                ValidationIssue("error", "NON_UNIT_NORMAL", f"Part {cp.name!r} max normal length error={err:.4f}")
            )

        # Tangent orthogonality & handedness
        dots = np.abs(np.sum(m.normals * m.tangents[:, :3], axis=1))
        mdot = float(np.max(dots))
        max_nt_dot = max(max_nt_dot, mdot)
        if mdot > 1e-3:
            issues.append(
                ValidationIssue("error", "TANGENT_NOT_ORTHO", f"Part {cp.name!r} max |dot(N,T)|={mdot:.5f}")
            )
        w_err = float(np.max(np.abs(np.abs(m.tangents[:, 3]) - 1.0)))
        if w_err > 1e-3:
            issues.append(
                ValidationIssue("error", "TANGENT_BAD_W", f"Part {cp.name!r} tangent handedness w != ±1")
            )

        # Degenerate zero-area triangles
        p0 = m.positions[m.indices[:, 0]].astype(np.float64)
        p1 = m.positions[m.indices[:, 1]].astype(np.float64)
        p2 = m.positions[m.indices[:, 2]].astype(np.float64)
        areas2 = np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
        bad_t = int(np.sum(areas2 < 1e-11))
        degen_tris += bad_t
        if bad_t > 0:
            issues.append(
                ValidationIssue("error", "DEGENERATE_TRIS", f"Part {cp.name!r} has {bad_t} degenerate triangles")
            )

        # UV bounds in unique_atlas mode
        if scene.uv_mode == UVMode.UNIQUE_ATLAS:
            umin = float(np.min(m.uvs))
            umax = float(np.max(m.uvs))
            if umin < -1e-4 or umax > 1.0 + 1e-4:
                issues.append(
                    ValidationIssue(
                        "error",
                        "UV_OUT_OF_RANGE",
                        f"Part {cp.name!r} UVs [{umin:.4f}, {umax:.4f}] outside [0, 1] in unique_atlas mode",
                    )
                )

    if scene.uv_mode == UVMode.UNIQUE_ATLAS and scene.uv_overlap_count > 0:
        issues.append(
            ValidationIssue(
                "error",
                "UV_OVERLAP",
                f"unique_atlas mode has {scene.uv_overlap_count} overlapping UV chart bounding boxes",
            )
        )
    if scene.uv_mode == UVMode.UNIQUE_ATLAS and scene.uv_pixel_overlaps > 128:
        issues.append(
            ValidationIssue(
                "error",
                "UV_SELF_OVERLAP",
                f"unique_atlas mode has {scene.uv_pixel_overlaps} overdrawn UV interior texels (intra-chart self-overlap)",
            )
        )

    # Pivot & base resting check (base-center at Y=0 within 1mm)
    bc = scene.bounds.base_center
    if abs(float(bc[1])) > 1e-2:
        issues.append(
            ValidationIssue("warning", "PIVOT_OFFSET_Y", f"Asset min Y is {float(bc[1]):.4f}m (expected 0.0m)")
        )
    if float(np.max(scene.bounds.size)) > 200.0 or float(np.max(scene.bounds.size)) < 0.01:
        issues.append(
            ValidationIssue("warning", "UNUSUAL_SCALE", f"Unusual asset bounds size: {scene.bounds.size.tolist()}m")
        )

    ok = all(i.severity != "error" for i in issues)
    stats = {
        "parts": len(scene.parts),
        "instance_collections": len(getattr(scene, "instances", [])),
        "total_instances": sum(ci.count for ci in getattr(scene, "instances", [])),
        "vertices": total_verts,
        "triangles": total_tris,
        "instanced_triangles": getattr(scene, "instanced_triangles", total_tris),
        "colliders": len(scene.colliders),
        "uv_mode": scene.uv_mode.value,
        "uv_overlaps": scene.uv_overlap_count,
        "uv_pixel_overlaps": scene.uv_pixel_overlaps,
        "uv_stats": scene.uv_stats,
        "bounds": scene.bounds.to_dict(),
        "max_normal_err": round(max_n_err, 6),
        "max_nt_dot": round(max_nt_dot, 6),
        "degenerate_tris": degen_tris,
    }
    return ValidationReport(ok=ok, issues=issues, stats=stats)
