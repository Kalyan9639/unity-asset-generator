"""Integration tests: all 8 catalog props (default/min/max), custom --graph, --dump-graph roundtrip, GLB/OBJ reload."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import trimesh

from assetforge.core.graph import AssetGraph
from assetforge.library.catalog import compile_spec_dict
from assetforge.pipeline import bootstrap_engine, run_build

bootstrap_engine()

_REPO = Path(__file__).resolve().parents[2]
_ALL_PROPS = ["crate", "barrel", "table", "chair", "chest", "bookshelf", "door", "rock"]

_MIN_MAX_SPECS = [
    {"prop": "crate", "width_m": 0.25, "height_m": 0.25, "depth_m": 0.25, "frame_style": "corner_posts", "lid": "none"},
    {"prop": "crate", "width_m": 2.0, "height_m": 1.8, "depth_m": 1.8, "plank_count": 6},
    {"prop": "barrel", "height_m": 0.4, "top_radius_m": 0.14, "belly_radius_m": 0.18, "hoop_count": 2},
    {"prop": "barrel", "height_m": 1.8, "top_radius_m": 0.6, "belly_radius_m": 0.78, "hoop_count": 6},
    {"prop": "table", "width_m": 0.6, "depth_m": 0.4, "height_m": 0.4, "leg_style": "straight", "drawer_count": 0},
    {"prop": "table", "width_m": 2.8, "depth_m": 1.4, "height_m": 1.0, "leg_style": "turned", "drawer_count": 3},
    {"prop": "chair", "seat_width_m": 0.35, "seat_depth_m": 0.35, "seat_height_m": 0.32, "back_height_m": 0.3},
    {"prop": "chair", "seat_width_m": 0.7, "seat_depth_m": 0.65, "seat_height_m": 0.6, "back_height_m": 0.7, "leg_style": "turned"},
    {"prop": "chest", "width_m": 0.45, "height_m": 0.35, "depth_m": 0.32, "lid_curvature": 0.1},
    {"prop": "chest", "width_m": 1.8, "height_m": 1.1, "depth_m": 0.95, "lid_curvature": 1.0},
    {"prop": "bookshelf", "width_m": 0.45, "height_m": 0.9, "depth_m": 0.2, "shelf_count": 2, "book_density": 0.0},
    {"prop": "bookshelf", "width_m": 2.0, "height_m": 2.5, "depth_m": 0.55, "shelf_count": 7, "book_density": 1.0},
    {"prop": "door", "width_m": 0.6, "height_m": 1.5, "panel_count": 2, "handle_side": "left"},
    {"prop": "door", "width_m": 1.4, "height_m": 2.8, "panel_count": 6, "handle_side": "right"},
    {"prop": "rock", "size_m": 0.2, "irregularity": 0.05, "flatness": 0.0, "resolution": 16},
    {"prop": "rock", "size_m": 2.5, "irregularity": 0.8, "flatness": 0.65, "resolution": 20},
]


def _verify_glb_structure(glb_path: Path) -> dict:
    raw = glb_path.read_bytes()
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    assert magic == 0x46546C67
    assert version == 2
    assert total_len == len(raw)
    j_len, j_type = struct.unpack_from("<II", raw, 12)
    assert j_type == 0x4E4F534A
    gltf = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
    assert gltf["asset"]["version"] == "2.0"
    assert len(gltf["images"]) == 3
    mat = gltf["materials"][0]
    # Shared ORM texture reused for both metallicRoughness and occlusion
    assert mat["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"] == mat["occlusionTexture"]["index"]
    assert "TANGENT" in gltf["meshes"][0]["primitives"][0]["attributes"]
    # Reload independently via trimesh
    loaded = trimesh.load(glb_path, force="scene")
    assert len(loaded.geometry) >= 1
    assert loaded.bounds[0][1] == pytest.approx(0.0, abs=0.02)
    return gltf


@pytest.mark.parametrize("prop", _ALL_PROPS)
def test_catalog_prop_default_build_export_and_determinism(prop: str, tmp_path: Path) -> None:
    ag = compile_spec_dict({"prop": prop, "texture_size": 256}).model_copy(update={"ao_rays": 8})
    r1 = run_build(ag, tmp_path / f"{prop}_1", formats=("glb", "obj"), preview=False, sheet=False, web_viewer=True)
    assert r1.validation.ok, f"{prop} failed validation: {r1.validation.issues}"
    glb_p = Path(r1.files["glb"])
    _verify_glb_structure(glb_p)
    assert Path(r1.files["obj"]).exists()
    assert Path(r1.files["web_viewer_html"]).exists()
    assert "colliders_glb" in r1.files

    # Repeat build -> identical deterministic geometry hash
    r2 = run_build(ag, tmp_path / f"{prop}_2", formats=("glb",), preview=False, sheet=False, web_viewer=False)
    assert r1.geometry_hash == r2.geometry_hash


@pytest.mark.parametrize("spec", _MIN_MAX_SPECS)
def test_catalog_prop_parameter_extremes_validate(spec: dict, tmp_path: Path) -> None:
    ag = compile_spec_dict(spec)
    res = run_build(ag, tmp_path / spec["prop"], dry_run_validate_only=True)
    assert res.validation.ok, f"Extreme spec {spec} failed: {res.validation.issues}"


def test_dump_graph_roundtrip_identical_hash(tmp_path: Path) -> None:
    spec_raw = json.loads((_REPO / "examples" / "crate_spec.json").read_text(encoding="utf-8"))
    ag_spec = compile_spec_dict(spec_raw)
    dumped_path = tmp_path / "crate_dumped_graph.json"
    ag_spec.save(dumped_path)

    ag_loaded = AssetGraph.load(dumped_path)
    r_spec = run_build(ag_spec, tmp_path / "from_spec", dry_run_validate_only=True)
    r_graph = run_build(ag_loaded, tmp_path / "from_graph", dry_run_validate_only=True)
    assert r_spec.validation.ok
    assert r_graph.validation.ok
    assert r_spec.geometry_hash == r_graph.geometry_hash


def test_custom_freeform_graph_build_and_export(tmp_path: Path) -> None:
    ag = AssetGraph.load(_REPO / "examples" / "custom_pedestal_graph.json")
    res = run_build(ag, tmp_path / "pedestal", formats=("glb", "obj"), texture_size=512, preview=True, sheet=True, web_viewer=True)
    assert res.validation.ok, f"Custom graph failed: {res.validation.issues}"
    _verify_glb_structure(Path(res.files["glb"]))
    assert Path(res.files["preview_png"]).exists()
    assert Path(res.files["contact_sheet_png"]).exists()
    assert Path(res.files["web_viewer_html"]).exists()
