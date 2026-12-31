"""Generate all 8 starter catalog props + custom pedestal DAG at 1024px with 2x2 contact sheets & benchmarks."""

from __future__ import annotations

import json
from pathlib import Path

from assetforge.core.graph import AssetGraph
from assetforge.library.catalog import compile_spec_dict
from assetforge.pipeline import bootstrap_engine, run_build


def main() -> None:
    bootstrap_engine()
    out_root = Path("showcase")
    out_root.mkdir(parents=True, exist_ok=True)
    props = ["crate", "barrel", "table", "chair", "chest", "bookshelf", "door", "rock"]
    rows: list[dict] = []

    def record(label: str, res) -> None:
        t = res.timings_ms
        row = {
            "name": label,
            "ok": res.validation.ok,
            "tris": res.scene.total_triangles,
            "verts": res.scene.total_vertices,
            "parts": len(res.scene.parts),
            "colliders": len(res.scene.colliders),
            "hash": res.geometry_hash,
            "bake_backend": res.bake_backend,
            "preview_backend": res.preview_backend,
            "peak_mb": round(res.peak_memory_mb, 1),
            **{k: round(v, 1) for k, v in t.items()},
        }
        rows.append(row)
        print(
            f"{label:15s} ok={res.validation.ok} tris={res.scene.total_triangles:5d} "
            f"parts={len(res.scene.parts):2d} bake={res.bake_backend:11s} "
            f"total={t.get('total_ms', 0):7.0f}ms surf={t.get('surface_bake_ms', 0):6.0f}ms "
            f"mat={t.get('material_ms', 0):6.0f}ms prev={t.get('preview_ms', 0):6.0f}ms "
            f"mem={res.peak_memory_mb:5.1f}MB",
            flush=True,
        )

    for p in props:
        ag = compile_spec_dict({"prop": p, "texture_size": 1024})
        res = run_build(
            ag,
            out_root / p,
            formats=("glb", "obj"),
            texture_size=1024,
            backend="auto",
            preview=True,
            sheet=True,
            web_viewer=True,
        )
        record(p, res)

    ag_ped = AssetGraph.load(Path("examples/custom_pedestal_graph.json"))
    res_ped = run_build(
        ag_ped,
        out_root / "pedestal_custom",
        formats=("glb", "obj"),
        texture_size=1024,
        backend="auto",
        preview=True,
        sheet=True,
        web_viewer=True,
    )
    record("pedestal_custom", res_ped)

    # Honest CPU fallback benchmark on crate @ 1024px (skip if --skip-cpu passed)
    import sys
    bench_file = out_root / "benchmarks.json"
    if "--skip-cpu" not in sys.argv:
        ag_cpu = compile_spec_dict({"prop": "crate", "texture_size": 1024})
        res_cpu = run_build(
            ag_cpu,
            out_root / "_bench_crate_cpu",
            formats=("glb",),
            texture_size=1024,
            backend="cpu",
            preview=True,
            sheet=False,
            web_viewer=False,
        )
        record("crate_cpu_bench", res_cpu)
    elif bench_file.exists():
        old = json.loads(bench_file.read_text(encoding="utf-8"))
        for r in old:
            if r.get("name") == "crate_cpu_bench":
                rows.append(r)

    bench_file.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved benchmarks to {bench_file}")


if __name__ == "__main__":
    main()
