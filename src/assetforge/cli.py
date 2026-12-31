"""AssetForge dual-layer JSON CLI (`--graph` raw DAG and `--spec` catalog specs).

Exit codes:
  0: success
  2: unknown catalog prop or node type
  3: invalid JSON or parameter schema
  4: graph/validation gate failure
  5: compute or export error
"""

from __future__ import annotations

import json
import sys
import webbrowser
from pathlib import Path
from typing import Optional

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from assetforge import __version__
from assetforge.compute.wgpu_context import probe_adapters
from assetforge.core.cooker import CookCache, CookError
from assetforge.core.graph import AssetGraph
from assetforge.core.registry import registry
from assetforge.library.catalog import compile_spec_dict
from assetforge.materials.graph import MaterialGraphError
from assetforge.pipeline import bootstrap_engine, run_build

app = typer.Typer(
    name="assetforge",
    help="Procedural 3D game asset engine CLI (raw --graph DAGs and --spec catalog props).",
    no_args_is_help=True,
)
console = Console()


def _load_graph_or_spec(spec: Optional[Path], graph: Optional[Path]) -> AssetGraph:
    if (spec is None) == (graph is None):
        console.print("[red]Error:[/red] Provide exactly one of --spec or --graph.")
        raise typer.Exit(code=3)
    target = spec if spec is not None else graph
    assert target is not None
    if not target.exists():
        console.print(f"[red]Error:[/red] File not found: {target}")
        raise typer.Exit(code=3)
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        console.print(f"[red]Invalid JSON:[/red] {exc}")
        raise typer.Exit(code=3)

    if spec is not None:
        try:
            return compile_spec_dict(raw)
        except KeyError as exc:
            console.print(f"[red]Unknown catalog prop:[/red] {exc}")
            raise typer.Exit(code=2)
        except ValidationError as exc:
            console.print(f"[red]Invalid spec schema:[/red]\n{exc}")
            raise typer.Exit(code=3)
    else:
        try:
            return AssetGraph.model_validate(raw)
        except ValidationError as exc:
            console.print(f"[red]Invalid graph schema:[/red]\n{exc}")
            raise typer.Exit(code=3)


@app.command()
def build(
    spec: Optional[Path] = typer.Option(None, "--spec", help="Path to parametric catalog spec JSON."),
    graph: Optional[Path] = typer.Option(None, "--graph", help="Path to raw AssetGraph DAG JSON."),
    out: Path = typer.Option(Path("./out/asset"), "--out", help="Output directory."),
    fmt: str = typer.Option("glb,obj", "--format", help="Comma-separated formats: glb,obj,png."),
    texture_size: Optional[int] = typer.Option(None, "--texture-size", help="Texture resolution (256, 512, 1024, 2048)."),
    seed: Optional[int] = typer.Option(None, "--seed", help="Override deterministic seed."),
    backend: str = typer.Option("auto", "--backend", help="Compute backend: auto|wgpu|warp|cpu."),
    no_preview: bool = typer.Option(False, "--no-preview", help="Skip hero preview PNG."),
    sheet: bool = typer.Option(False, "--sheet", help="Render 2x2 debug contact sheet PNG."),
    no_web_viewer: bool = typer.Option(False, "--no-web-viewer", help="Skip standalone offline HTML/WebGL2 viewer."),
    expand_instances: bool = typer.Option(False, "--expand-instances", help="Export instanced clouds as glTF child nodes instead of EXT_mesh_gpu_instancing."),
    lods: Optional[str] = typer.Option(None, "--lods", help="Comma-separated LOD triangle ratios, e.g. '1.0,0.5,0.2'."),
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable summary JSON."),
) -> None:
    """Compile, validate, bake 3D PBR atlas, export GLB/OBJ/colliders, and render previews."""
    bootstrap_engine()
    ag = _load_graph_or_spec(spec, graph)
    if expand_instances:
        ag = ag.model_copy(update={"expand_instances": True})
    if lods:
        try:
            ratios = [float(x.strip()) for x in lods.split(",") if x.strip()]
            ag = ag.model_copy(update={"lod_levels": ratios})
        except ValueError as exc:
            console.print(f"[red]Invalid --lods:[/red] {exc}")
            raise typer.Exit(code=3)
    formats = tuple(x.strip().lower() for x in fmt.split(",") if x.strip())
    try:
        res = run_build(
            ag,
            out,
            formats=formats,
            texture_size=texture_size,
            seed=seed,
            backend=backend,
            preview=not no_preview,
            sheet=sheet,
            web_viewer=not no_web_viewer,
        )
    except MaterialGraphError as exc:
        console.print(f"[red]Material error:[/red] {exc}")
        raise typer.Exit(code=3)
    except CookError as exc:
        if "Unknown node type" in str(exc):
            console.print(f"[red]Unknown node:[/red] {exc}")
            raise typer.Exit(code=2)
        console.print(f"[red]Cook error:[/red] {exc}")
        raise typer.Exit(code=4)
    except Exception as exc:
        console.print(f"[red]Build/export error:[/red] {type(exc).__name__}: {exc}")
        raise typer.Exit(code=5)

    if as_json:
        typer.echo(json.dumps(res.summary_dict(), indent=2))
    else:
        status = "[green]OK[/green]" if res.validation.ok else "[red]FAILED[/red]"
        console.print(
            f"{status} {res.name} | {res.scene.total_triangles} tris | {len(res.scene.parts)} parts | "
            f"{len(res.scene.colliders)} colliders | hash={res.geometry_hash} | "
            f"bake={res.bake_backend} | preview={res.preview_backend} | "
            f"total={res.timings_ms.get('total_ms', 0.0):.0f}ms"
        )
        for issue in res.validation.issues:
            col = "red" if issue.severity == "error" else "yellow"
            console.print(f"  [{col}]{issue.severity.upper()}[/{col}] {issue.code}: {issue.message}")
    if not res.validation.ok:
        raise typer.Exit(code=4)


@app.command(name="dump-graph")
def dump_graph(
    spec: Path = typer.Option(..., "--spec", help="Catalog spec JSON to expand into raw AssetGraph DAG."),
    out: Path = typer.Option(..., "--out", help="Output AssetGraph JSON path."),
) -> None:
    """Expand a high-level catalog `--spec` into editable raw AssetGraph JSON."""
    bootstrap_engine()
    ag = _load_graph_or_spec(spec, None)
    ag.save(out)
    console.print(f"Wrote {len(ag.nodes)} nodes and {len(ag.edges)} edges -> {out}")


@app.command()
def batch(
    spec: Optional[Path] = typer.Option(None, "--spec", help="Catalog spec JSON."),
    graph: Optional[Path] = typer.Option(None, "--graph", help="Raw AssetGraph JSON."),
    variants: int = typer.Option(5, "--variants", min=1, max=200, help="Number of seed variants."),
    out: Path = typer.Option(Path("./out/batch"), "--out", help="Output directory."),
    texture_size: int = typer.Option(512, "--texture-size", help="Texture resolution."),
    backend: str = typer.Option("auto", "--backend", help="auto|wgpu|warp|cpu."),
) -> None:
    """Generate multiple deterministic seed variants reusing a shared cook cache."""
    bootstrap_engine()
    ag = _load_graph_or_spec(spec, graph)
    shared_cache = CookCache()
    results = []
    for i in range(variants):
        v_dir = out / f"{ag.name}_v{i:03d}"
        res = run_build(
            ag,
            v_dir,
            formats=("glb",),
            texture_size=texture_size,
            seed=ag.seed + i * 17,
            backend=backend,
            preview=True,
            sheet=False,
            web_viewer=False,
            cache=shared_cache,
        )
        results.append(res.summary_dict())
        console.print(f"  variant {i:03d}: hash={res.geometry_hash} ({res.timings_ms.get('total_ms', 0):.0f}ms)")
    (out / "batch_manifest.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


@app.command()
def validate(
    spec: Optional[Path] = typer.Option(None, "--spec", help="Catalog spec JSON."),
    graph: Optional[Path] = typer.Option(None, "--graph", help="Raw AssetGraph JSON."),
    out: Path = typer.Option(Path("./out/validate_tmp"), "--out", help="Output dir for trace."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON report."),
) -> None:
    """Type-check, cook, compile, and run pre-export validation gates without baking textures."""
    bootstrap_engine()
    ag = _load_graph_or_spec(spec, graph)
    try:
        res = run_build(ag, out, dry_run_validate_only=True)
    except CookError as exc:
        if "Unknown node type" in str(exc):
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=2)
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=4)

    if as_json:
        typer.echo(json.dumps(res.summary_dict(), indent=2))
    else:
        status = "[green]VALID[/green]" if res.validation.ok else "[red]INVALID[/red]"
        console.print(f"{status} {res.name} | {res.scene.total_triangles} tris | hash={res.geometry_hash}")
        for issue in res.validation.issues:
            console.print(f"  {issue.severity.upper()} {issue.code}: {issue.message}")
    if not res.validation.ok:
        raise typer.Exit(code=4)


@app.command()
def catalog(
    as_json: bool = typer.Option(False, "--json", help="Emit complete JSON schemas for props, materials, parts, and nodes."),
) -> None:
    """List available catalog props, PBR material presets, reusable parts, and DAG nodes."""
    bootstrap_engine()
    desc = registry.describe_all()
    if as_json:
        typer.echo(json.dumps(desc, indent=2))
        return

    t = Table(title="AssetForge Catalog Props")
    t.add_column("Prop", style="cyan")
    t.add_column("Default Materials")
    t.add_column("Description")
    for name, c in desc["catalog"].items():
        t.add_row(name, ", ".join(c["default_materials"]), c["description"])
    console.print(t)

    tm = Table(title="PBR Material Presets")
    tm.add_column("Material", style="green")
    tm.add_column("Description")
    for name, m in desc["materials"].items():
        tm.add_row(name, m["description"])
    console.print(tm)
    console.print(f"[bold]Parts:[/bold] {', '.join(desc['parts'])}")
    console.print(f"[bold]Registered DAG Nodes ({len(desc['nodes'])}):[/bold] {', '.join(desc['nodes'].keys())}")


@app.command()
def view(
    glb_path: Path = typer.Argument(..., help="Path to exported .glb file."),
    web: bool = typer.Option(False, "--web", help="Open lightweight offline HTML/WebGL2 JS viewer in browser."),
) -> None:
    """Inspect a generated `.glb` in the native wgpu orbit viewer or lightweight JS/WebGL2 browser viewer."""
    if not glb_path.exists():
        console.print(f"[red]File not found:[/red] {glb_path}")
        raise typer.Exit(code=3)
    if web:
        from assetforge.preview.web_viewer import write_standalone_web_viewer

        html_p = write_standalone_web_viewer(glb_path)
        console.print(f"Wrote standalone offline JS/WebGL2 viewer -> {html_p}")
        webbrowser.open(html_p.resolve().as_uri())
        return
    try:
        from assetforge.preview.viewer import run_native_viewer

        run_native_viewer(glb_path)
    except Exception as exc:
        console.print(f"[yellow]Native viewer failed ({exc}); use --web for the offline WebGL2 browser viewer.[/yellow]")
        raise typer.Exit(code=5)


@app.command()
def doctor(
    as_json: bool = typer.Option(False, "--json", help="Emit JSON diagnostics."),
) -> None:
    """Check Python environment, wgpu GPU/Intel iGPU/WARP adapters, manifold3d, and engine registries."""
    bootstrap_engine()
    import manifold3d
    import numpy
    import wgpu

    adapters = [a.to_dict() for a in probe_adapters()]
    info = {
        "assetforge_version": __version__,
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "wgpu": wgpu.__version__,
        "manifold3d": getattr(manifold3d, "__version__", "installed"),
        "adapters": adapters,
        "catalog_count": len(registry.catalog),
        "material_count": len(registry.materials),
        "part_count": len(registry.parts),
        "node_count": len(registry.nodes),
    }
    if as_json:
        typer.echo(json.dumps(info, indent=2))
        return
    console.print(f"[bold]AssetForge {__version__}[/bold] | Python {info['python']} | NumPy {info['numpy']} | wgpu {info['wgpu']}")
    console.print(f"Registry: {info['catalog_count']} props, {info['material_count']} materials, {info['part_count']} parts, {info['node_count']} DAG nodes")
    if adapters:
        for a in adapters:
            console.print(f"  Adapter: [cyan]{a['device']}[/cyan] ({a['adapter_type']} / {a['backend_type']})")
    else:
        console.print("  [yellow]No wgpu adapters detected; CPU fallback will be used.[/yellow]")


if __name__ == "__main__":
    app()
