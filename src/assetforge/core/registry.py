"""Unified engine registry for Nodes, Material presets, Parts, and Catalog builders."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel

from assetforge.core.graph import AssetGraph, NodeDef, SocketDef


@dataclass(frozen=True)
class MaterialDef:
    name: str
    description: str
    default_params: dict[str, Any]
    recipe_fn: Callable[..., Any]


@dataclass(frozen=True)
class CatalogDef:
    name: str
    description: str
    spec_model: type[BaseModel]
    compile_fn: Callable[[BaseModel], AssetGraph]
    default_materials: tuple[str, ...] = ()
    example_spec: dict[str, Any] = field(default_factory=dict)


class EngineRegistry:
    """Central registry powering CLI introspection, validation, and DAG execution."""

    def __init__(self) -> None:
        self.nodes: dict[str, NodeDef] = {}
        self.materials: dict[str, MaterialDef] = {}
        self.catalog: dict[str, CatalogDef] = {}
        self.parts: dict[str, Callable[..., Any]] = {}

    def register_node(
        self,
        type_name: str,
        *,
        category: str,
        description: str,
        inputs: tuple[SocketDef, ...] = (),
        outputs: tuple[SocketDef, ...] = (),
        param_schema: dict[str, Any] | None = None,
    ) -> Callable[[Callable[..., dict[str, Any]]], Callable[..., dict[str, Any]]]:
        def decorator(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
            self.nodes[type_name] = NodeDef(
                type_name=type_name,
                category=category,
                description=description,
                inputs=inputs,
                outputs=outputs,
                fn=fn,
                param_schema=param_schema or {},
            )
            return fn

        return decorator

    def register_material(self, mat_def: MaterialDef) -> None:
        self.materials[mat_def.name] = mat_def

    def register_catalog(self, cat_def: CatalogDef) -> None:
        self.catalog[cat_def.name] = cat_def

    def register_part(self, name: str, fn: Callable[..., Any]) -> None:
        self.parts[name] = fn

    def get_node(self, type_name: str) -> NodeDef:
        if type_name not in self.nodes:
            raise KeyError(f"Unknown node type: {type_name!r}")
        return self.nodes[type_name]

    def get_material(self, name: str) -> MaterialDef:
        if name not in self.materials:
            raise KeyError(f"Unknown material preset: {name!r}")
        return self.materials[name]

    def get_catalog(self, name: str) -> CatalogDef:
        if name not in self.catalog:
            raise KeyError(f"Unknown catalog prop: {name!r}")
        return self.catalog[name]

    def describe_all(self) -> dict[str, Any]:
        return {
            "catalog": {
                name: {
                    "name": c.name,
                    "description": c.description,
                    "default_materials": list(c.default_materials),
                    "example_spec": c.example_spec,
                    "schema": c.spec_model.model_json_schema(),
                }
                for name, c in sorted(self.catalog.items())
            },
            "materials": {
                name: {
                    "name": m.name,
                    "description": m.description,
                    "default_params": m.default_params,
                }
                for name, m in sorted(self.materials.items())
            },
            "parts": sorted(self.parts.keys()),
            "nodes": {
                name: n.to_metadata_dict() for name, n in sorted(self.nodes.items())
            },
        }


registry = EngineRegistry()
