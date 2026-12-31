"""Versioned JSON DAG schema (AssetGraph IR) and node/socket metadata."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field as PydField, field_validator

from assetforge.core.types import ColliderMode, SocketType, UVMode, canonical_float

SCHEMA_VERSION = "2.0"
SUPPORTED_SCHEMA_VERSIONS = ("1.0", "2.0")


@dataclass(frozen=True)
class SocketDef:
    """Input or output socket definition on a registered node type."""

    name: str
    socket_type: SocketType
    required: bool = True
    multi: bool = False  # Allows multiple incoming edges (collected into a list)
    description: str = ""

    def model_dump(self, mode: str = "json") -> dict[str, Any]:
        return {
            "name": self.name,
            "socket_type": self.socket_type.value if mode == "json" else self.socket_type,
            "required": self.required,
            "multi": self.multi,
            "description": self.description,
        }


@dataclass(frozen=True)
class NodeDef:
    """Registered node implementation and schema."""

    type_name: str
    category: str
    description: str
    inputs: tuple[SocketDef, ...]
    outputs: tuple[SocketDef, ...]
    fn: Callable[..., dict[str, Any]]
    param_schema: dict[str, Any] = field(default_factory=dict)

    def input_map(self) -> dict[str, SocketDef]:
        return {s.name: s for s in self.inputs}

    def output_map(self) -> dict[str, SocketDef]:
        return {s.name: s for s in self.outputs}

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "type": self.type_name,
            "category": self.category,
            "description": self.description,
            "inputs": [s.model_dump(mode="json") for s in self.inputs],
            "outputs": [s.model_dump(mode="json") for s in self.outputs],
            "params": self.param_schema,
        }


class NodeSpec(BaseModel):
    """Serialized node instance inside an AssetGraph JSON document."""

    model_config = ConfigDict(extra="forbid")

    id: str = PydField(..., min_length=1)
    type: str = PydField(..., min_length=1)
    params: dict[str, Any] = PydField(default_factory=dict)
    label: str | None = None


class EdgeSpec(BaseModel):
    """Directed typed edge connecting `from_node:from_socket` -> `to_node:to_socket`."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    from_ref: str = PydField(..., alias="from")
    to_ref: str = PydField(..., alias="to")

    @field_validator("from_ref", "to_ref")
    @classmethod
    def _validate_ref(cls, v: str) -> str:
        if ":" not in v:
            raise ValueError(f"Edge endpoint must be 'node_id:socket_name', got {v!r}")
        nid, sock = v.split(":", 1)
        if not nid or not sock:
            raise ValueError(f"Invalid edge endpoint {v!r}")
        return v

    @property
    def from_node(self) -> str:
        return self.from_ref.split(":", 1)[0]

    @property
    def from_socket(self) -> str:
        return self.from_ref.split(":", 1)[1]

    @property
    def to_node(self) -> str:
        return self.to_ref.split(":", 1)[0]

    @property
    def to_socket(self) -> str:
        return self.to_ref.split(":", 1)[1]


class MaterialOverride(BaseModel):
    """Material definition referencing a built-in preset or custom MaterialGraph JSON."""

    model_config = ConfigDict(extra="forbid")

    preset: str = "aged_wood"
    params: dict[str, Any] = PydField(default_factory=dict)
    graph: dict[str, Any] | None = None  # Optional raw MaterialGraph JSON DAG


class SubgraphDef(BaseModel):
    """Reusable parameterized JSON node group invoked via `graph.call` or `graph.repeat`."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    inputs: list[str] = PydField(default_factory=list)
    outputs: list[str] = PydField(default_factory=list)
    nodes: list[NodeSpec] = PydField(default_factory=list)
    edges: list[EdgeSpec] = PydField(default_factory=list)
    default_params: dict[str, Any] = PydField(default_factory=dict)


class AssetGraph(BaseModel):
    """Top-level serializable AssetGraph JSON IR (version 2.0, auto-upgrading 1.0)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_version: str = SCHEMA_VERSION
    name: str = "asset"
    seed: int = 42
    uv_mode: UVMode = UVMode.UNIQUE_ATLAS
    uv_unwrapper: str = "auto"  # auto | smart | xatlas | analytic
    tile_size_m: float = PydField(default=1.0, gt=0.05, le=20.0)
    texture_size: int = PydField(default=1024)
    padding_px: int = PydField(default=12, ge=2, le=64)
    collider: ColliderMode = ColliderMode.BOX
    ao_rays: int = PydField(default=32, ge=0, le=256)
    max_triangles: int = PydField(default=150000, ge=100, le=2000000)
    lod_levels: list[float] = PydField(default_factory=list)
    strict_materials: bool = True
    expand_instances: bool = False
    output_node: str | None = None
    subgraphs: dict[str, SubgraphDef] = PydField(default_factory=dict)
    nodes: list[NodeSpec]
    edges: list[EdgeSpec] = PydField(default_factory=list)
    materials: dict[str, MaterialOverride] = PydField(default_factory=dict)
    metadata: dict[str, Any] = PydField(default_factory=dict)

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, v: str) -> str:
        if v not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported schema_version {v!r}; expected one of {SUPPORTED_SCHEMA_VERSIONS}"
            )
        return SCHEMA_VERSION

    @field_validator("uv_unwrapper")
    @classmethod
    def _check_uv_unwrapper(cls, v: str) -> str:
        val = str(v).lower()
        if val not in ("auto", "smart", "xatlas", "analytic"):
            raise ValueError(f"uv_unwrapper must be auto|smart|xatlas|analytic, got {v!r}")
        return val

    @field_validator("lod_levels")
    @classmethod
    def _check_lod_levels(cls, v: list[float]) -> list[float]:
        for r in v:
            if not (0.02 <= float(r) <= 1.0):
                raise ValueError(f"lod_levels entries must be in [0.02, 1.0], got {r}")
        return [float(r) for r in v]

    @field_validator("texture_size")
    @classmethod
    def _check_tex_size(cls, v: int) -> int:
        if v not in (128, 256, 512, 1024, 2048, 4096):
            raise ValueError(f"texture_size must be power-of-two in [128..4096], got {v}")
        return v

    def to_canonical_json(self) -> str:
        data = canonical_float(self.model_dump(mode="json", by_alias=True))
        return json.dumps(data, sort_keys=True, separators=(",", ":"))

    def to_pretty_json(self) -> str:
        return json.dumps(self.model_dump(mode="json", by_alias=True), indent=2)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_pretty_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> AssetGraph:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)
