"""Lazy Field AST evaluated on demand over explicit geometry domains.

Inspired by Blender Geometry Nodes Fields: fields are pure expressions until a
consumer node (e.g., displacement, selection, scatter density) supplies a domain
context containing positions, normals, and named attributes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FieldContext:
    """Domain data passed to Field.evaluate()."""

    positions: np.ndarray  # float32 (N, 3)
    normals: np.ndarray | None = None  # float32 (N, 3)
    attributes: dict[str, np.ndarray] | None = None
    seed: int = 42

    @property
    def count(self) -> int:
        return int(self.positions.shape[0])


def _hash3(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic integer hash returning float32 in [0, 1]."""
    s_term = np.uint32(((seed & 0xFFFFFFFF) * 1274126177) & 0xFFFFFFFF)
    with np.errstate(over="ignore"):
        h = (
            ix.astype(np.uint32) * np.uint32(374761393)
            + iy.astype(np.uint32) * np.uint32(668265263)
            + iz.astype(np.uint32) * np.uint32(2147483647)
            + s_term
        )
        h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
        h = h ^ (h >> np.uint32(16))
    return (h.astype(np.float32) * (1.0 / 4294967296.0)).astype(np.float32)


def value_noise_3d(pts: np.ndarray, scale: float = 1.0, seed: int = 42) -> np.ndarray:
    """Vectorized 3D smooth value noise in [0, 1] matching deterministic hash."""
    p = pts.astype(np.float32) * np.float32(scale)
    pf = np.floor(p)
    f = p - pf
    u = f * f * (3.0 - 2.0 * f)
    ix = pf[:, 0].astype(np.int32)
    iy = pf[:, 1].astype(np.int32)
    iz = pf[:, 2].astype(np.int32)

    c000 = _hash3(ix, iy, iz, seed)
    c100 = _hash3(ix + 1, iy, iz, seed)
    c010 = _hash3(ix, iy + 1, iz, seed)
    c110 = _hash3(ix + 1, iy + 1, iz, seed)
    c001 = _hash3(ix, iy, iz + 1, seed)
    c101 = _hash3(ix + 1, iy, iz + 1, seed)
    c011 = _hash3(ix, iy + 1, iz + 1, seed)
    c111 = _hash3(ix + 1, iy + 1, iz + 1, seed)

    x00 = c000 + u[:, 0] * (c100 - c000)
    x10 = c010 + u[:, 0] * (c110 - c010)
    x01 = c001 + u[:, 0] * (c101 - c001)
    x11 = c011 + u[:, 0] * (c111 - c011)
    y0 = x00 + u[:, 1] * (x10 - x00)
    y1 = x01 + u[:, 1] * (x11 - x01)
    return (y0 + u[:, 2] * (y1 - y0)).astype(np.float32)


def fbm_3d(
    pts: np.ndarray,
    scale: float = 1.0,
    octaves: int = 4,
    lacunarity: float = 2.03,
    gain: float = 0.5,
    seed: int = 42,
) -> np.ndarray:
    """Multi-octave 3D fractional Brownian motion in [-1, 1] centered around 0."""
    out = np.zeros(pts.shape[0], dtype=np.float32)
    amp = 1.0
    freq = scale
    norm = 0.0
    for i in range(max(1, octaves)):
        n = value_noise_3d(pts, scale=freq, seed=seed + i * 1013) * 2.0 - 1.0
        out += n * np.float32(amp)
        norm += amp
        freq *= lacunarity
        amp *= gain
    return (out / max(norm, 1e-6)).astype(np.float32)


def ridged_3d(
    pts: np.ndarray,
    scale: float = 1.0,
    octaves: int = 4,
    lacunarity: float = 2.05,
    gain: float = 0.5,
    sharpness: float = 1.8,
    seed: int = 42,
) -> np.ndarray:
    """Multi-octave 3D ridged multifractal noise in [0, 1] for mountains, cliffs, and cracks."""
    out = np.zeros(pts.shape[0], dtype=np.float32)
    amp = 1.0
    freq = scale
    norm = 0.0
    weight = np.ones(pts.shape[0], dtype=np.float32)
    for i in range(max(1, octaves)):
        n = value_noise_3d(pts, scale=freq, seed=seed + i * 1619) * 2.0 - 1.0
        ridge = np.power(np.clip(1.0 - np.abs(n), 0.0, 1.0), np.float32(sharpness))
        ridge *= weight
        weight = np.clip(ridge * 1.8, 0.15, 1.0)
        out += ridge * np.float32(amp)
        norm += amp
        freq *= lacunarity
        amp *= gain
    return np.clip(out / max(norm, 1e-6), 0.0, 1.0).astype(np.float32)


def voronoi_3d(
    pts: np.ndarray,
    scale: float = 1.0,
    mode: str = "f1",
    jitter: float = 0.85,
    seed: int = 42,
) -> np.ndarray:
    """Vectorized 3D Worley/Voronoi noise returning F1, F2-F1 edge distance, or cell ID in [0, 1]."""
    p = pts.astype(np.float32) * np.float32(scale)
    cell = np.floor(p).astype(np.int32)
    n = p.shape[0]
    d1 = np.full(n, 1e9, dtype=np.float32)
    d2 = np.full(n, 1e9, dtype=np.float32)
    cid = np.zeros(n, dtype=np.float32)
    jit = np.float32(np.clip(jitter, 0.0, 1.0))

    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                cx = cell[:, 0] + dx
                cy = cell[:, 1] + dy
                cz = cell[:, 2] + dz
                rx = _hash3(cx, cy, cz, seed + 17)
                ry = _hash3(cx, cy, cz, seed + 53)
                rz = _hash3(cx, cy, cz, seed + 97)
                fp_x = cx.astype(np.float32) + 0.5 + (rx - 0.5) * jit
                fp_y = cy.astype(np.float32) + 0.5 + (ry - 0.5) * jit
                fp_z = cz.astype(np.float32) + 0.5 + (rz - 0.5) * jit
                vx = fp_x - p[:, 0]
                vy = fp_y - p[:, 1]
                vz = fp_z - p[:, 2]
                dist2 = vx * vx + vy * vy + vz * vz
                closer1 = dist2 < d1
                between = (~closer1) & (dist2 < d2)
                d2 = np.where(closer1, d1, np.where(between, dist2, d2))
                d1 = np.where(closer1, dist2, d1)
                cid = np.where(closer1, _hash3(cx, cy, cz, seed + 211), cid)

    m = mode.lower()
    if m == "cell_id" or m == "cell":
        return cid.astype(np.float32)
    s1 = np.sqrt(np.maximum(d1, 0.0))
    if m in ("f2_minus_f1", "edge", "cracks"):
        s2 = np.sqrt(np.maximum(d2, 0.0))
        return np.clip(s2 - s1, 0.0, 1.5).astype(np.float32)
    return np.clip(s1, 0.0, 1.5).astype(np.float32)


class Field(ABC):
    """Base class for lazy domain-evaluated mathematical fields."""

    @abstractmethod
    def evaluate(self, ctx: FieldContext) -> np.ndarray:
        """Evaluate field returning shape (N,) or (N, 3) float32 array."""


@dataclass(frozen=True)
class ConstantField(Field):
    value: float

    def evaluate(self, ctx: FieldContext) -> np.ndarray:
        return np.full(ctx.count, self.value, dtype=np.float32)


@dataclass(frozen=True)
class PositionField(Field):
    axis: str | None = None  # None -> (N,3), or "x"|"y"|"z" -> (N,)

    def evaluate(self, ctx: FieldContext) -> np.ndarray:
        if self.axis is None:
            return ctx.positions.astype(np.float32, copy=True)
        idx = {"x": 0, "y": 1, "z": 2}[self.axis.lower()]
        return ctx.positions[:, idx].astype(np.float32, copy=True)


@dataclass(frozen=True)
class NormalField(Field):
    axis: str | None = None

    def evaluate(self, ctx: FieldContext) -> np.ndarray:
        nrm = ctx.normals if ctx.normals is not None else np.tile([0.0, 1.0, 0.0], (ctx.count, 1)).astype(np.float32)
        if self.axis is None:
            return nrm.astype(np.float32, copy=True)
        idx = {"x": 0, "y": 1, "z": 2}[self.axis.lower()]
        return nrm[:, idx].astype(np.float32, copy=True)


@dataclass(frozen=True)
class AttributeField(Field):
    name: str
    default: float = 0.0

    def evaluate(self, ctx: FieldContext) -> np.ndarray:
        if ctx.attributes and self.name in ctx.attributes:
            return ctx.attributes[self.name].astype(np.float32, copy=True)
        return np.full(ctx.count, self.default, dtype=np.float32)


@dataclass(frozen=True)
class Noise3DField(Field):
    scale: float = 2.0
    octaves: int = 4
    lacunarity: float = 2.03
    gain: float = 0.5
    seed_offset: int = 0

    def evaluate(self, ctx: FieldContext) -> np.ndarray:
        return fbm_3d(
            ctx.positions,
            scale=self.scale,
            octaves=self.octaves,
            lacunarity=self.lacunarity,
            gain=self.gain,
            seed=ctx.seed + self.seed_offset,
        )


@dataclass(frozen=True)
class MathField(Field):
    op: str  # add, sub, mul, div, pow, abs, sin, cos, min, max, clamp01
    a: Field
    b: Field | None = None

    def evaluate(self, ctx: FieldContext) -> np.ndarray:
        va = self.a.evaluate(ctx)
        if self.op == "abs":
            return np.abs(va).astype(np.float32)
        if self.op == "sin":
            return np.sin(va).astype(np.float32)
        if self.op == "cos":
            return np.cos(va).astype(np.float32)
        if self.op == "clamp01":
            return np.clip(va, 0.0, 1.0).astype(np.float32)
        vb = self.b.evaluate(ctx) if self.b is not None else np.zeros_like(va)
        if self.op == "add":
            return (va + vb).astype(np.float32)
        if self.op == "sub":
            return (va - vb).astype(np.float32)
        if self.op == "mul":
            return (va * vb).astype(np.float32)
        if self.op == "div":
            return (va / np.where(np.abs(vb) > 1e-6, vb, 1.0)).astype(np.float32)
        if self.op == "pow":
            return np.power(np.maximum(va, 0.0), vb).astype(np.float32)
        if self.op == "min":
            return np.minimum(va, vb).astype(np.float32)
        if self.op == "max":
            return np.maximum(va, vb).astype(np.float32)
        raise ValueError(f"Unsupported MathField op: {self.op}")


@dataclass(frozen=True)
class MapRangeField(Field):
    source: Field
    from_min: float = 0.0
    from_max: float = 1.0
    to_min: float = 0.0
    to_max: float = 1.0
    clamp: bool = True

    def evaluate(self, ctx: FieldContext) -> np.ndarray:
        v = self.source.evaluate(ctx)
        span = self.from_max - self.from_min
        t = (v - self.from_min) / (span if abs(span) > 1e-8 else 1.0)
        if self.clamp:
            t = np.clip(t, 0.0, 1.0)
        return (self.to_min + t * (self.to_max - self.to_min)).astype(np.float32)


@dataclass(frozen=True)
class CompareField(Field):
    source: Field
    op: str  # gt, ge, lt, le, abs_lt
    threshold: float = 0.0

    def evaluate(self, ctx: FieldContext) -> np.ndarray:
        v = self.source.evaluate(ctx)
        if self.op == "gt":
            return (v > self.threshold).astype(np.float32)
        if self.op == "ge":
            return (v >= self.threshold).astype(np.float32)
        if self.op == "lt":
            return (v < self.threshold).astype(np.float32)
        if self.op == "le":
            return (v <= self.threshold).astype(np.float32)
        if self.op == "abs_lt":
            return (np.abs(v) < self.threshold).astype(np.float32)
        raise ValueError(f"Unsupported CompareField op: {self.op}")


@dataclass(frozen=True)
class ColorRampField(Field):
    source: Field
    stops: tuple[tuple[float, float], ...]  # (pos, value) sorted

    def evaluate(self, ctx: FieldContext) -> np.ndarray:
        v = self.source.evaluate(ctx)
        xs = np.array([s[0] for s in self.stops], dtype=np.float32)
        ys = np.array([s[1] for s in self.stops], dtype=np.float32)
        return np.interp(v, xs, ys).astype(np.float32)


@dataclass(frozen=True)
class SlopeField(Field):
    """Surface slope in [0, 1]: 0.0 = flat upward (+Y), 1.0 = vertical or overhanging."""

    up_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)

    def evaluate(self, ctx: FieldContext) -> np.ndarray:
        if ctx.normals is None:
            return np.zeros(ctx.count, dtype=np.float32)
        up = np.asarray(self.up_axis, dtype=np.float32)
        up = up / max(float(np.linalg.norm(up)), 1e-8)
        dots = np.sum(ctx.normals.astype(np.float32) * up[None, :], axis=1)
        return np.clip(1.0 - np.clip(dots, 0.0, 1.0), 0.0, 1.0).astype(np.float32)


@dataclass(frozen=True)
class RidgedMultifractalField(Field):
    scale: float = 2.0
    octaves: int = 4
    lacunarity: float = 2.05
    gain: float = 0.5
    sharpness: float = 1.8
    seed_offset: int = 0

    def evaluate(self, ctx: FieldContext) -> np.ndarray:
        return ridged_3d(
            ctx.positions,
            scale=self.scale,
            octaves=self.octaves,
            lacunarity=self.lacunarity,
            gain=self.gain,
            sharpness=self.sharpness,
            seed=ctx.seed + self.seed_offset,
        )


@dataclass(frozen=True)
class VoronoiField(Field):
    scale: float = 2.0
    mode: str = "f1"  # f1 | f2_minus_f1 | cell_id
    jitter: float = 0.85
    seed_offset: int = 0

    def evaluate(self, ctx: FieldContext) -> np.ndarray:
        return voronoi_3d(
            ctx.positions,
            scale=self.scale,
            mode=self.mode,
            jitter=self.jitter,
            seed=ctx.seed + self.seed_offset,
        )


@dataclass(frozen=True)
class DistanceField(Field):
    """Euclidean distance from point, XZ radial axis, or plane."""

    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mode: str = "point"  # point | radial_xz | plane_y

    def evaluate(self, ctx: FieldContext) -> np.ndarray:
        o = np.asarray(self.origin, dtype=np.float32)
        d = ctx.positions.astype(np.float32) - o[None, :]
        m = self.mode.lower()
        if m == "radial_xz":
            return np.sqrt(d[:, 0] ** 2 + d[:, 2] ** 2).astype(np.float32)
        if m == "plane_y":
            return np.abs(d[:, 1]).astype(np.float32)
        return np.linalg.norm(d, axis=1).astype(np.float32)


@dataclass(frozen=True)
class MixField(Field):
    a: Field
    b: Field
    t: Field

    def evaluate(self, ctx: FieldContext) -> np.ndarray:
        va = self.a.evaluate(ctx)
        vb = self.b.evaluate(ctx)
        vt = np.clip(self.t.evaluate(ctx), 0.0, 1.0)
        if va.ndim == 2 and vt.ndim == 1:
            vt = vt[:, None]
        return (va * (1.0 - vt) + vb * vt).astype(np.float32)


@dataclass(frozen=True)
class SmoothstepField(Field):
    source: Field
    edge0: float = 0.0
    edge1: float = 1.0

    def evaluate(self, ctx: FieldContext) -> np.ndarray:
        v = self.source.evaluate(ctx)
        span = self.edge1 - self.edge0
        t = np.clip((v - self.edge0) / (span if abs(span) > 1e-8 else 1.0), 0.0, 1.0)
        return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def field_from_spec(spec: dict[str, Any] | float | int | Field) -> Field:
    """Deserialize a JSON field dict (or constant/Field) into a live Field AST."""
    if isinstance(spec, Field):
        return spec
    if isinstance(spec, (int, float)):
        return ConstantField(float(spec))
    kind = str(spec.get("type", "")).lower()
    if kind == "constant":
        return ConstantField(float(spec["value"]))
    if kind == "position":
        return PositionField(axis=spec.get("axis"))
    if kind == "normal":
        return NormalField(axis=spec.get("axis"))
    if kind == "attribute":
        return AttributeField(name=str(spec["name"]), default=float(spec.get("default", 0.0)))
    if kind == "noise3d":
        return Noise3DField(
            scale=float(spec.get("scale", 2.0)),
            octaves=int(spec.get("octaves", 4)),
            lacunarity=float(spec.get("lacunarity", 2.03)),
            gain=float(spec.get("gain", 0.5)),
            seed_offset=int(spec.get("seed_offset", 0)),
        )
    if kind == "math":
        b = field_from_spec(spec["b"]) if "b" in spec and spec["b"] is not None else None
        return MathField(op=str(spec["op"]), a=field_from_spec(spec["a"]), b=b)
    if kind == "map_range":
        return MapRangeField(
            source=field_from_spec(spec["source"]),
            from_min=float(spec.get("from_min", 0.0)),
            from_max=float(spec.get("from_max", 1.0)),
            to_min=float(spec.get("to_min", 0.0)),
            to_max=float(spec.get("to_max", 1.0)),
            clamp=bool(spec.get("clamp", True)),
        )
    if kind == "compare":
        return CompareField(
            source=field_from_spec(spec["source"]),
            op=str(spec["op"]),
            threshold=float(spec.get("threshold", 0.0)),
        )
    if kind == "ramp":
        stops = tuple((float(p), float(v)) for p, v in spec["stops"])
        return ColorRampField(source=field_from_spec(spec["source"]), stops=stops)
    if kind == "slope":
        up = tuple(float(x) for x in spec.get("up_axis", [0.0, 1.0, 0.0]))
        return SlopeField(up_axis=up)
    if kind == "ridged":
        return RidgedMultifractalField(
            scale=float(spec.get("scale", 2.0)),
            octaves=int(spec.get("octaves", 4)),
            lacunarity=float(spec.get("lacunarity", 2.05)),
            gain=float(spec.get("gain", 0.5)),
            sharpness=float(spec.get("sharpness", 1.8)),
            seed_offset=int(spec.get("seed_offset", 0)),
        )
    if kind == "voronoi":
        return VoronoiField(
            scale=float(spec.get("scale", 2.0)),
            mode=str(spec.get("mode", "f1")),
            jitter=float(spec.get("jitter", 0.85)),
            seed_offset=int(spec.get("seed_offset", 0)),
        )
    if kind == "distance":
        origin = tuple(float(x) for x in spec.get("origin", [0.0, 0.0, 0.0]))
        return DistanceField(origin=origin, mode=str(spec.get("mode", "point")))
    if kind == "mix":
        return MixField(
            a=field_from_spec(spec["a"]),
            b=field_from_spec(spec["b"]),
            t=field_from_spec(spec["t"]),
        )
    if kind == "smoothstep":
        return SmoothstepField(
            source=field_from_spec(spec["source"]),
            edge0=float(spec.get("edge0", 0.0)),
            edge1=float(spec.get("edge1", 1.0)),
        )
    raise ValueError(f"Unknown field spec type: {kind!r}")
