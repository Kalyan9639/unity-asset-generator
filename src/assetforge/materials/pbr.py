"""PBR texture bundle contract (multi-material glTF 2.0 metallic-roughness, ORM, Normal, Emissive, Alpha, Transmission)."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class PBRTextureSet:
    """Strictly color-space-typed PBR texture set for export & preview.

    - `base_color`: uint8 (H, W, 3) or (H, W, 4) **sRGB** (alpha linear in channel 3 when present)
    - `orm`:        uint8 (H, W, 3) **Linear** (R=Ambient Occlusion, G=Roughness, B=Metallic)
    - `normal`:     uint8 (H, W, 3) **Linear** (OpenGL +Y up tangent-space normal)
    - `height`:     float32 (H, W)  micro-height in [0, 1]
    - `emissive`:   uint8 (H, W, 3) | None **sRGB** optional emission color
    """

    size: int
    base_color: np.ndarray  # uint8 (H, W, 3) or (H, W, 4)
    orm: np.ndarray  # uint8 (H, W, 3) linear
    normal: np.ndarray  # uint8 (H, W, 3) linear OpenGL +Y
    height: np.ndarray  # float32 (H, W)
    backend_used: str = "cpu"
    name: str = "material"
    emissive: np.ndarray | None = None  # uint8 (H, W, 3) sRGB
    alpha_mode: str = "OPAQUE"  # OPAQUE | MASK | BLEND
    alpha_cutoff: float = 0.5
    double_sided: bool = False
    emissive_strength: float = 1.0
    transmission_factor: float = 0.0
    ior: float = 1.5
    wrap_repeat: bool = False

    @property
    def has_alpha(self) -> bool:
        return self.base_color.ndim == 3 and self.base_color.shape[2] == 4

    @property
    def base_color_rgba(self) -> np.ndarray:
        if self.has_alpha:
            return self.base_color
        h, w, _ = self.base_color.shape
        out = np.empty((h, w, 4), dtype=np.uint8)
        out[:, :, :3] = self.base_color
        out[:, :, 3] = 255
        return out

    @property
    def has_emissive(self) -> bool:
        return self.emissive is not None and self.emissive_strength > 0.0 and bool(np.any(self.emissive > 0))

    def save_pngs(self, out_dir: Path, prefix: str = "") -> dict[str, Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        p = f"{prefix}_" if prefix else ""
        paths = {
            "base_color": out_dir / f"{p}base_color.png",
            "orm": out_dir / f"{p}orm.png",
            "normal": out_dir / f"{p}normal.png",
            "ao": out_dir / f"{p}ao.png",
            "roughness": out_dir / f"{p}roughness.png",
            "metallic": out_dir / f"{p}metallic.png",
        }
        if self.has_alpha:
            Image.fromarray(self.base_color, mode="RGBA").save(paths["base_color"])
        else:
            Image.fromarray(self.base_color, mode="RGB").save(paths["base_color"])
        Image.fromarray(self.orm, mode="RGB").save(paths["orm"])
        Image.fromarray(self.normal, mode="RGB").save(paths["normal"])
        Image.fromarray(self.orm[:, :, 0], mode="L").save(paths["ao"])
        Image.fromarray(self.orm[:, :, 1], mode="L").save(paths["roughness"])
        Image.fromarray(self.orm[:, :, 2], mode="L").save(paths["metallic"])
        if self.has_emissive and self.emissive is not None:
            paths["emissive"] = out_dir / f"{p}emissive.png"
            Image.fromarray(self.emissive, mode="RGB").save(paths["emissive"])
        return paths

    def to_png_bytes(self) -> dict[str, bytes]:
        out: dict[str, bytes] = {}
        buf = io.BytesIO()
        if self.has_alpha:
            Image.fromarray(self.base_color, mode="RGBA").save(buf, format="PNG", compress_level=4)
        else:
            Image.fromarray(self.base_color, mode="RGB").save(buf, format="PNG", compress_level=4)
        out["base_color"] = buf.getvalue()

        for key, arr in (("orm", self.orm), ("normal", self.normal)):
            b = io.BytesIO()
            Image.fromarray(arr, mode="RGB").save(b, format="PNG", compress_level=4)
            out[key] = b.getvalue()

        if self.has_emissive and self.emissive is not None:
            b = io.BytesIO()
            Image.fromarray(self.emissive, mode="RGB").save(b, format="PNG", compress_level=4)
            out["emissive"] = b.getvalue()
        return out


@dataclass
class MaterialBundle:
    """Multi-material texture container mapping scene parts/slots/instances to PBRTextureSets."""

    materials: list[PBRTextureSet]
    slot_to_mat_index: dict[str, int] = field(default_factory=dict)
    part_to_mat_index: dict[str, int] = field(default_factory=dict)
    instance_to_mat_index: dict[str, int] = field(default_factory=dict)
    backend_used: str = "cpu"

    @property
    def primary(self) -> PBRTextureSet:
        return self.materials[0]

    def material_index_for_part(self, part_name: str, material_slot: str) -> int:
        if part_name in self.part_to_mat_index:
            return self.part_to_mat_index[part_name]
        return self.slot_to_mat_index.get(material_slot, 0)

    def material_index_for_instance(self, inst_name: str, material_slot: str) -> int:
        if inst_name in self.instance_to_mat_index:
            return self.instance_to_mat_index[inst_name]
        return self.slot_to_mat_index.get(material_slot, 0)

    def save_pngs(self, out_dir: Path, prefix: str = "") -> dict[str, Path]:
        out: dict[str, Path] = {}
        if len(self.materials) == 1:
            return self.materials[0].save_pngs(out_dir, prefix=prefix)
        for idx, mat in enumerate(self.materials):
            mpref = f"{prefix}_{mat.name}" if prefix else f"mat{idx}_{mat.name}"
            for k, p in mat.save_pngs(out_dir, prefix=mpref).items():
                out[f"{mat.name}_{k}"] = p
        return out

    @staticmethod
    def from_single(tex: PBRTextureSet, slots: list[str] | None = None) -> MaterialBundle:
        smap = {s: 0 for s in (slots or [])}
        return MaterialBundle(materials=[tex], slot_to_mat_index=smap, backend_used=tex.backend_used)
