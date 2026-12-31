"""Procedural PBR MaterialGraph system and 10 grounded realistic starter presets."""

from assetforge.materials.library import bake_scene_material_atlas, bake_tileable_material, register_default_materials
from assetforge.materials.pbr import PBRTextureSet

__all__ = [
    "PBRTextureSet",
    "bake_scene_material_atlas",
    "bake_tileable_material",
    "register_default_materials",
]
