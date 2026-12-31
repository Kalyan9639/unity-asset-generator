"""3D surface baking (world pos, normal, height, curvature, part ID, BVH raycast GeoAO) & dilation."""

from assetforge.baking.bvh import FlatBVH, build_bvh
from assetforge.baking.dilation import dilate_rgba_or_float
from assetforge.baking.surface_baker import SurfaceBuffers, bake_surface_buffers

__all__ = [
    "FlatBVH",
    "SurfaceBuffers",
    "bake_surface_buffers",
    "build_bvh",
    "dilate_rgba_or_float",
]
