"""Compute backend abstraction (`wgpu-py` DX12/Vulkan on Intel iGPU/WARP + CPU fallback)."""

from assetforge.compute.wgpu_context import WgpuContext, get_wgpu_context, probe_adapters

__all__ = ["WgpuContext", "get_wgpu_context", "probe_adapters"]
