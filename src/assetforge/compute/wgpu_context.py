"""Headless wgpu-py 0.33 context tuned for Intel integrated graphics (Vulkan/D3D12) + WARP fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import wgpu

logger = logging.getLogger(__name__)

_SHADERS_DIR = Path(__file__).parent / "shaders"


def load_wgsl(filename: str) -> str:
    return (_SHADERS_DIR / filename).read_text(encoding="utf-8")


@dataclass
class AdapterSummary:
    device: str
    adapter_type: str
    backend_type: str
    driver: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "device": self.device,
            "adapter_type": self.adapter_type,
            "backend_type": self.backend_type,
            "driver": self.driver,
        }


def probe_adapters() -> list[AdapterSummary]:
    """Enumerate all available WebGPU adapters on the machine safely."""
    try:
        adapters = wgpu.gpu.enumerate_adapters_sync()
        out = []
        for a in adapters:
            info = a.info
            out.append(
                AdapterSummary(
                    device=str(info.get("device", "Unknown")),
                    adapter_type=str(info.get("adapter_type", "Unknown")),
                    backend_type=str(info.get("backend_type", "Unknown")),
                    driver=str(info.get("driver", "")),
                )
            )
        return out
    except Exception:
        return []


class WgpuContext:
    """Reusable headless wgpu device supporting DX12/Vulkan iGPU, discrete GPU, or WARP CPU."""

    def __init__(self, backend_preference: str = "auto") -> None:
        self.backend_preference = backend_preference
        self.adapter = self._pick_adapter(backend_preference)
        if self.adapter is None:
            raise RuntimeError("No usable wgpu adapter found")
        info = self.adapter.info
        self.adapter_info = AdapterSummary(
            device=str(info.get("device", "Unknown")),
            adapter_type=str(info.get("adapter_type", "Unknown")),
            backend_type=str(info.get("backend_type", "Unknown")),
            driver=str(info.get("driver", "")),
        )
        self.device: wgpu.GPUDevice = self.adapter.request_device_sync()
        self._shader_cache: dict[str, wgpu.GPUShaderModule] = {}

    def _pick_adapter(self, pref: str) -> wgpu.GPUAdapter | None:
        adapters = wgpu.gpu.enumerate_adapters_sync()
        if not adapters:
            return None
        if pref == "warp":
            for a in adapters:
                if str(a.info.get("adapter_type", "")) == "CPU":
                    return a
        # Priority: Discrete Vulkan/D3D12 > Integrated D3D12/Vulkan > CPU/WARP > OpenGL
        def score(a: wgpu.GPUAdapter) -> int:
            info = a.info
            atype = str(info.get("adapter_type", ""))
            btype = str(info.get("backend_type", ""))
            s = 0
            if atype == "DiscreteGPU":
                s += 100
            elif atype == "IntegratedGPU":
                s += 60
            elif atype == "CPU":
                s += 20
            if btype == "D3D12":
                s += 15  # Typically rock-solid on Windows Intel UHD
            elif btype == "Vulkan":
                s += 12
            elif btype == "Metal":
                s += 15
            elif btype == "OpenGL":
                s -= 20
            return s

        ranked = sorted(adapters, key=score, reverse=True)
        return ranked[0]

    def shader(self, name: str, code: str | None = None) -> wgpu.GPUShaderModule:
        if name not in self._shader_cache:
            src = code if code is not None else load_wgsl(name)
            self._shader_cache[name] = self.device.create_shader_module(code=src, label=name)
        return self._shader_cache[name]

    def read_rgba8_texture(self, texture: wgpu.GPUTexture, width: int, height: int) -> np.ndarray:
        """Read back an rgba8unorm (or rgba8unorm-srgb) 2D texture into (H, W, 4) uint8."""
        bytes_per_row = ((width * 4 + 255) // 256) * 256
        raw = self.device.queue.read_texture(
            {"texture": texture, "mip_level": 0, "origin": (0, 0, 0)},
            {"bytes_per_row": bytes_per_row, "rows_per_image": height},
            (width, height, 1),
        )
        arr = np.frombuffer(raw, dtype=np.uint8).reshape((height, bytes_per_row))
        return arr[:, : width * 4].reshape((height, width, 4)).copy()

    def read_rgba32f_texture(self, texture: wgpu.GPUTexture, width: int, height: int) -> np.ndarray:
        """Read back an rgba32float 2D texture into (H, W, 4) float32."""
        bytes_per_row = ((width * 16 + 255) // 256) * 256
        raw = self.device.queue.read_texture(
            {"texture": texture, "mip_level": 0, "origin": (0, 0, 0)},
            {"bytes_per_row": bytes_per_row, "rows_per_image": height},
            (width, height, 1),
        )
        floats_per_row = bytes_per_row // 4
        arr = np.frombuffer(raw, dtype=np.float32).reshape((height, floats_per_row))
        return arr[:, : width * 4].reshape((height, width, 4)).copy()

    def read_float_buffer(self, buf: wgpu.GPUBuffer, count: int) -> np.ndarray:
        raw = self.device.queue.read_buffer(buf, 0, count * 4)
        return np.frombuffer(raw, dtype=np.float32).copy()

    def read_u32_buffer(self, buf: wgpu.GPUBuffer, count: int) -> np.ndarray:
        raw = self.device.queue.read_buffer(buf, 0, count * 4)
        return np.frombuffer(raw, dtype=np.uint32).copy()


_CACHED_CTX: WgpuContext | None = None


def get_wgpu_context(backend: str = "auto") -> WgpuContext | None:
    """Return a cached WgpuContext or None when backend == 'cpu' or no GPU/WARP exists."""
    global _CACHED_CTX
    if backend == "cpu":
        return None
    if _CACHED_CTX is not None:
        return _CACHED_CTX
    try:
        _CACHED_CTX = WgpuContext(backend_preference=backend)
        return _CACHED_CTX
    except Exception as exc:
        logger.warning("wgpu unavailable (%s); falling back to CPU backend", exc)
        return None
