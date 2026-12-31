"""Native interactive 3D orbit viewer (`assetforge view model.glb`) using rendercanvas + glfw + wgpu."""

from __future__ import annotations

import io
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import wgpu
from PIL import Image

from assetforge.compute.wgpu_context import load_wgsl
from assetforge.core.types import mat4_look_at, mat4_perspective_wgpu


def _load_glb_for_viewer(glb_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
    data = glb_path.read_bytes()
    magic, version, _len = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2:
        raise ValueError(f"Not a valid glTF 2.0 GLB: {glb_path}")
    j_len, j_type = struct.unpack_from("<II", data, 12)
    assert j_type == 0x4E4F534A
    gltf = json.loads(data[20 : 20 + j_len].decode("utf-8"))
    b_off = 20 + j_len + 8
    bin_data = data[b_off:]

    def read_acc(idx: int) -> np.ndarray:
        acc = gltf["accessors"][idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        comps = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        dt = np.float32 if acc["componentType"] == 5126 else np.uint32
        arr = np.frombuffer(bin_data, dtype=dt, count=acc["count"] * comps, offset=off)
        return arr.reshape((acc["count"], comps)) if comps > 1 else arr

    def read_img(idx: int) -> np.ndarray:
        im_def = gltf["images"][idx]
        bv = gltf["bufferViews"][im_def["bufferView"]]
        raw = bin_data[bv["byteOffset"] : bv["byteOffset"] + bv["byteLength"]]
        return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)

    pos_l, nrm_l, tan_l, uv_l, idx_l = [], [], [], [], []
    off = 0
    for mesh in gltf["meshes"]:
        prim = mesh["primitives"][0]
        attrs = prim["attributes"]
        p = read_acc(attrs["POSITION"])
        n = read_acc(attrs["NORMAL"])
        t = read_acc(attrs["TANGENT"]) if "TANGENT" in attrs else np.tile([1.0, 0.0, 0.0, 1.0], (len(p), 1)).astype(np.float32)
        uv = read_acc(attrs["TEXCOORD_0"]) if "TEXCOORD_0" in attrs else np.zeros((len(p), 2), dtype=np.float32)
        tri = read_acc(prim["indices"]).reshape(-1, 3).astype(np.uint32)
        pos_l.append(p)
        nrm_l.append(n)
        tan_l.append(t)
        uv_l.append(uv)
        idx_l.append(tri + np.uint32(off))
        off += len(p)

    verts = np.concatenate(
        [
            np.concatenate(pos_l, axis=0),
            np.concatenate(nrm_l, axis=0),
            np.concatenate(tan_l, axis=0),
            np.concatenate(uv_l, axis=0),
        ],
        axis=1,
    ).astype(np.float32)
    tris = np.concatenate(idx_l, axis=0).astype(np.uint32)
    alb = read_img(0)
    orm = read_img(1) if len(gltf.get("images", [])) > 1 else np.full_like(alb, 200)
    nrm = read_img(2) if len(gltf.get("images", [])) > 2 else np.tile([128, 128, 255], (alb.shape[0], alb.shape[1], 1)).astype(np.uint8)
    bmin = np.min(verts[:, :3], axis=0)
    bmax = np.max(verts[:, :3], axis=0)
    return verts, tris, alb, orm, nrm, verts[:, :3], (bmin, bmax)


def run_native_viewer(glb_path: Path) -> None:
    """Launch an interactive wgpu + rendercanvas + glfw orbit window for `glb_path`."""
    from rendercanvas.auto import RenderCanvas, loop

    verts, tris, alb, orm, nrm_tex, _pts, (bmin, bmax) = _load_glb_for_viewer(glb_path)
    ctr = ((bmin + bmax) * 0.5).astype(np.float64)
    rad = max(float(np.linalg.norm(bmax - bmin) * 0.5), 0.15)

    canvas = RenderCanvas(size=(960, 720), title=f"AssetForge Viewer — {glb_path.name}")
    context = canvas.get_wgpu_context()
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    device = adapter.request_device_sync()
    fmt = context.get_preferred_format(adapter)
    context.configure(device=device, format=fmt)

    mod = device.create_shader_module(code=load_wgsl("pbr_preview.wgsl"))
    v_buf = device.create_buffer_with_data(data=verts.tobytes(), usage=wgpu.BufferUsage.VERTEX)
    i_buf = device.create_buffer_with_data(data=tris.reshape(-1).tobytes(), usage=wgpu.BufferUsage.INDEX)
    u_buf = device.create_buffer(size=128, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)

    def mk_tex(rgb: np.ndarray) -> wgpu.GPUTexture:
        h, w, _ = rgb.shape
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[:, :, :3] = rgb
        rgba[:, :, 3] = 255
        t = device.create_texture(size=(w, h, 1), dimension="2d", format="rgba8unorm", usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        device.queue.write_texture({"texture": t, "mip_level": 0, "origin": (0, 0, 0)}, rgba.tobytes(), {"bytes_per_row": w * 4, "rows_per_image": h}, (w, h, 1))
        return t

    ta, to, tn = mk_tex(alb), mk_tex(orm), mk_tex(nrm_tex)
    samp = device.create_sampler(mag_filter="linear", min_filter="linear", address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge")
    pipe = device.create_render_pipeline(
        layout="auto",
        vertex={
            "module": mod,
            "entry_point": "vs_main",
            "buffers": [
                {
                    "array_stride": 48,
                    "step_mode": "vertex",
                    "attributes": [
                        {"format": "float32x3", "offset": 0, "shader_location": 0},
                        {"format": "float32x3", "offset": 12, "shader_location": 1},
                        {"format": "float32x4", "offset": 24, "shader_location": 2},
                        {"format": "float32x2", "offset": 40, "shader_location": 3},
                    ],
                }
            ],
        },
        primitive={"topology": "triangle-list", "cull_mode": "back", "front_face": "ccw"},
        depth_stencil={"format": "depth24plus", "depth_write_enabled": True, "depth_compare": "less"},
        fragment={"module": mod, "entry_point": "fs_main", "targets": [{"format": fmt}]},
    )
    bg = device.create_bind_group(
        layout=pipe.get_bind_group_layout(0),
        entries=[
            {"binding": 0, "resource": {"buffer": u_buf, "offset": 0, "size": 128}},
            {"binding": 1, "resource": samp},
            {"binding": 2, "resource": ta.create_view()},
            {"binding": 3, "resource": to.create_view()},
            {"binding": 4, "resource": tn.create_view()},
        ],
    )

    state: dict[str, Any] = {"yaw": 0.65, "pitch": 0.38, "dist": rad * 2.6, "drag": False, "lx": 0.0, "ly": 0.0, "mode": 0, "depth": None, "dsz": (0, 0)}

    def on_event(ev: dict) -> None:
        et = ev.get("event_type")
        if et == "pointer_down":
            state["drag"] = True
            state["lx"], state["ly"] = ev["x"], ev["y"]
        elif et == "pointer_up":
            state["drag"] = False
        elif et == "pointer_move" and state["drag"]:
            dx = ev["x"] - state["lx"]
            dy = ev["y"] - state["ly"]
            state["lx"], state["ly"] = ev["x"], ev["y"]
            state["yaw"] -= dx * 0.008
            state["pitch"] = max(-1.4, min(1.4, state["pitch"] + dy * 0.008))
            canvas.request_draw()
        elif et == "wheel":
            state["dist"] = max(rad * 0.8, state["dist"] * (1.0 + math.copysign(0.12, ev.get("dy", 0.0))))
            canvas.request_draw()
        elif et == "key_down":
            k = ev.get("key")
            if k in ("1", "2", "3"):
                state["mode"] = int(k) - 1
                canvas.request_draw()

    canvas.add_event_handler(on_event, "pointer_down", "pointer_up", "pointer_move", "wheel", "key_down")

    def draw_frame() -> None:
        cur = context.get_current_texture()
        w, h = cur.size[0], cur.size[1]
        if state["depth"] is None or state["dsz"] != (w, h):
            state["depth"] = device.create_texture(size=(w, h, 1), dimension="2d", format="depth24plus", usage=wgpu.TextureUsage.RENDER_ATTACHMENT)
            state["dsz"] = (w, h)
        eye = ctr + state["dist"] * np.array([math.cos(state["pitch"]) * math.sin(state["yaw"]), math.sin(state["pitch"]), math.cos(state["pitch"]) * math.cos(state["yaw"])])
        vp = mat4_perspective_wgpu(42.0, w / max(h, 1), 0.02, state["dist"] * 6.0) @ mat4_look_at(eye, ctr, np.array([0.0, 1.0, 0.0]))
        ud = np.zeros(32, dtype=np.float32)
        ud[0:16] = np.ascontiguousarray(vp.T, dtype=np.float32).ravel()
        ud[16:19] = eye.astype(np.float32)
        kd = np.array([0.62, 0.85, 0.52], dtype=np.float32); kd /= np.linalg.norm(kd)
        fd = np.array([-0.72, 0.38, 0.58], dtype=np.float32); fd /= np.linalg.norm(fd)
        ud[20:23], ud[23] = kd, 1.05
        ud[24:27], ud[27] = fd, 0.85
        ud[28], ud[29] = float(state["mode"]), 1.15
        device.queue.write_buffer(u_buf, 0, ud.tobytes())

        enc = device.create_command_encoder()
        rp = enc.begin_render_pass(
            color_attachments=[{"view": cur.create_view(), "clear_value": (0.12, 0.13, 0.16, 1.0), "load_op": "clear", "store_op": "store"}],
            depth_stencil_attachment={"view": state["depth"].create_view(), "depth_clear_value": 1.0, "depth_load_op": "clear", "depth_store_op": "store"},
        )
        rp.set_pipeline(pipe)
        rp.set_bind_group(0, bg)
        rp.set_vertex_buffer(0, v_buf)
        rp.set_index_buffer(i_buf, "uint32")
        rp.draw_indexed(int(tris.size), 1, 0, 0, 0)
        rp.end()
        device.queue.submit([enc.finish()])

    canvas.request_draw(draw_frame)
    loop.run()
