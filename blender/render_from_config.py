#!/usr/bin/env python3
"""
Mini-Blender 3D Explainer Video Studio — Headless Blender 4.2 LTS Renderer.

Reads `blender/scene_config.json`, builds procedural & downloaded .GLB scenes with
auto-normalization, applies 5 environments or Poly Haven HDRIs, animates cameras
and X-ray materials in EEVEE Next, and burns ASS subtitles + telemetry HUD +
optional voiceover audio into `out/final_blender_video.mp4`.

Usage (headless):
    LIBGL_ALWAYS_SOFTWARE=1 MESA_GL_VERSION_OVERRIDE=4.5 xvfb-run -a blender -b -P blender/render_from_config.py
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Pure Math, Coordinate Conversion & ASS Overlay Helpers (Testable without bpy)
# ---------------------------------------------------------------------------

def three_pos_to_blender(pos: List[float]) -> Tuple[float, float, float]:
    """Convert Three.js Y-up (x, y, z) to Blender Z-up (x, -z, y)."""
    x = float(pos[0]) if len(pos) > 0 else 0.0
    y = float(pos[1]) if len(pos) > 1 else 0.0
    z = float(pos[2]) if len(pos) > 2 else 0.0
    return (x, -z, y)


def three_scale_to_blender(scale: List[float]) -> Tuple[float, float, float]:
    """Convert Three.js local scale (sx, sy, sz) to Blender Z-up (sx, sz, sy)."""
    sx = max(0.001, float(scale[0]) if len(scale) > 0 else 1.0)
    sy = max(0.001, float(scale[1]) if len(scale) > 1 else 1.0)
    sz = max(0.001, float(scale[2]) if len(scale) > 2 else 1.0)
    return (sx, sz, sy)


def _mat3_mul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def _euler_xyz_to_mat3(rx: float, ry: float, rz: float) -> List[List[float]]:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    # Standard intrinsic/Three.js XYZ order: R = Rx @ Ry @ Rz
    return [
        [cy * cz, -cy * sz, sy],
        [sx * sy * cz + cx * sz, -sx * sy * sz + cx * cz, -sx * cy],
        [-cx * sy * cz + sx * sz, cx * sy * sz + sx * cz, cx * cy],
    ]


def _mat3_to_euler_xyz(m: List[List[float]]) -> Tuple[float, float, float]:
    """Extract XYZ Euler angles (radians) matching Blender's default XYZ order."""
    # Blender XYZ order applies X then Y then Z: R = Rz @ Ry @ Rx
    # m[2][0] = -sin(ry)
    sy = max(-1.0, min(1.0, -m[2][0]))
    ry = math.asin(sy)
    if abs(math.cos(ry)) > 1e-6:
        rx = math.atan2(m[2][1], m[2][2])
        rz = math.atan2(m[1][0], m[0][0])
    else:
        rx = math.atan2(-m[1][2], m[1][1])
        rz = 0.0
    return (rx, ry, rz)


def three_rot_to_blender(rot: List[float]) -> Tuple[float, float, float]:
    """
    Convert Three.js XYZ Euler rotation (radians, Y-up) into Blender XYZ Euler
    rotation (radians, Z-up) via similarity transform M @ R_three @ M^T where
    M maps (x, y, z) -> (x, -z, y).
    """
    rx = float(rot[0]) if len(rot) > 0 else 0.0
    ry = float(rot[1]) if len(rot) > 1 else 0.0
    rz = float(rot[2]) if len(rot) > 2 else 0.0

    m_basis = [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ]
    m_basis_t = [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ]
    r_three = _euler_xyz_to_mat3(rx, ry, rz)
    r_blender = _mat3_mul(_mat3_mul(m_basis, r_three), m_basis_t)
    return _mat3_to_euler_xyz(r_blender)


def compute_vertical_lens_mm(fov_deg: float, sensor_height_mm: float = 24.0) -> float:
    """Compute Blender focal length (mm) for a given vertical FOV (Three.js default)."""
    clamped = max(10.0, min(120.0, float(fov_deg)))
    return sensor_height_mm / (2.0 * math.tan(math.radians(clamped) / 2.0))


def hex_to_linear_rgba(hex_str: str, alpha: float = 1.0) -> Tuple[float, float, float, float]:
    """Convert #RRGGBB sRGB hex string into Blender linear RGBA tuple."""
    raw = (hex_str or "#cccccc").strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(c * 2 for c in raw)
    if len(raw) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", raw):
        raw = "cccccc"

    def srgb_to_linear(v: float) -> float:
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    r = srgb_to_linear(int(raw[0:2], 16) / 255.0)
    g = srgb_to_linear(int(raw[2:4], 16) / 255.0)
    b = srgb_to_linear(int(raw[4:6], 16) / 255.0)
    a = max(0.0, min(1.0, float(alpha)))
    return (r, g, b, a)


def is_safe_http_url(url: str) -> bool:
    """Validate that a download URL uses http or https and targets a non-local host."""
    try:
        parsed = urllib.parse.urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if not host or host in ("localhost", "127.0.0.1", "0.0.0.0", "::1"):
        return False
    if host.startswith(("10.", "192.168.", "169.254.")):
        return False
    return True


def format_ass_time(seconds: float) -> str:
    """Format seconds as ASS timestamp H:MM:SS.cc."""
    s = max(0.0, float(seconds))
    total_cs = int(round(s * 100.0))
    cs = total_cs % 100
    total_s = total_cs // 100
    sec = total_s % 60
    total_m = total_s // 60
    minute = total_m % 60
    hour = total_m // 60
    return f"{hour}:{minute:02d}:{sec:02d}.{cs:02d}"


def escape_ass_text(text: str) -> str:
    """Escape curly braces and newlines for safe ASS dialogue lines."""
    return (
        str(text)
        .replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("\r\n", "\\N")
        .replace("\n", "\\N")
    )


def format_subtitle_with_highlight(
    text: str,
    highlight_word: str,
    highlight_ass_bgr: str = "&H0015CCFA&",
) -> str:
    """Apply ASS inline color override to the highlightWord (case-insensitive)."""
    safe_text = escape_ass_text(text)
    hw = (highlight_word or "").strip()
    if not hw:
        return safe_text
    pattern = re.compile(re.escape(escape_ass_text(hw)), re.IGNORECASE)
    return pattern.sub(
        lambda m: f"{{\\c{highlight_ass_bgr}}}{m.group(0)}{{\\c&H00FFFFFF&}}",
        safe_text,
        count=1,
    )


def build_ass_overlays(scene_cfg: Dict[str, Any]) -> str:
    """
    Generate an Advanced SubStation Alpha (.ass) overlay file containing:
    - Lower-third punchy captions (DejaVu Sans Bold + thick black outline + highlightWord)
    - Top-left animated Scientific Telemetry HUD (sampled every 0.5s) when hud.enabled is True
    """
    aspect = scene_cfg.get("aspectRatio", "9:16")
    width, height = (1920, 1080) if aspect == "16:9" else (1080, 1920)
    style_preset = scene_cfg.get("stylePreset", "professor-of-how")
    duration = max(1.0, float(scene_cfg.get("durationInSeconds", 15)))

    # ASS color order is &HAABBGGRR:
    # Yellow #facc15 -> &H0015CCFA& | Red #ef4444 -> &H004444EF&
    highlight_bgr = "&H0015CCFA&" if style_preset == "professor-of-how" else "&H004444EF&"

    sub_font_size = 54 if aspect == "9:16" else 48
    sub_margin_v = 210 if aspect == "9:16" else 88
    sub_margin_lr = 64 if aspect == "9:16" else 140

    hud_font_size = 28 if aspect == "9:16" else 24
    hud_margin_l = 48
    hud_margin_v = 72 if aspect == "9:16" else 42

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        # Lower-third caption style (Alignment=2 bottom-center, BorderStyle=1 outline+shadow)
        f"Style: Caption,DejaVu Sans,{sub_font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H90000000,-1,0,0,0,100,100,0,0,1,5,2,2,{sub_margin_lr},{sub_margin_lr},{sub_margin_v},1",
        # Top-left Scientific Telemetry HUD style (Alignment=7 top-left, BorderStyle=3 opaque box)
        f"Style: TelemetryHUD,DejaVu Sans,{hud_font_size},&H00F8E8B8,&H00FFFFFF,&H401A1208,&H50140E07,-1,0,0,0,100,100,0.5,0,3,12,0,7,{hud_margin_l},48,{hud_margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    # 1. Animated Telemetry HUD sampled every 0.5 seconds
    hud = scene_cfg.get("hud") or {}
    if hud.get("enabled"):
        title = escape_ass_text(hud.get("title", "TELEMETRY")).upper()
        metrics = hud.get("metrics") or []
        step = 0.5
        t = 0.0
        while t < duration - 1e-4:
            t_end = min(duration, t + step)
            progress = min(1.0, max(0.0, t / duration))
            metric_parts: List[str] = []
            for m in metrics:
                label = escape_ass_text(m.get("label", "METRIC")).upper()
                start_val = float(m.get("startValue", 0))
                end_val = float(m.get("endValue", 0))
                unit = escape_ass_text(m.get("unit", ""))
                val = start_val + (end_val - start_val) * progress
                val_str = f"{val:,.0f}" if abs(val) >= 10 else f"{val:.1f}"
                metric_parts.append(f"{label}: {{\\c&H00FFFFFF&}}{val_str} {unit}{{\\c&H00F8E8B8&}}")
            hud_body = f"{{\\c&H00F8D838&}}{title}{{\\c&H00F8E8B8&}}"
            if metric_parts:
                hud_body += "\\N" + "   |   ".join(metric_parts)
            lines.append(
                f"Dialogue: 1,{format_ass_time(t)},{format_ass_time(t_end)},TelemetryHUD,,0,0,0,,{hud_body}"
            )
            t = t_end

    # 2. Lower-third Subtitles with highlightWord styling
    for cue in scene_cfg.get("subtitles") or []:
        text = str(cue.get("text", "")).strip()
        if not text:
            continue
        start = max(0.0, float(cue.get("start", 0.0)))
        end = min(duration, max(start + 0.25, float(cue.get("end", start + 2.5))))
        formatted = format_subtitle_with_highlight(
            text,
            str(cue.get("highlightWord", "")),
            highlight_bgr,
        )
        lines.append(
            f"Dialogue: 2,{format_ass_time(start)},{format_ass_time(end)},Caption,,0,0,0,,{formatted}"
        )

    return "\n".join(lines) + "\n"


def download_asset(url: str, cache_dir: str, ext_hint: str = ".glb", retries: int = 3) -> Optional[str]:
    """Download external .GLB or .HDR file safely into tmp_models/ with retry."""
    if not is_safe_http_url(url):
        print(f"[WARN] Skipping unsafe asset URL: {url}")
        return None

    os.makedirs(cache_dir, exist_ok=True)
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    parsed_path = urllib.parse.urlparse(url).path
    ext = os.path.splitext(parsed_path)[1].lower()
    if ext not in (".glb", ".gltf", ".hdr", ".exr"):
        ext = ext_hint
    dest = os.path.join(cache_dir, f"asset_{digest}{ext}")
    if os.path.isfile(dest) and os.path.getsize(dest) > 64:
        return dest

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "*/*",
    }

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = resp.read()
                if len(data) < 32:
                    raise ValueError("Downloaded file was unexpectedly empty")
                with open(dest, "wb") as f:
                    f.write(data)
                print(f"[OK] Downloaded {url} -> {dest} ({len(data)} bytes)")
                return dest
        except Exception as exc:
            print(f"[WARN] Download attempt {attempt}/{retries} failed for {url}: {exc}")
            if attempt < retries:
                time.sleep(1.5 * attempt)
    return None


def configure_cpu_eevee_and_ffmpeg(
    scene: Any,
    width: int,
    height: int,
    fps: int,
    frame_end: int,
    raw_video_path: str,
) -> None:
    """
    Configure Blender 4.2 EEVEE Next for fast CPU software-OpenGL rendering
    and direct-to-MP4 H.264 output without intermediate PNG sequences.
    """
    try:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    except Exception:
        scene.render.engine = "BLENDER_EEVEE"

    # Disable expensive CPU bottlenecks while keeping crisp lighting & shadows
    if hasattr(scene.render, "use_motion_blur"):
        scene.render.use_motion_blur = False

    if hasattr(scene, "eevee"):
        eevee = scene.eevee
        if hasattr(eevee, "use_raytracing"):
            eevee.use_raytracing = False
        if hasattr(eevee, "taa_render_samples"):
            eevee.taa_render_samples = 12
        if hasattr(eevee, "use_volumetric_shadows"):
            eevee.use_volumetric_shadows = False
        if hasattr(eevee, "use_volumetric_lights"):
            eevee.use_volumetric_lights = False
        if hasattr(eevee, "use_shadows"):
            eevee.use_shadows = True
        if hasattr(eevee, "shadow_ray_count"):
            eevee.shadow_ray_count = 1
        if hasattr(eevee, "shadow_step_count"):
            eevee.shadow_step_count = 4
        if hasattr(eevee, "shadow_resolution_scale"):
            eevee.shadow_resolution_scale = 0.5
        if hasattr(eevee, "gi_diffuse_bounces"):
            eevee.gi_diffuse_bounces = 0

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.frame_start = 1
    scene.frame_end = frame_end

    # Direct-to-MP4 H.264 output (avoids writing 450 separate PNGs to disk)
    scene.render.filepath = raw_video_path
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
    scene.render.ffmpeg.ffmpeg_preset = "REALTIME"
    if hasattr(scene.render.ffmpeg, "gopsize"):
        scene.render.ffmpeg.gopsize = max(1, int(fps))
    scene.render.ffmpeg.audio_codec = "AAC"


def should_log_frame_progress(rendered_frame: int, total_frames: int, interval: int = 30) -> bool:
    """Return True every `interval` frames and on the final frame."""
    if rendered_frame <= 0 or total_frames <= 0:
        return False
    return rendered_frame % interval == 0 or rendered_frame >= total_frames


def format_frame_progress(rendered_frame: int, total_frames: int, elapsed_sec: float) -> str:
    """Format a clean progress line for CI logs."""
    safe_elapsed = max(0.001, float(elapsed_sec))
    fps_rate = rendered_frame / safe_elapsed
    return (
        f"Frame {rendered_frame}/{total_frames} rendered... "
        f"({safe_elapsed:.1f}s elapsed, {fps_rate:.2f} fps)"
    )


# ---------------------------------------------------------------------------
# Blender 4.2 Scene Builder & Renderer
# ---------------------------------------------------------------------------

def render_scene_in_blender(config_path: str = "blender/scene_config.json") -> None:
    import bpy  # type: ignore
    from mathutils import Euler, Vector  # type: ignore

    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Scene config not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    out_dir = os.path.abspath("out")
    tmp_models_dir = os.path.abspath("tmp_models")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(tmp_models_dir, exist_ok=True)

    # Clear default scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    collection = scene.collection

    aspect = cfg.get("aspectRatio", "9:16")
    fps = int(cfg.get("fps", 30) or 30)
    duration = max(1.0, float(cfg.get("durationInSeconds", 15)))
    frame_end = max(1, int(round(duration * fps)))
    width = 1920 if aspect == "16:9" else 1080
    height = 1080 if aspect == "16:9" else 1920
    raw_video_path = os.path.join(out_dir, "raw_video.mp4")

    # 1. Configure Render Engine (CPU-Optimized EEVEE Next) + Direct MP4 Output
    configure_cpu_eevee_and_ffmpeg(
        scene=scene,
        width=width,
        height=height,
        fps=fps,
        frame_end=frame_end,
        raw_video_path=raw_video_path,
    )

    # Filmic / AgX color management
    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        try:
            scene.view_settings.view_transform = "Filmic"
        except Exception:
            pass
    scene.view_settings.exposure = 0.1

    # 2. Configure World, Auto-Backgrounds & Optional HDRI
    env_cfg = cfg.get("environment") or {}
    style_preset = cfg.get("stylePreset", "professor-of-how")
    env_preset = env_cfg.get("preset") or (
        "sunny-outdoor" if style_preset == "zack-d-films" else "dark-studio"
    )
    hdri_url = str(env_cfg.get("hdriUrl") or "").strip()
    floor_reflective = env_cfg.get("floorReflective", True) is not False

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    w_nodes = world.node_tree.nodes
    w_links = world.node_tree.links
    w_nodes.clear()

    w_out = w_nodes.new("ShaderNodeOutputWorld")
    w_bg = w_nodes.new("ShaderNodeBackground")
    w_links.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

    hdri_loaded = False
    if hdri_url:
        hdri_local = download_asset(hdri_url, tmp_models_dir, ext_hint=".hdr")
        if hdri_local and os.path.isfile(hdri_local):
            try:
                env_tex = w_nodes.new("ShaderNodeTexEnvironment")
                env_tex.image = bpy.data.images.load(hdri_local)
                w_links.new(env_tex.outputs["Color"], w_bg.inputs["Color"])
                w_bg.inputs["Strength"].default_value = 1.0
                hdri_loaded = True
                print(f"[OK] Loaded HDRI World: {hdri_local}")
            except Exception as exc:
                print(f"[WARN] Could not attach HDRI {hdri_local}: {exc}")

    def add_light(
        name: str,
        light_type: str,
        loc: Tuple[float, float, float],
        rot_deg: Tuple[float, float, float],
        color_hex: str,
        energy: float,
        size: float = 3.0,
    ) -> Any:
        ldata = bpy.data.lights.new(name=name, type=light_type)
        r, g, b, _ = hex_to_linear_rgba(color_hex)
        ldata.color = (r, g, b)
        ldata.energy = energy
        if light_type == "AREA":
            ldata.size = size
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        collection.objects.link(lobj)
        lobj.location = loc
        lobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        return lobj

    def add_floor(color_hex: str, roughness: float, metallic: float) -> Any:
        bpy.ops.mesh.primitive_plane_add(size=80.0, location=(0.0, 0.0, 0.0))
        floor_obj = bpy.context.active_object
        floor_obj.name = "StudioFloor"
        mat = bpy.data.materials.new(name="StudioFloorMat")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba(color_hex)
            bsdf.inputs["Roughness"].default_value = roughness
            bsdf.inputs["Metallic"].default_value = metallic
        floor_obj.data.materials.append(mat)
        return floor_obj

    if not hdri_loaded:
        if env_preset == "deep-ocean":
            w_bg.inputs["Color"].default_value = hex_to_linear_rgba("#041f30")
            w_bg.inputs["Strength"].default_value = 0.85
            add_light("OceanSun", "SUN", (2.0, -3.0, 14.0), (15.0, 10.0, 0.0), "#7dd3fc", 3.2)
            add_light("OceanCyanRim", "AREA", (-6.0, 4.0, 4.5), (65.0, 0.0, -120.0), "#00e5ff", 240.0, 4.0)
            add_light("OceanFill", "AREA", (6.0, -5.0, 3.0), (75.0, 0.0, 40.0), "#0284c7", 120.0, 5.0)
            add_floor("#051b29", 0.32 if floor_reflective else 0.85, 0.35 if floor_reflective else 0.05)

            # Subtle drifting underwater bubble spheres
            bubble_mat = bpy.data.materials.new("OceanBubbleMat")
            bubble_mat.use_nodes = True
            b_bsdf = bubble_mat.node_tree.nodes.get("Principled BSDF")
            if b_bsdf:
                b_bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba("#7dd3fc")
                if "Emission Color" in b_bsdf.inputs:
                    b_bsdf.inputs["Emission Color"].default_value = hex_to_linear_rgba("#38bdf8")
                    b_bsdf.inputs["Emission Strength"].default_value = 1.6
                b_bsdf.inputs["Alpha"].default_value = 0.45
            try:
                bubble_mat.blend_method = "BLEND"
            except Exception:
                pass
            for idx in range(36):
                bx = ((math.sin(idx * 12.9898) * 43758.5453) % 1.0 - 0.5) * 14.0
                by = ((math.sin(idx * 78.233) * 43758.5453) % 1.0 - 0.5) * 14.0
                bz_start = ((math.sin(idx * 39.425) * 43758.5453) % 1.0) * 6.0 + 0.3
                bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=8, radius=0.045, location=(bx, by, bz_start))
                bub = bpy.context.active_object
                bub.name = f"OceanBubble_{idx}"
                bub.data.materials.append(bubble_mat)
                bub.keyframe_insert(data_path="location", frame=1)
                bub.location = (bx + math.sin(idx) * 0.4, by + math.cos(idx) * 0.4, bz_start + 2.8)
                bub.keyframe_insert(data_path="location", frame=frame_end)

        elif env_preset == "outer-space":
            # Procedural 3D Starfield in World Shader
            tex_coord = w_nodes.new("ShaderNodeTexCoord")
            voronoi = w_nodes.new("ShaderNodeTexVoronoi")
            voronoi.inputs["Scale"].default_value = 190.0
            ramp = w_nodes.new("ShaderNodeValToRGB")
            ramp.color_ramp.elements[0].position = 0.0
            ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
            ramp.color_ramp.elements[1].position = 0.045
            ramp.color_ramp.elements[1].color = (0.002, 0.004, 0.012, 1.0)
            w_links.new(tex_coord.outputs["Generated"], voronoi.inputs["Vector"])
            w_links.new(voronoi.outputs["Distance"], ramp.inputs["Fac"])
            w_links.new(ramp.outputs["Color"], w_bg.inputs["Color"])
            w_bg.inputs["Strength"].default_value = 1.15

            add_light("OrbitalSun", "SUN", (10.0, -8.0, 9.0), (50.0, 12.0, 40.0), "#fff9eb", 4.2)
            add_light("EarthBounce", "AREA", (-7.0, 5.0, -3.0), (115.0, 0.0, -135.0), "#38bdf8", 160.0, 5.0)

        elif env_preset == "sunny-outdoor":
            try:
                sky = w_nodes.new("ShaderNodeTexSky")
                sky.sky_type = "NISHITA"
                sky.sun_elevation = math.radians(38.0)
                sky.sun_rotation = math.radians(35.0)
                w_links.new(sky.outputs["Color"], w_bg.inputs["Color"])
                w_bg.inputs["Strength"].default_value = 0.55
            except Exception:
                w_bg.inputs["Color"].default_value = hex_to_linear_rgba("#5ea8ff")
                w_bg.inputs["Strength"].default_value = 1.0

            add_light("DaylightSun", "SUN", (8.0, -6.0, 13.0), (35.0, 15.0, 30.0), "#fffaf0", 3.6)
            add_light("SkyBounce", "AREA", (-6.0, 6.0, 6.0), (60.0, 0.0, -135.0), "#bae6fd", 110.0, 6.0)
            add_floor("#d8e4f0", 0.38 if floor_reflective else 0.8, 0.12 if floor_reflective else 0.02)

        elif env_preset == "indoor-lab":
            w_bg.inputs["Color"].default_value = hex_to_linear_rgba("#cbd5e1")
            w_bg.inputs["Strength"].default_value = 0.75
            add_light("LabOverheadMain", "AREA", (0.0, 0.0, 9.0), (0.0, 0.0, 0.0), "#ffffff", 480.0, 8.0)
            add_light("LabFillLeft", "AREA", (-7.0, -4.0, 4.5), (65.0, 0.0, -55.0), "#e0f2fe", 180.0, 4.5)
            add_light("LabFillRight", "AREA", (7.0, -4.0, 4.5), (65.0, 0.0, 55.0), "#f8fafc", 180.0, 4.5)
            add_floor("#dbe3ec", 0.28 if floor_reflective else 0.72, 0.14 if floor_reflective else 0.04)

            # Clean neutral studio back wall
            bpy.ops.mesh.primitive_plane_add(size=36.0, location=(0.0, 11.0, 8.0), rotation=(math.radians(90.0), 0.0, 0.0))
            wall = bpy.context.active_object
            wall.name = "LabBackWall"
            wmat = bpy.data.materials.new("LabWallMat")
            wmat.use_nodes = True
            wbsdf = wmat.node_tree.nodes.get("Principled BSDF")
            if wbsdf:
                wbsdf.inputs["Base Color"].default_value = hex_to_linear_rgba("#e2e8f0")
                wbsdf.inputs["Roughness"].default_value = 0.88
            wall.data.materials.append(wmat)

        else:
            # dark-studio (Professor of How default)
            w_bg.inputs["Color"].default_value = hex_to_linear_rgba("#070b14")
            w_bg.inputs["Strength"].default_value = 0.55
            add_light("StudioKey", "AREA", (6.0, -7.0, 9.0), (48.0, 0.0, 38.0), "#fff5e4", 360.0, 4.5)
            add_light("StudioCyanRim", "AREA", (-7.0, 5.0, 4.5), (68.0, 0.0, -125.0), "#06b6d4", 310.0, 3.5)
            add_light("StudioAmberRim", "AREA", (6.5, 5.0, 3.8), (72.0, 0.0, 130.0), "#f59e0b", 260.0, 3.5)
            add_floor("#090e1a", 0.25 if floor_reflective else 0.85, 0.45 if floor_reflective else 0.1)
    else:
        # Even with an HDRI active, add a subtle studio floor unless outer-space
        if env_preset != "outer-space":
            add_floor("#0f172a", 0.25 if floor_reflective else 0.8, 0.35 if floor_reflective else 0.08)

    # 3. Helper to create/configure Blender 4.2 Principled BSDF materials
    def build_material(mat_name: str, mat_cfg: Dict[str, Any], has_xray: bool) -> Any:
        mat = bpy.data.materials.new(name=mat_name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba(
                mat_cfg.get("color", "#cbd5e1")
            )
            bsdf.inputs["Roughness"].default_value = float(mat_cfg.get("roughness", 0.35))
            bsdf.inputs["Metallic"].default_value = float(mat_cfg.get("metalness", 0.35))

            em_strength = float(mat_cfg.get("emissionStrength", 0.0))
            em_color = hex_to_linear_rgba(mat_cfg.get("emissionColor", "#000000"))
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = em_color
                bsdf.inputs["Emission Strength"].default_value = em_strength
            elif "Emission" in bsdf.inputs:
                bsdf.inputs["Emission"].default_value = em_color
                if "Emission Strength" in bsdf.inputs:
                    bsdf.inputs["Emission Strength"].default_value = em_strength

            bsdf.inputs["Alpha"].default_value = float(mat_cfg.get("opacity", 1.0))

        if has_xray:
            if hasattr(mat, "surface_render_method"):
                try:
                    mat.surface_render_method = "BLENDED"
                except Exception:
                    pass
            try:
                mat.blend_method = "BLEND"
            except Exception:
                pass
            try:
                mat.show_transparent_back = False
            except Exception:
                pass
        return mat

    def shade_smooth_safe(obj: Any) -> None:
        if obj.type != "MESH" or not obj.data:
            return
        for poly in obj.data.polygons:
            poly.use_smooth = True

    def create_procedural_mesh_children(obj_cfg: Dict[str, Any], wrapper: Any, mat: Any) -> List[Any]:
        otype = obj_cfg.get("type", "box")
        created: List[Any] = []

        if otype == "box":
            bpy.ops.mesh.primitive_cube_add(size=1.2)
            m = bpy.context.active_object
            created.append(m)
        elif otype == "sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(segments=36, ring_count=24, radius=0.65)
            m = bpy.context.active_object
            shade_smooth_safe(m)
            created.append(m)
        elif otype == "cylinder":
            bpy.ops.mesh.primitive_cylinder_add(vertices=40, radius=0.85, depth=3.2)
            m = bpy.context.active_object
            shade_smooth_safe(m)
            created.append(m)
        elif otype == "cone":
            bpy.ops.mesh.primitive_cone_add(vertices=36, radius1=0.75, depth=1.6)
            m = bpy.context.active_object
            shade_smooth_safe(m)
            created.append(m)
        elif otype == "torus":
            # Three.js TorusGeometry sits in XY plane (hole along Z -> Blender -Y)
            bpy.ops.mesh.primitive_torus_add(
                major_segments=48,
                minor_segments=18,
                major_radius=0.88,
                minor_radius=0.06,
                rotation=(math.radians(90.0), 0.0, 0.0),
            )
            m = bpy.context.active_object
            shade_smooth_safe(m)
            created.append(m)
        elif otype == "arrow":
            # Compound glowing 3D Force Arrow: shaft + cone tip pointing +Z (Three.js +Y)
            bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.085, depth=1.1, location=(0.0, 0.0, -0.2))
            shaft = bpy.context.active_object
            shade_smooth_safe(shaft)
            bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=0.22, depth=0.52, location=(0.0, 0.0, 0.58))
            head = bpy.context.active_object
            shade_smooth_safe(head)
            created.extend([shaft, head])
        elif otype == "ripple":
            # Flat glowing force ripple rings on ground XY plane
            for r_idx, rad in enumerate((0.55, 1.05, 1.55)):
                bpy.ops.mesh.primitive_torus_add(
                    major_segments=48,
                    minor_segments=14,
                    major_radius=rad,
                    minor_radius=0.032,
                    location=(0.0, 0.0, 0.02 + r_idx * 0.005),
                )
                ring = bpy.context.active_object
                shade_smooth_safe(ring)
                created.append(ring)
        else:
            bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.7)
            m = bpy.context.active_object
            shade_smooth_safe(m)
            created.append(m)

        for child in created:
            child.parent = wrapper
            child.data.materials.clear()
            child.data.materials.append(mat)
        return created

    def import_and_normalize_glb(
        obj_cfg: Dict[str, Any],
        wrapper: Any,
        has_xray: bool,
    ) -> Tuple[List[Any], List[Any]]:
        glb_path = str(obj_cfg.get("glbPath") or "").strip()
        glb_url = str(obj_cfg.get("glbUrl") or "").strip()
        resolved_file: Optional[str] = None

        if glb_path and os.path.isfile(glb_path):
            resolved_file = os.path.abspath(glb_path)
        elif glb_url.startswith(("http://", "https://")):
            resolved_file = download_asset(glb_url, tmp_models_dir, ext_hint=".glb")

        if not resolved_file or not os.path.isfile(resolved_file):
            print(f"[WARN] Falling back to proxy mesh for GLB '{obj_cfg.get('name')}'")
            fallback_mat = build_material(f"{obj_cfg.get('id')}_fallback", obj_cfg.get("material") or {}, has_xray)
            meshes = create_procedural_mesh_children({**obj_cfg, "type": "sphere"}, wrapper, fallback_mat)
            return meshes, [fallback_mat]

        before_objs = set(bpy.data.objects)
        try:
            bpy.ops.import_scene.gltf(filepath=resolved_file)
        except Exception as exc:
            print(f"[WARN] GLTF import failed for {resolved_file}: {exc}")
            fallback_mat = build_material(f"{obj_cfg.get('id')}_fallback", obj_cfg.get("material") or {}, has_xray)
            meshes = create_procedural_mesh_children({**obj_cfg, "type": "sphere"}, wrapper, fallback_mat)
            return meshes, [fallback_mat]

        new_objs = [o for o in bpy.data.objects if o not in before_objs]
        if not new_objs:
            fallback_mat = build_material(f"{obj_cfg.get('id')}_fallback", obj_cfg.get("material") or {}, has_xray)
            meshes = create_procedural_mesh_children({**obj_cfg, "type": "sphere"}, wrapper, fallback_mat)
            return meshes, [fallback_mat]

        # Parent top-level imported roots under a normalization pivot
        norm_pivot = bpy.data.objects.new(f"{obj_cfg.get('id')}_norm_pivot", None)
        collection.objects.link(norm_pivot)
        norm_pivot.parent = wrapper

        new_set = set(new_objs)
        for o in new_objs:
            if o.parent is None or o.parent not in new_set:
                o.parent = norm_pivot

        bpy.context.view_layer.update()

        # Compute combined world bounding box of imported meshes
        min_v = Vector((float("inf"), float("inf"), float("inf")))
        max_v = Vector((float("-inf"), float("-inf"), float("-inf")))
        mesh_objs = [o for o in new_objs if o.type == "MESH"]
        for m in mesh_objs:
            for corner in m.bound_box:
                wc = m.matrix_world @ Vector(corner)
                min_v.x = min(min_v.x, wc.x)
                min_v.y = min(min_v.y, wc.y)
                min_v.z = min(min_v.z, wc.z)
                max_v.x = max(max_v.x, wc.x)
                max_v.y = max(max_v.y, wc.y)
                max_v.z = max(max_v.z, wc.z)

        if math.isfinite(min_v.x) and math.isfinite(max_v.x):
            size = max_v - min_v
            max_dim = max(size.x, size.y, size.z, 1e-4)
            scale_factor = 2.0 / max_dim
            center = (min_v + max_v) * 0.5
            norm_pivot.scale = (scale_factor, scale_factor, scale_factor)
            norm_pivot.location = (
                -center.x * scale_factor,
                -center.y * scale_factor,
                -center.z * scale_factor,
            )

        # Collect unique materials on imported meshes for X-ray Alpha keyframing
        mat_cfg = obj_cfg.get("material") or {}
        collected_mats: List[Any] = []
        seen_mats = set()
        for m in mesh_objs:
            if not m.data.materials:
                default_mat = build_material(f"{obj_cfg.get('id')}_glbmat", mat_cfg, has_xray)
                m.data.materials.append(default_mat)
            for slot in m.material_slots:
                if slot.material and slot.material not in seen_mats:
                    seen_mats.add(slot.material)
                    slot.material.use_nodes = True
                    if has_xray:
                        if hasattr(slot.material, "surface_render_method"):
                            try:
                                slot.material.surface_render_method = "BLENDED"
                            except Exception:
                                pass
                        try:
                            slot.material.blend_method = "BLEND"
                        except Exception:
                            pass
                    collected_mats.append(slot.material)

        return mesh_objs, collected_mats

    # 4. Spawn All Scene Objects & Keyframe Transforms + X-Ray Opacity
    for idx, obj_cfg in enumerate(cfg.get("objects") or []):
        obj_id = str(obj_cfg.get("id") or f"obj_{idx}")
        obj_name = str(obj_cfg.get("name") or obj_id)
        obj_type = str(obj_cfg.get("type") or "box")
        keyframes = obj_cfg.get("keyframes") or []
        mat_cfg = obj_cfg.get("material") or {}

        has_xray = float(mat_cfg.get("opacity", 1.0)) < 0.999 or any(
            float(kf.get("opacity", 1.0)) < 0.999 for kf in keyframes
        )

        wrapper = bpy.data.objects.new(name=obj_name, object_data=None)
        wrapper.empty_display_type = "PLAIN_AXES"
        wrapper.rotation_mode = "XYZ"
        collection.objects.link(wrapper)

        if obj_type == "glb":
            _, obj_materials = import_and_normalize_glb(obj_cfg, wrapper, has_xray)
        else:
            mat = build_material(f"Mat_{obj_id}", mat_cfg, has_xray)
            create_procedural_mesh_children(obj_cfg, wrapper, mat)
            obj_materials = [mat]

        if not keyframes:
            keyframes = [
                {
                    "time": 0.0,
                    "position": [0.0, 1.4, 0.0],
                    "rotation": [0.0, 0.0, 0.0],
                    "scale": [1.0, 1.0, 1.0],
                    "opacity": float(mat_cfg.get("opacity", 1.0)),
                }
            ]

        for kf in sorted(keyframes, key=lambda k: float(k.get("time", 0.0))):
            frame = max(1, int(round(float(kf.get("time", 0.0)) * fps)) + 1)
            wrapper.location = three_pos_to_blender(kf.get("position", [0, 0, 0]))
            wrapper.rotation_euler = Euler(
                three_rot_to_blender(kf.get("rotation", [0, 0, 0])), "XYZ"
            )
            wrapper.scale = three_scale_to_blender(kf.get("scale", [1, 1, 1]))
            wrapper.keyframe_insert(data_path="location", frame=frame)
            wrapper.keyframe_insert(data_path="rotation_euler", frame=frame)
            wrapper.keyframe_insert(data_path="scale", frame=frame)

            alpha_val = max(0.0, min(1.0, float(kf.get("opacity", mat_cfg.get("opacity", 1.0)))))
            for mat in obj_materials:
                if mat.use_nodes and mat.node_tree:
                    bsdf = mat.node_tree.nodes.get("Principled BSDF")
                    if bsdf and "Alpha" in bsdf.inputs:
                        bsdf.inputs["Alpha"].default_value = alpha_val
                        bsdf.inputs["Alpha"].keyframe_insert(data_path="default_value", frame=frame)

    # 5. Setup MainCamera + CameraTarget Empty + TRACK_TO + FOV + Optional DOF
    cam_data = bpy.data.cameras.new(name="MainCamera")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 24.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 250.0

    cam_obj = bpy.data.objects.new(name="MainCamera", object_data=cam_data)
    collection.objects.link(cam_obj)
    scene.camera = cam_obj

    cam_target = bpy.data.objects.new(name="CameraTarget", object_data=None)
    cam_target.empty_display_type = "SPHERE"
    collection.objects.link(cam_target)

    track = cam_obj.constraints.new(type="TRACK_TO")
    track.target = cam_target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    if env_cfg.get("dofEnabled"):
        cam_data.dof.use_dof = True
        cam_data.dof.focus_object = cam_target
        cam_data.dof.aperture_fstop = 2.8

    cam_keyframes = cfg.get("cameraKeyframes") or [
        {"time": 0.0, "position": [4.8, 2.8, 6.2], "target": [0.0, 1.4, 0.0], "fov": 40.0}
    ]
    for ckf in sorted(cam_keyframes, key=lambda k: float(k.get("time", 0.0))):
        frame = max(1, int(round(float(ckf.get("time", 0.0)) * fps)) + 1)
        cam_obj.location = three_pos_to_blender(ckf.get("position", [4.8, 2.8, 6.2]))
        cam_obj.keyframe_insert(data_path="location", frame=frame)

        cam_target.location = three_pos_to_blender(ckf.get("target", [0.0, 1.4, 0.0]))
        cam_target.keyframe_insert(data_path="location", frame=frame)

        fov = float(ckf.get("fov", 40.0))
        cam_data.lens = compute_vertical_lens_mm(fov, cam_data.sensor_height)
        cam_data.keyframe_insert(data_path="lens", frame=frame)

    # 6. Render Raw MP4 directly with progress logging every 30 frames
    print(
        f"[INFO] Rendering {frame_end} frames ({scene.render.resolution_x}x{scene.render.resolution_y} @ {fps}fps) "
        f"with {scene.render.engine} (samples=12, raytracing=False) -> {raw_video_path}...",
        flush=True,
    )
    render_state = {"count": 0, "start": time.monotonic()}

    def _log_frame_progress(_scn: Any, *_args: Any) -> None:
        render_state["count"] += 1
        rendered = render_state["count"]
        if should_log_frame_progress(rendered, frame_end, interval=30):
            elapsed = time.monotonic() - render_state["start"]
            print(format_frame_progress(rendered, frame_end, elapsed), flush=True)

    bpy.app.handlers.render_post.append(_log_frame_progress)
    try:
        bpy.ops.render.render(animation=True)
    finally:
        if _log_frame_progress in bpy.app.handlers.render_post:
            bpy.app.handlers.render_post.remove(_log_frame_progress)

    # 7. Generate ASS Subtitles + Telemetry HUD & Mux Audio via FFmpeg
    ass_path = os.path.join(out_dir, "overlays.ass")
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(build_ass_overlays(cfg))
    print(f"[OK] Wrote ASS overlays: {ass_path}")

    final_video_path = os.path.join(out_dir, "final_blender_video.mp4")
    audio_path_cfg = str(cfg.get("audioPath") or "public/audio/vo.mp3").strip()
    has_audio = bool(audio_path_cfg and os.path.isfile(audio_path_cfg) and os.path.getsize(audio_path_cfg) > 128)

    # Use relative path for ffmpeg ass filter to avoid Windows/colon escaping issues
    rel_ass = os.path.relpath(ass_path, os.getcwd()).replace("\\", "/")
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        raw_video_path,
    ]
    if has_audio:
        ffmpeg_cmd.extend(["-i", os.path.abspath(audio_path_cfg)])
    ffmpeg_cmd.extend([
        "-vf",
        f"ass={rel_ass}",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
    ])
    if has_audio:
        ffmpeg_cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
    else:
        ffmpeg_cmd.extend(["-an"])
    ffmpeg_cmd.extend(["-movflags", "+faststart", final_video_path])

    print(f"[INFO] Running FFmpeg post-processing -> {final_video_path} (audio={'yes' if has_audio else 'no'})")
    subprocess.run(ffmpeg_cmd, check=True)
    print(f"[DONE] Final explainer video ready at {final_video_path}")


if __name__ == "__main__":
    cfg_arg = "blender/scene_config.json"
    if "--" in sys.argv:
        extra = sys.argv[sys.argv.index("--") + 1 :]
        if extra:
            cfg_arg = extra[0]
    render_scene_in_blender(cfg_arg)
