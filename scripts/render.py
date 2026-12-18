#!/usr/bin/env python3
"""
Render Mu'allaqat Labid ibn Rabi'ah (1920x1080) with Scheherazade New via PangoCairo (HarfBuzz/FriBidi)
and FFmpeg H.264 (-tune stillimage).

Features:
  - 3 desert backgrounds with smooth crossfade transitions:
      bg1.jpg (verses 1–21,  50% dark overlay)
      bg2.jpg (verses 22–53, 55% dark overlay)
      bg3.jpg (verses 54–88, 30% dark overlay)
  - Scheherazade New font strictly verified (never Amiri)
  - Warm ivory (#F2ECE1) with subtle soft shadow
  - Classic staggered poetic hemistich layout (upper-right / lower-left), proper RTL & full tashkeel
  - Quiet top title and bottom verse counter (e.g. 1 / 88)
  - Smooth 0.5s fade-in / fade-out per verse
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cairo
import gi
import numpy as np
from PIL import Image, ImageFilter

gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Pango, PangoCairo  # noqa: E402


WIDTH = 1920
HEIGHT = 1080
FONT_FAMILY = "Scheherazade New"
TEXT_COLOR_RGB = (242, 236, 225)  # #F2ECE1 warm ivory


def verify_font_installed(family_name: str) -> None:
    font_map = PangoCairo.font_map_get_default()
    families = {f.get_name() for f in font_map.list_families()}
    if family_name not in families:
        available_arabic = sorted(f for f in families if "scheherazade" in f.lower() or "arab" in f.lower())
        raise RuntimeError(
            f"Required font '{family_name}' is not installed! "
            f"Found related families: {available_arabic}"
        )
    print(f"[render] Verified font installed: {family_name}", flush=True)


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 0.5 * (1.0 - math.cos(math.pi * t))


def render_pango_text_rgba(
    text: str,
    font_size_px: float,
    color_rgb: Tuple[int, int, int] = TEXT_COLOR_RGB,
    opacity: float = 1.0,
    bold: bool = False,
    rtl: bool = True,
) -> Image.Image:
    """Render a single line of text with PangoCairo (HarfBuzz + FriBidi) to a tightly padded RGBA PIL Image."""
    # Use a generous scratch surface to measure exact ink & logical extents
    pad_x = 40
    pad_y = 40
    scratch = cairo.ImageSurface(cairo.FORMAT_ARGB32, 10, 10)
    ctx_s = cairo.Context(scratch)
    layout_s = PangoCairo.create_layout(ctx_s)
    pctx = layout_s.get_context()
    pctx.set_language(Pango.Language.from_string("ar"))
    pctx.set_base_dir(Pango.Direction.RTL if rtl else Pango.Direction.LTR)
    layout_s.set_auto_dir(False)

    weight = "Bold" if bold else "Regular"
    # Pango absolute size uses Pango units (px * Pango.SCALE)
    desc = Pango.FontDescription.from_string(f"{FONT_FAMILY} {weight}")
    desc.set_absolute_size(int(round(font_size_px * Pango.SCALE)))
    layout_s.set_font_description(desc)
    layout_s.set_text(text, -1)

    ink, logical = layout_s.get_pixel_extents()
    min_x = min(ink.x, logical.x, 0)
    min_y = min(ink.y, logical.y, 0)
    max_x = max(ink.x + ink.width, logical.x + logical.width)
    max_y = max(ink.y + ink.height, logical.y + logical.height)

    surf_w = max(1, (max_x - min_x) + 2 * pad_x)
    surf_h = max(1, (max_y - min_y) + 2 * pad_y)

    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, surf_w, surf_h)
    ctx = cairo.Context(surf)
    ctx.translate(pad_x - min_x, pad_y - min_y)

    layout = PangoCairo.create_layout(ctx)
    pctx2 = layout.get_context()
    pctx2.set_language(Pango.Language.from_string("ar"))
    pctx2.set_base_dir(Pango.Direction.RTL if rtl else Pango.Direction.LTR)
    layout.set_auto_dir(False)
    layout.set_font_description(desc)
    layout.set_text(text, -1)

    r, g, b = color_rgb
    ctx.set_source_rgba(r / 255.0, g / 255.0, b / 255.0, opacity)
    PangoCairo.show_layout(ctx, layout)
    surf.flush()

    # Convert Cairo premultiplied BGRA (on little-endian) to straight RGBA PIL Image
    buf = np.frombuffer(surf.get_data(), dtype=np.uint8).reshape((surf_h, surf_w, 4)).copy()
    bgra = buf
    rgba = np.empty_like(bgra)
    rgba[..., 0] = bgra[..., 2]  # R
    rgba[..., 1] = bgra[..., 1]  # G
    rgba[..., 2] = bgra[..., 0]  # B
    rgba[..., 3] = bgra[..., 3]  # A

    # Un-premultiply RGB where alpha > 0
    alpha = rgba[..., 3].astype(np.float32) / 255.0
    mask = alpha > 0
    for c in range(3):
        ch = rgba[..., c].astype(np.float32)
        ch[mask] = np.clip(ch[mask] / alpha[mask], 0, 255)
        rgba[..., c] = ch.astype(np.uint8)

    return Image.fromarray(rgba, mode="RGBA")


def add_subtle_shadow(img_rgba: Image.Image, offset: Tuple[int, int] = (0, 3), blur_radius: float = 5.5, shadow_alpha: float = 0.42) -> Image.Image:
    """Composite a very subtle soft drop shadow beneath an RGBA text layer."""
    alpha_mask = img_rgba.getchannel("A")
    shadow = Image.new("RGBA", img_rgba.size, (0, 0, 0, 0))
    scaled_alpha = alpha_mask.point(lambda a: int(round(a * shadow_alpha)))
    black_layer = Image.new("RGBA", img_rgba.size, (0, 0, 0, 255))
    black_layer.putalpha(scaled_alpha)

    ox, oy = offset
    shadow.paste(black_layer, (ox, oy))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return Image.alpha_composite(shadow, img_rgba)


def prepare_background(img_path: Path, darken_alpha: float, title_layer: Image.Image) -> np.ndarray:
    """Cover-fit image to 1920x1080, lightly smooth, apply dark overlay + gentle vignette + quiet top title."""
    im = Image.open(img_path).convert("RGB")
    src_w, src_h = im.size
    scale = max(WIDTH / src_w, HEIGHT / src_h)
    new_w = int(round(src_w * scale))
    new_h = int(round(src_h * scale))
    im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)

    left = (new_w - WIDTH) // 2
    top = (new_h - HEIGHT) // 2
    im = im.crop((left, top, left + WIDTH, top + HEIGHT))

    # Very light blur so upscaled 612px desert scenes look cinematic and smooth
    im = im.filter(ImageFilter.GaussianBlur(radius=1.4))

    arr = np.asarray(im, dtype=np.float32)
    # Apply requested darkening overlay
    arr *= 1.0 - darken_alpha

    # Very subtle radial vignette (max ~14% darkening at far corners only)
    yy, xx = np.ogrid[0:HEIGHT, 0:WIDTH]
    nx = (xx - WIDTH / 2.0) / (WIDTH / 2.0)
    ny = (yy - HEIGHT / 2.0) / (HEIGHT / 2.0)
    r2 = nx * nx + ny * ny
    vignette = 1.0 - 0.14 * np.clip((r2 - 0.55) / 1.45, 0.0, 1.0)
    arr *= vignette[..., None]

    base_rgba = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    base_rgba = Image.alpha_composite(base_rgba, title_layer)
    return np.asarray(base_rgba.convert("RGB"), dtype=np.uint8)


def build_title_layer(title_text: str) -> Image.Image:
    """Create the quiet persistent header layer for the top of the frame."""
    canvas = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    title_img = render_pango_text_rgba(
        title_text,
        font_size_px=34,
        color_rgb=TEXT_COLOR_RGB,
        opacity=0.60,
        bold=False,
        rtl=True,
    )
    title_img = add_subtle_shadow(title_img, offset=(0, 2), blur_radius=4.0, shadow_alpha=0.35)
    x = (WIDTH - title_img.width) // 2
    y = 44
    canvas.alpha_composite(title_img, (x, y))
    return canvas


def build_verse_overlay(
    hemistich1: str,
    hemistich2: str,
    index: int,
    total: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Render a verse (staggered poetic layout + bottom counter) as (rgb_uint8, alpha_float32)
    over a 1920x1080 canvas.
    """
    canvas = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))

    # Choose comfortable font size; auto-fit if either hemistich is unusually wide
    font_size = 64.0
    max_hemistich_w = 1320
    while font_size >= 48.0:
        h1_img = render_pango_text_rgba(hemistich1, font_size_px=font_size, color_rgb=TEXT_COLOR_RGB, opacity=1.0, rtl=True)
        h2_img = render_pango_text_rgba(hemistich2, font_size_px=font_size, color_rgb=TEXT_COLOR_RGB, opacity=1.0, rtl=True)
        if h1_img.width <= max_hemistich_w and h2_img.width <= max_hemistich_w:
            break
        font_size -= 3.0

    # Staggered poetic positioning (التدرج الشعري المعروف):
    # Hemistich 1: upper-right slightly shifted
    # Hemistich 2: lower-left slightly shifted
    right_anchor = 1680  # Right edge of hemistich 1 (240px margin)
    left_anchor = 240    # Left edge of hemistich 2 (240px margin)

    x1 = max(140, right_anchor - h1_img.width)
    x2 = min(WIDTH - 140 - h2_img.width, left_anchor)

    y1 = int(round(HEIGHT * 0.365)) - h1_img.height // 2
    y2 = int(round(HEIGHT * 0.585)) - h2_img.height // 2

    canvas.alpha_composite(h1_img, (x1, y1))
    canvas.alpha_composite(h2_img, (x2, y2))

    # Quiet verse number at bottom center (e.g. 1 / 88)
    counter_text = f"{index} / {total}"
    cnt_img = render_pango_text_rgba(
        counter_text,
        font_size_px=28,
        color_rgb=TEXT_COLOR_RGB,
        opacity=0.58,
        bold=False,
        rtl=False,
    )
    cx = (WIDTH - cnt_img.width) // 2
    cy = HEIGHT - 108
    canvas.alpha_composite(cnt_img, (cx, cy))

    # Apply subtle shadow to the whole verse overlay
    canvas = add_subtle_shadow(canvas, offset=(0, 3), blur_radius=6.0, shadow_alpha=0.45)

    arr = np.asarray(canvas, dtype=np.uint8)
    rgb = arr[..., :3].astype(np.float32)
    alpha = arr[..., 3:4].astype(np.float32) / 255.0
    return rgb, alpha


def composite_frame(bg_rgb: np.ndarray, ov_rgb: np.ndarray, ov_alpha: np.ndarray, fade: float) -> np.ndarray:
    a = ov_alpha * fade
    out = bg_rgb.astype(np.float32) * (1.0 - a) + ov_rgb * a
    return np.clip(out, 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a Mu'allaqah 1080p video via PangoCairo + FFmpeg.")
    parser.add_argument("--poem", type=str, default="labid", help="Poem slug under poems/<slug>/")
    parser.add_argument("--poems-dir", type=Path, default=Path("poems"))
    parser.add_argument("--timings", type=Path, default=None)
    parser.add_argument("--audio", type=Path, default=None)
    parser.add_argument("--out-video", type=Path, default=None)
    parser.add_argument("--preview-dir", type=Path, default=None)
    parser.add_argument("--fps", type=int, default=24, choices=[15, 24])
    parser.add_argument("--crf", type=int, default=25)
    parser.add_argument("--fade-sec", type=float, default=0.5)
    parser.add_argument("--bg-xfade-sec", type=float, default=1.5)
    args = parser.parse_args()

    verify_font_installed(FONT_FAMILY)

    poem_dir = args.poems_dir / args.poem
    manifest_path = poem_dir / "poem.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Poem manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    out_dir = Path("out") / args.poem
    timings_path = args.timings or (out_dir / "timings.json")
    audio_path = args.audio or (poem_dir / manifest.get("audio", "audio.opus"))
    out_video = args.out_video or (out_dir / f"{args.poem}_1080p.mp4")
    preview_dir = args.preview_dir or (out_dir / "previews")

    data = json.loads(timings_path.read_text(encoding="utf-8"))
    verses: List[dict] = data["verses"]
    total_verses = len(verses)
    duration = float(data["duration"])
    title_text = manifest.get("title") or data.get("title") or args.poem
    sections: List[dict] = manifest.get("sections", [])
    if not sections:
        raise ValueError(f"No sections defined in {manifest_path}")

    fps = args.fps
    total_frames = int(math.ceil(duration * fps))

    out_video.parent.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    print(f"[render:{args.poem}] Preparing {len(sections)} background(s) and quiet header...", flush=True)
    title_layer = build_title_layer(title_text)
    bg_arrays: Dict[int, np.ndarray] = {}
    bg_bytes: Dict[int, bytes] = {}
    for bg_id, sec in enumerate(sections, 1):
        bg_path = poem_dir / sec["bg"]
        if not bg_path.exists():
            raise FileNotFoundError(f"Missing background image: {bg_path}")
        darken = float(sec.get("darken", 0.50))
        bg_arrays[bg_id] = prepare_background(bg_path, darken, title_layer)
        bg_bytes[bg_id] = bg_arrays[bg_id].tobytes()

    # Determine background crossfade transition midpoints between any adjacent sections
    transitions: List[Tuple[float, int, int]] = []
    for i in range(total_verses - 1):
        b_cur = int(verses[i].get("bg", 1))
        b_nxt = int(verses[i + 1].get("bg", 1))
        if b_cur != b_nxt:
            t_mid = 0.5 * (verses[i]["end"] + verses[i + 1]["start"])
            transitions.append((t_mid, b_cur, b_nxt))

    half_xf = args.bg_xfade_sec / 2.0

    def get_bg_state(t: float) -> Tuple[int, Optional[Tuple[int, int, float]]]:
        """Return (static_bg_id, None) or (0, (bg_from, bg_to, blend_alpha))."""
        for t_mid, b_from, b_to in transitions:
            if (t_mid - half_xf) < t < (t_mid + half_xf):
                a = smoothstep((t - (t_mid - half_xf)) / args.bg_xfade_sec)
                return 0, (b_from, b_to, a)
        cur_bg = int(verses[0].get("bg", 1)) if verses else 1
        for t_mid, _b_from, b_to in transitions:
            if t >= t_mid + half_xf:
                cur_bg = b_to
        return cur_bg, None

    # Save 1 visual preview PNG per section (middle verse of each section, or verse 1 for section 1)
    for bg_id, sec in enumerate(sections, 1):
        sec_verses = [v for v in verses if int(v.get("bg", 1)) == bg_id]
        if not sec_verses:
            continue
        v_match = sec_verses[0] if bg_id == 1 else sec_verses[len(sec_verses) // 2]
        ov_rgb, ov_alpha = build_verse_overlay(
            v_match["hemistich1"], v_match["hemistich2"], v_match["index"], total_verses
        )
        frame_rgb = composite_frame(bg_arrays[bg_id], ov_rgb, ov_alpha, 1.0)
        out_png = preview_dir / f"preview_s{bg_id}_v{v_match['index']:02d}.png"
        Image.fromarray(frame_rgb, mode="RGB").save(out_png)
        print(f"[render:{args.poem}] Saved preview frame: {out_png}", flush=True)

    # Launch FFmpeg encoding pipeline
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-r", str(fps),
        "-i", "pipe:0",
        "-i", str(audio_path),
        "-c:v", "libx264",
        "-preset", "medium",
        "-tune", "stillimage",
        "-crf", str(args.crf),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "128k",
        "-shortest",
        "-movflags", "+faststart",
        str(out_video),
    ]
    print(f"[render] Starting FFmpeg ({total_frames} frames @ {fps}fps, CRF={args.crf}, -tune stillimage)...", flush=True)
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    # Stream frames efficiently: cache current verse overlay and static full-opacity bytes
    v_ptr = 0
    cached_v_idx: Optional[int] = None
    cached_ov_rgb: Optional[np.ndarray] = None
    cached_ov_alpha: Optional[np.ndarray] = None
    cached_static_key: Optional[Tuple[int, int]] = None  # (verse_idx, bg_id)
    cached_static_bytes: Optional[bytes] = None

    try:
        for f_idx in range(total_frames):
            t = f_idx / fps

            # Advance verse pointer
            while v_ptr < total_verses and t >= verses[v_ptr]["end"]:
                v_ptr += 1

            active_v = verses[v_ptr] if (v_ptr < total_verses and verses[v_ptr]["start"] <= t < verses[v_ptr]["end"]) else None

            static_bg_id, xfade_info = get_bg_state(t)

            if active_v is None:
                # Plain background (or crossfading background)
                if static_bg_id != 0:
                    proc.stdin.write(bg_bytes[static_bg_id])
                else:
                    b1, b2, a = xfade_info  # type: ignore[misc]
                    blended = (
                        bg_arrays[b1].astype(np.float32) * (1.0 - a)
                        + bg_arrays[b2].astype(np.float32) * a
                    )
                    proc.stdin.write(np.clip(blended, 0, 255).astype(np.uint8).tobytes())
            else:
                v_idx = active_v["index"]
                if cached_v_idx != v_idx:
                    cached_ov_rgb, cached_ov_alpha = build_verse_overlay(
                        active_v["hemistich1"], active_v["hemistich2"], v_idx, total_verses
                    )
                    cached_v_idx = v_idx
                    cached_static_key = None
                    cached_static_bytes = None

                v_start = active_v["start"]
                v_end = active_v["end"]
                v_dur = max(0.05, v_end - v_start)
                eff_fade = min(args.fade_sec, v_dur / 3.0)

                if t < v_start + eff_fade:
                    v_fade = smoothstep((t - v_start) / eff_fade)
                elif t > v_end - eff_fade:
                    v_fade = smoothstep((v_end - t) / eff_fade)
                else:
                    v_fade = 1.0

                if static_bg_id != 0 and v_fade >= 0.9999:
                    # Fast path: 100% static verse frame -> reuse precomputed bytes!
                    key = (v_idx, static_bg_id)
                    if cached_static_key != key:
                        frame_rgb = composite_frame(
                            bg_arrays[static_bg_id], cached_ov_rgb, cached_ov_alpha, 1.0  # type: ignore[arg-type]
                        )
                        cached_static_bytes = frame_rgb.tobytes()
                        cached_static_key = key
                    proc.stdin.write(cached_static_bytes)  # type: ignore[arg-type]
                else:
                    if static_bg_id != 0:
                        cur_bg = bg_arrays[static_bg_id]
                    else:
                        b1, b2, a = xfade_info  # type: ignore[misc]
                        cur_bg = np.clip(
                            bg_arrays[b1].astype(np.float32) * (1.0 - a)
                            + bg_arrays[b2].astype(np.float32) * a,
                            0,
                            255,
                        ).astype(np.uint8)
                    frame_rgb = composite_frame(
                        cur_bg, cached_ov_rgb, cached_ov_alpha, v_fade  # type: ignore[arg-type]
                    )
                    proc.stdin.write(frame_rgb.tobytes())

            if (f_idx + 1) % (fps * 60) == 0:
                pct = 100.0 * (f_idx + 1) / total_frames
                print(f"[render] Encoded {(f_idx + 1) // fps}s / {int(duration)}s ({pct:.1f}%)...", flush=True)
    finally:
        proc.stdin.close()

    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg exited with status {ret}")

    size_mb = out_video.stat().st_size / (1024 * 1024)
    print(f"[render:{args.poem}] Done! Video saved to {out_video} ({size_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
