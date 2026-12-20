#!/usr/bin/env python3
"""
Render an Arabic poem (e.g. Rubah ibn al-Ajjaj's urjuzah) in a continuous,
calm vertical scrolling style over a real 8mm film background (1920x1080).

Features:
  - Loops real 8mm film background (-stream_loop -1) preserving black film
    borders and left 8mm sprocket hole without cropping.
  - Continuous, smooth vertical ascent y(t) tied via smoothed monotonic
    interpolation to forced-alignment timestamps (timings.json), so text
    never drifts ahead of or behind the recitation across 11+ minutes.
  - 2 to 3 lines visible simultaneously inside the safe area between the
    8mm film gate borders.
  - Short intro title card (Aref Ruqaa) that fades out gently as the first
    verse ascends from the bottom.
  - Matte filmic off-white (#E8E6DF), subtle soft shadow, slight optical edge
    softening, and unified film grain composited over both background and text.
"""

from __future__ import annotations

import argparse
import json
import math
import os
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


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def verify_font_installed(family_name: str) -> None:
    font_map = PangoCairo.font_map_get_default()
    families = {f.get_name() for f in font_map.list_families()}
    if family_name not in families:
        related = sorted(
            f for f in families
            if any(k in f.lower() for k in ("amiri", "aref", "ruqaa", "scheherazade", "arab", "naskh"))
        )
        raise RuntimeError(
            f"Required font '{family_name}' is not installed! "
            f"Found related families: {related}"
        )
    print(f"[render_scroll] Verified font installed: {family_name}", flush=True)


def render_pango_text_rgba(
    text: str,
    font_family: str,
    font_size_px: float,
    color_rgb: Tuple[int, int, int],
    opacity: float = 1.0,
    bold: bool = False,
    rtl: bool = True,
) -> Image.Image:
    """Render Arabic text with PangoCairo (HarfBuzz + FriBidi) to a padded RGBA PIL Image."""
    pad_x = 44
    pad_y = 44
    scratch = cairo.ImageSurface(cairo.FORMAT_ARGB32, 10, 10)
    ctx_s = cairo.Context(scratch)
    layout_s = PangoCairo.create_layout(ctx_s)
    pctx = layout_s.get_context()
    pctx.set_language(Pango.Language.from_string("ar"))
    pctx.set_base_dir(Pango.Direction.RTL if rtl else Pango.Direction.LTR)
    layout_s.set_auto_dir(False)

    weight = "Bold" if bold else "Regular"
    desc = Pango.FontDescription.from_string(f"{font_family} {weight}")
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

    buf = np.frombuffer(surf.get_data(), dtype=np.uint8).reshape((surf_h, surf_w, 4)).copy()
    rgba = np.empty_like(buf)
    rgba[..., 0] = buf[..., 2]
    rgba[..., 1] = buf[..., 1]
    rgba[..., 2] = buf[..., 0]
    rgba[..., 3] = buf[..., 3]

    alpha = rgba[..., 3].astype(np.float32) / 255.0
    mask = alpha > 0
    for c in range(3):
        ch = rgba[..., c].astype(np.float32)
        ch[mask] = np.clip(ch[mask] / alpha[mask], 0, 255)
        rgba[..., c] = ch.astype(np.uint8)

    return Image.fromarray(rgba, mode="RGBA")


def apply_filmic_text_treatment(
    img_rgba: Image.Image,
    shadow_offset: Tuple[int, int] = (0, 2),
    shadow_blur: float = 7.5,
    shadow_alpha: float = 0.52,
    edge_soften: float = 0.45,
) -> np.ndarray:
    """
    Give text an authentic 8mm optical-print look:
      - Very slight optical edge softening so glyphs don't look vector-sharp
      - Subtle dark soft shadow for readability over lighter 8mm sky areas
    Returns uint8 RGBA numpy array.
    """
    if edge_soften > 0:
        img_rgba = img_rgba.filter(ImageFilter.GaussianBlur(radius=edge_soften))

    alpha_mask = img_rgba.getchannel("A")
    shadow = Image.new("RGBA", img_rgba.size, (0, 0, 0, 0))
    scaled_alpha = alpha_mask.point(lambda a: int(round(a * shadow_alpha)))
    black_layer = Image.new("RGBA", img_rgba.size, (10, 10, 9, 255))
    black_layer.putalpha(scaled_alpha)

    ox, oy = shadow_offset
    shadow.paste(black_layer, (ox, oy))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=shadow_blur))

    composited = Image.alpha_composite(shadow, img_rgba)
    return np.asarray(composited, dtype=np.uint8)


def build_scroll_curve(
    verses: List[dict],
    total_frames: int,
    fps: int,
    line_spacing_px: float,
) -> np.ndarray:
    """
    Build a silky-smooth, strictly non-decreasing scroll curve S(f) in units of
    'line index' (float) for every frame f in [0, total_frames).

    At the midpoint of verse i (0-based), S(f) ≈ i, meaning verse i is centered
    at y_center. Before verse 0 starts, S(f) smoothly enters from below so verse 0
    rises gently into the reading center right as recitation begins.
    """
    n = len(verses)
    times = np.arange(total_frames, dtype=np.float64) / float(fps)

    # Anchor each verse i at its midpoint timestamp
    anchor_t = np.array(
        [0.5 * (float(v["start"]) + float(v["end"])) for v in verses],
        dtype=np.float64,
    )
    anchor_idx = np.arange(n, dtype=np.float64)

    # Compute median verse duration for natural lead-in / lead-out speed
    if n >= 2:
        diffs = np.diff(anchor_t)
        valid_diffs = diffs[diffs > 0.2]
        median_step = float(np.median(valid_diffs)) if len(valid_diffs) > 0 else 2.6
    else:
        median_step = 2.6

    # Ensure strictly increasing anchor_t for np.interp
    for i in range(1, n):
        if anchor_t[i] <= anchor_t[i - 1] + 0.05:
            anchor_t[i] = anchor_t[i - 1] + 0.05

    first_start = float(verses[0]["start"]) if n > 0 else 3.0
    # Keep verse 0 completely offscreen below (idx = -2.6) while the opening title card
    # is displayed, then begin ascending smoothly ~1.0s before recitation starts so it
    # reaches y_center right at anchor_t[0] with zero overlap against the title card.
    entry_t = max(0.0, first_start - 1.0)
    if entry_t >= anchor_t[0] - 0.5:
        entry_t = anchor_t[0] - 2.2 * median_step

    ext_t = np.concatenate([
        [min(-1.0, entry_t - 1.0), entry_t],
        anchor_t,
        [anchor_t[-1] + 3.0 * median_step],
    ])
    ext_idx = np.concatenate([
        [-2.6, -2.6],
        anchor_idx,
        [float(n - 1) + 3.0],
    ])

    raw_s = np.interp(times, ext_t, ext_idx)

    # Gaussian-smooth the scroll curve (sigma = 0.75s) so speed transitions between
    # shorter and longer lines are imperceptible and cinematic, while staying locked
    # to the alignment timestamps without drift.
    sigma_frames = max(1.0, 0.75 * fps)
    radius = int(math.ceil(3.0 * sigma_frames))
    if radius >= 1 and total_frames > 2 * radius + 1:
        x = np.arange(-radius, radius + 1, dtype=np.float64)
        kernel = np.exp(-0.5 * (x / sigma_frames) ** 2)
        kernel /= kernel.sum()
        # Pad with linear extrapolation to avoid edge flattening
        pad_left = raw_s[0] - (raw_s[1] - raw_s[0]) * np.arange(radius, 0, -1)
        pad_right = raw_s[-1] + (raw_s[-1] - raw_s[-2]) * np.arange(1, radius + 1)
        padded = np.concatenate([pad_left, raw_s, pad_right])
        smooth_s = np.convolve(padded, kernel, mode="valid")
    else:
        smooth_s = raw_s.copy()

    # Clamp maximum deviation from raw_s to ±0.18 lines and enforce monotonicity
    smooth_s = np.clip(smooth_s, raw_s - 0.18, raw_s + 0.18)
    smooth_s = np.maximum.accumulate(smooth_s)
    return smooth_s


def build_intro_card(
    title: str,
    poet: str,
    title_font: str,
    color_rgb: Tuple[int, int, int],
    safe_x_min: int,
    safe_x_max: int,
) -> Tuple[np.ndarray, int, int]:
    """Render the opening title card (title + poet) in Aref Ruqaa centered in the safe film gate."""
    safe_w = safe_x_max - safe_x_min
    center_x = (safe_x_min + safe_x_max) // 2

    # Auto-fit title size to safe width
    title_size = 86.0
    while title_size >= 52.0:
        t_img = render_pango_text_rgba(title, title_font, title_size, color_rgb, opacity=0.95, bold=True, rtl=True)
        if t_img.width <= safe_w - 80:
            break
        title_size -= 4.0

    p_img = render_pango_text_rgba(poet, title_font, 46.0, color_rgb, opacity=0.82, bold=False, rtl=True)

    gap = 18
    card_w = max(t_img.width, p_img.width)
    card_h = t_img.height + gap + p_img.height
    card = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    card.alpha_composite(t_img, ((card_w - t_img.width) // 2, 0))
    card.alpha_composite(p_img, ((card_w - p_img.width) // 2, t_img.height + gap))

    arr = apply_filmic_text_treatment(card, shadow_offset=(0, 3), shadow_blur=9.0, shadow_alpha=0.55, edge_soften=0.45)
    x0 = center_x - card_w // 2
    y0 = HEIGHT // 2 - card_h // 2 - 20
    return arr, x0, y0


def pre_render_verses(
    verses: List[dict],
    verse_font: str,
    color_rgb: Tuple[int, int, int],
    safe_x_min: int,
    safe_x_max: int,
    base_font_size: float = 60.0,
) -> List[Tuple[np.ndarray, int]]:
    """
    Pre-render every verse line once as (rgba_uint8_array, x_left).
    Each line is horizontally centered inside [safe_x_min, safe_x_max].
    """
    safe_w = safe_x_max - safe_x_min
    center_x = (safe_x_min + safe_x_max) // 2
    rendered: List[Tuple[np.ndarray, int]] = []

    for v in verses:
        h1 = v.get("hemistich1", "").strip()
        h2 = v.get("hemistich2", "").strip()
        text = f"{h1}   {h2}" if h2 else h1

        size = base_font_size
        while size >= 38.0:
            img = render_pango_text_rgba(text, verse_font, size, color_rgb, opacity=1.0, bold=False, rtl=True)
            if img.width <= safe_w - 40:
                break
            size -= 3.0

        arr = apply_filmic_text_treatment(img, shadow_offset=(0, 2), shadow_blur=7.5, shadow_alpha=0.52, edge_soften=0.45)
        x_left = center_x - arr.shape[1] // 2
        rendered.append((arr, x_left))

    return rendered


def blit_rgba(
    canvas: np.ndarray,
    sprite: np.ndarray,
    x0: int,
    y0: int,
    opacity: float,
) -> None:
    """Alpha-composite sprite onto an RGBA canvas (in-place) with scalar opacity."""
    if opacity <= 0.002:
        return
    sh, sw = sprite.shape[:2]
    ch, cw = canvas.shape[:2]

    dst_x1 = max(0, x0)
    dst_y1 = max(0, y0)
    dst_x2 = min(cw, x0 + sw)
    dst_y2 = min(ch, y0 + sh)
    if dst_x1 >= dst_x2 or dst_y1 >= dst_y2:
        return

    src_x1 = dst_x1 - x0
    src_y1 = dst_y1 - y0
    src_x2 = src_x1 + (dst_x2 - dst_x1)
    src_y2 = src_y1 + (dst_y2 - dst_y1)

    sub_src = sprite[src_y1:src_y2, src_x1:src_x2]
    sub_dst = canvas[dst_y1:dst_y2, dst_x1:dst_x2]

    # Fast path when destination region is currently empty (most lines never overlap)
    if not np.any(sub_dst[..., 3]):
        sub_dst[..., :3] = sub_src[..., :3]
        if opacity >= 0.998:
            sub_dst[..., 3] = sub_src[..., 3]
        else:
            sub_dst[..., 3] = np.clip(sub_src[..., 3].astype(np.float32) * opacity, 0, 255).astype(np.uint8)
        return

    # General Porter-Duff over compositing
    sa = (sub_src[..., 3:4].astype(np.float32) / 255.0) * opacity
    da = sub_dst[..., 3:4].astype(np.float32) / 255.0
    out_a = sa + da * (1.0 - sa)
    safe_out_a = np.where(out_a > 1e-5, out_a, 1.0)
    out_rgb = (
        sub_src[..., :3].astype(np.float32) * sa
        + sub_dst[..., :3].astype(np.float32) * da * (1.0 - sa)
    ) / safe_out_a
    sub_dst[..., :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    sub_dst[..., 3:4] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)


def render_overlay_frame(
    canvas: np.ndarray,
    t: float,
    scroll_idx: float,
    verse_sprites: List[Tuple[np.ndarray, int]],
    intro_sprite: np.ndarray,
    intro_x: int,
    intro_y: int,
    first_verse_start: float,
    line_spacing_px: float,
    y_center: float,
) -> None:
    """Populate RGBA overlay canvas for a single frame at time t."""
    canvas.fill(0)

    # 1. Opening title card (holds cleanly during intro lead-in, fades out smoothly before first line enters)
    intro_fade_end = max(1.8, first_verse_start - 0.15)
    intro_fade_start = max(0.7, intro_fade_end - 1.0)
    if t < intro_fade_end:
        if t < 0.55:
            intro_alpha = smoothstep(t / 0.55)
        elif t > intro_fade_start:
            intro_alpha = 1.0 - smoothstep((t - intro_fade_start) / max(0.2, intro_fade_end - intro_fade_start))
        else:
            intro_alpha = 1.0
        # Gentle upward drift as it fades out
        drift_y = 0
        if t > intro_fade_start:
            p = (t - intro_fade_start) / max(0.2, intro_fade_end - intro_fade_start)
            drift_y = -int(round(36.0 * smoothstep(p)))
        blit_rgba(canvas, intro_sprite, intro_x, intro_y + drift_y, intro_alpha)

    # 2. Scrolling verses (2 to 3 lines visible at once)
    # Only iterate lines whose vertical center falls within [-160, HEIGHT + 160]
    n = len(verse_sprites)
    min_i = max(0, int(math.floor(scroll_idx - (y_center + 160.0) / line_spacing_px)))
    max_i = min(n - 1, int(math.ceil(scroll_idx + (HEIGHT - y_center + 160.0) / line_spacing_px)))

    top_fade_end = 70.0
    top_fade_full = 220.0
    bot_fade_full = HEIGHT - 220.0
    bot_fade_end = HEIGHT - 70.0

    for i in range(min_i, max_i + 1):
        yc = y_center + (i - scroll_idx) * line_spacing_px
        if yc <= top_fade_end or yc >= bot_fade_end:
            continue

        # Smooth top/bottom optical edge fade
        if yc < top_fade_full:
            edge_a = smoothstep((yc - top_fade_end) / (top_fade_full - top_fade_end))
        elif yc > bot_fade_full:
            edge_a = smoothstep((bot_fade_end - yc) / (bot_fade_end - bot_fade_full))
        else:
            edge_a = 1.0

        # Subtle focal presence: active center line is ~0.95, neighboring lines ~0.76
        dist = abs(yc - y_center) / max(1.0, line_spacing_px)
        focus_a = 0.95 - 0.19 * smoothstep(min(1.0, dist))

        sprite, x_left = verse_sprites[i]
        y_top = int(round(yc - sprite.shape[0] / 2.0))
        blit_rgba(canvas, sprite, x_left, y_top, edge_a * focus_a)


def save_preview_frames(
    bg_video: Path,
    preview_dir: Path,
    preview_times: List[Tuple[str, float]],
    scroll_curve: np.ndarray,
    fps: int,
    verse_sprites: List[Tuple[np.ndarray, int]],
    intro_sprite: np.ndarray,
    intro_x: int,
    intro_y: int,
    first_verse_start: float,
    line_spacing_px: float,
    y_center: float,
) -> None:
    """Save static PNG preview frames composited over actual bg.mp4 frames."""
    preview_dir.mkdir(parents=True, exist_ok=True)
    canvas = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)

    for label, t in preview_times:
        f_idx = min(len(scroll_curve) - 1, max(0, int(round(t * fps))))
        # Extract corresponding frame from looped bg.mp4 with same gentle exposure pull
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-stream_loop", "-1",
            "-ss", f"{t:.3f}",
            "-i", str(bg_video),
            "-vf", f"scale={WIDTH}:{HEIGHT}:flags=lanczos,eq=brightness=-0.10:contrast=1.06",
            "-vframes", "1",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ]
        raw_bg = subprocess.check_output(cmd)
        bg_rgb = np.frombuffer(raw_bg, dtype=np.uint8).reshape((HEIGHT, WIDTH, 3)).astype(np.float32)

        render_overlay_frame(
            canvas, t, float(scroll_curve[f_idx]),
            verse_sprites, intro_sprite, intro_x, intro_y,
            first_verse_start, line_spacing_px, y_center,
        )
        ov_rgb = canvas[..., :3].astype(np.float32)
        ov_a = canvas[..., 3:4].astype(np.float32) / 255.0
        comp = np.clip(bg_rgb * (1.0 - ov_a) + ov_rgb * ov_a, 0, 255).astype(np.uint8)

        out_png = preview_dir / f"preview_{label}.png"
        Image.fromarray(comp, mode="RGB").save(out_png)
        print(f"[render_scroll] Saved preview PNG: {out_png}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render continuous vertical-scroll 8mm poetry video.")
    parser.add_argument("--poem", type=str, default="rubah", help="Poem slug under poems/<slug>/")
    parser.add_argument("--poems-dir", type=Path, default=Path("poems"))
    parser.add_argument("--timings", type=Path, default=None)
    parser.add_argument("--audio", type=Path, default=None)
    parser.add_argument("--bg-video", type=Path, default=None)
    parser.add_argument("--out-video", type=Path, default=None)
    parser.add_argument("--preview-dir", type=Path, default=None)
    parser.add_argument("--preview-seconds", type=float, default=0.0, help="If >0, render only first N seconds")
    parser.add_argument("--intro-lead-sec", type=float, default=None, help="Silent 8mm film intro lead-in before audio starts (seconds)")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--crf", type=int, default=20)
    parser.add_argument("--verse-font", type=str, default=None, help="Override verse font family")
    parser.add_argument("--title-font", type=str, default=None, help="Override title font family")
    args = parser.parse_args()

    poem_dir = args.poems_dir / args.poem
    manifest_path = poem_dir / "poem.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Poem manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cfg = manifest.get("scroll_config", {})

    title_font = args.title_font or cfg.get("title_font", "Aref Ruqaa")
    verse_font = args.verse_font or cfg.get("verse_font", "Amiri")
    text_color = hex_to_rgb(cfg.get("text_color", "#E8E6DF"))
    safe_x_min = int(cfg.get("safe_x_min", 280))
    safe_x_max = int(cfg.get("safe_x_max", 1640))
    line_spacing_px = float(cfg.get("line_spacing_px", 260))
    intro_lead_sec = float(args.intro_lead_sec if args.intro_lead_sec is not None else cfg.get("intro_lead_sec", 3.0))
    y_center = float(HEIGHT) * 0.50

    verify_font_installed(title_font)
    verify_font_installed(verse_font)

    out_dir = Path("out") / args.poem
    timings_path = args.timings or (out_dir / "timings.json")
    audio_path = args.audio or (poem_dir / manifest.get("audio", "audio.opus"))
    bg_video = args.bg_video or (poem_dir / manifest.get("bg_video", "assets/bg.mp4"))

    if not bg_video.exists():
        raise FileNotFoundError(f"Background 8mm video not found: {bg_video}")
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    data = json.loads(timings_path.read_text(encoding="utf-8"))
    raw_verses: List[dict] = data["verses"]

    # Shift all verse timestamps by +intro_lead_sec to match the delayed audio
    verses: List[dict] = []
    for v in raw_verses:
        vc = dict(v)
        vc["start"] = float(v["start"]) + intro_lead_sec
        vc["end"] = float(v["end"]) + intro_lead_sec
        verses.append(vc)

    full_duration = float(data["duration"]) + intro_lead_sec
    render_duration = min(full_duration, args.preview_seconds) if args.preview_seconds > 0 else full_duration

    suffix = f"_preview_{int(round(args.preview_seconds))}s" if args.preview_seconds > 0 else "_1080p"
    out_video = args.out_video or (out_dir / f"{args.poem}_scroll{suffix}.mp4")
    preview_dir = args.preview_dir or (out_dir / "previews")
    out_video.parent.mkdir(parents=True, exist_ok=True)

    fps = args.fps
    total_frames = int(math.ceil(render_duration * fps))
    first_verse_start = float(verses[0]["start"]) if verses else intro_lead_sec

    print(
        f"[render_scroll:{args.poem}] {len(verses)} lines, duration={render_duration:.2f}s "
        f"(intro_lead={intro_lead_sec:.1f}s, {total_frames} frames @ {fps}fps), fonts=({title_font} / {verse_font})",
        flush=True,
    )

    # Pre-render intro card and all verse lines
    intro_sprite, intro_x, intro_y = build_intro_card(
        manifest.get("title", args.poem),
        manifest.get("poet", ""),
        title_font,
        text_color,
        safe_x_min,
        safe_x_max,
    )
    verse_sprites = pre_render_verses(
        verses,
        verse_font,
        text_color,
        safe_x_min,
        safe_x_max,
        base_font_size=60.0,
    )
    print(f"[render_scroll:{args.poem}] Pre-rendered {len(verse_sprites)} verse sprites.", flush=True)

    # Build smooth monotonic scroll curve over the render duration
    scroll_curve = build_scroll_curve(verses, total_frames, fps, line_spacing_px)

    # Save 4 static preview PNGs (clean intro + early scroll + mid + late)
    preview_times = [
        ("01_intro", min(1.2, max(0.6, intro_lead_sec * 0.45))),
        ("02_start", min(first_verse_start + 3.5, render_duration * 0.35)),
        ("03_mid", render_duration * 0.50),
        ("04_late", min(render_duration - 2.0, render_duration * 0.85)),
    ]
    save_preview_frames(
        bg_video, preview_dir, preview_times, scroll_curve, fps,
        verse_sprites, intro_sprite, intro_x, intro_y,
        first_verse_start, line_spacing_px, y_center,
    )

    # FFmpeg filtergraph:
    #   [0:v] looped 8mm background -> ensure 1920x1080, gentle exposure pull for legibility
    #         while keeping black borders & sprocket hole untouched
    #   [1:v] raw RGBA scrolling text overlay piped from Python
    #   overlay + unified light film grain (noise) over BOTH text and background!
    #   [2:a:0] delayed by intro_lead_sec via adelay so title card plays over silent 8mm leader
    delay_ms = int(round(intro_lead_sec * 1000))
    if delay_ms > 0:
        filter_complex = (
            f"[0:v]scale={WIDTH}:{HEIGHT}:flags=lanczos,"
            f"eq=brightness=-0.10:contrast=1.06,format=rgba[bg];"
            f"[bg][1:v]overlay=0:0:shortest=1:format=auto,"
            f"noise=alls=7:allf=t+u,format=yuv420p[vout];"
            f"[2:a:0]adelay={delay_ms}:all=1[aout]"
        )
        audio_map = "[aout]"
    else:
        filter_complex = (
            f"[0:v]scale={WIDTH}:{HEIGHT}:flags=lanczos,"
            f"eq=brightness=-0.10:contrast=1.06,format=rgba[bg];"
            f"[bg][1:v]overlay=0:0:shortest=1:format=auto,"
            f"noise=alls=7:allf=t+u,format=yuv420p[vout]"
        )
        audio_map = "2:a:0"

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-stream_loop", "-1",
        "-i", str(bg_video),
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgba",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-r", str(fps),
        "-i", "pipe:0",
        "-i", str(audio_path),
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-map", audio_map,
        "-t", f"{render_duration:.3f}",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", str(args.crf),
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        str(out_video),
    ]

    print(f"[render_scroll] Launching FFmpeg ({total_frames} frames @ {fps}fps, CRF={args.crf})...", flush=True)
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    canvas = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
    try:
        for f_idx in range(total_frames):
            t = f_idx / float(fps)
            render_overlay_frame(
                canvas,
                t,
                float(scroll_curve[f_idx]),
                verse_sprites,
                intro_sprite,
                intro_x,
                intro_y,
                first_verse_start,
                line_spacing_px,
                y_center,
            )
            proc.stdin.write(canvas.tobytes())
            if (f_idx + 1) % (fps * 15) == 0:
                pct = 100.0 * (f_idx + 1) / total_frames
                print(f"[render_scroll] Encoded {(f_idx + 1) / fps:.1f}s / {render_duration:.1f}s ({pct:.1f}%)...", flush=True)
    finally:
        proc.stdin.close()

    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg exited with status {ret}")

    size_mb = out_video.stat().st_size / (1024 * 1024)
    print(f"[render_scroll:{args.poem}] Done! Saved {out_video} ({size_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
