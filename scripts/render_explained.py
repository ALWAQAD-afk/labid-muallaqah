#!/usr/bin/env python3
"""
Render Explained Split-Screen Mu'allaqah Video (1920x1080) with Scheherazade New
via PangoCairo (HarfBuzz/FriBidi) and FFmpeg H.264 (-tune stillimage).

Split-Screen Layout (1920x1080):
  - Same changing desert backgrounds and timings.json as v1
  - Right half (verse column): numbered 2-line verses (hemistich1 / hemistich2)
      * Active verse bright (#F2ECE1) in the center
      * Previous verse above and next verse below at ~35% opacity
  - Left half (explanation card): rounded dark semi-transparent box (~55% black)
    displaying the active verse's concise explanation from explanations.txt
    wrapped cleanly onto 2-4 short RTL lines with comfortable padding
  - Font: Scheherazade New ONLY (strictly verified, never Amiri)
  - Smooth ~0.4s fade transition between verses, then completely static hold
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cairo
import gi
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Pango, PangoCairo  # noqa: E402


WIDTH = 1920
HEIGHT = 1080
FONT_FAMILY = "Scheherazade New"
TEXT_COLOR_RGB = (242, 236, 225)  # #F2ECE1 warm ivory

# Split-screen geometry
RIGHT_ANCHOR_X = 1848       # Right edge of right-half verse lines (72px outer margin)
RIGHT_MIN_X = 996           # Left boundary of right-half verse column (36px gap from center)
RIGHT_MAX_W = RIGHT_ANCHOR_X - RIGHT_MIN_X  # 852px usable width
HEMISTICH2_INDENT = 44      # Subtle poetic indentation for the second hemistich

# Vertical centers for previous / active / next verses in the right column
PREV_VERSE_CY = 272
ACTIVE_VERSE_CY = 540
NEXT_VERSE_CY = 808

# Left-half explanation box geometry (centered in x in [0, 960])
BOX_W = 800
BOX_H = 420
BOX_X = 80                  # Left margin 80px, right edge 880px (80px gap from center 960)
BOX_Y = (HEIGHT - BOX_H) // 2  # 330..750, vertically centered at 540
BOX_RADIUS = 28
BOX_BG_ALPHA = 0.55         # ~55% black
BOX_PAD_X = 54
BOX_PAD_Y = 44

# Unicode Right-to-Left Mark to keep "1- ..." strictly RTL
RLM = "\u200f"


def verify_font_installed(family_name: str) -> None:
    font_map = PangoCairo.font_map_get_default()
    families = {f.get_name() for f in font_map.list_families()}
    if family_name not in families:
        available_arabic = sorted(
            f for f in families if "scheherazade" in f.lower() or "arab" in f.lower()
        )
        raise RuntimeError(
            f"Required font '{family_name}' is not installed! "
            f"Found related families: {available_arabic}"
        )
    print(f"[render_explained] Verified font installed: {family_name}", flush=True)


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 0.5 * (1.0 - math.cos(math.pi * t))


def parse_explanations(path: Path) -> Dict[int, str]:
    if not path.exists():
        raise FileNotFoundError(f"Explanations file not found: {path}")
    explanations: Dict[int, str] = {}
    pattern = re.compile(r"^\s*(\d+)\.\s*(.+?)\s*$")
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        m = pattern.match(line)
        if not m:
            raise ValueError(f"Malformed explanation at {path}:{line_no}: {line!r}")
        idx = int(m.group(1))
        explanations[idx] = m.group(2)
    return explanations


def _cairo_surface_to_pil_rgba(surf: cairo.ImageSurface) -> Image.Image:
    surf.flush()
    w = surf.get_width()
    h = surf.get_height()
    buf = np.frombuffer(surf.get_data(), dtype=np.uint8).reshape((h, w, 4)).copy()
    rgba = np.empty_like(buf)
    rgba[..., 0] = buf[..., 2]  # R
    rgba[..., 1] = buf[..., 1]  # G
    rgba[..., 2] = buf[..., 0]  # B
    rgba[..., 3] = buf[..., 3]  # A

    alpha = rgba[..., 3].astype(np.float32) / 255.0
    mask = alpha > 0
    for c in range(3):
        ch = rgba[..., c].astype(np.float32)
        ch[mask] = np.clip(ch[mask] / alpha[mask], 0, 255)
        rgba[..., c] = ch.astype(np.uint8)

    return Image.fromarray(rgba, mode="RGBA")


def render_pango_line_rgba(
    text: str,
    font_size_px: float,
    color_rgb: Tuple[int, int, int] = TEXT_COLOR_RGB,
    opacity: float = 1.0,
    bold: bool = False,
    rtl: bool = True,
) -> Image.Image:
    """Render a single line of text via PangoCairo (HarfBuzz + FriBidi) to a tightly padded RGBA image."""
    pad_x = 24
    pad_y = 24
    scratch = cairo.ImageSurface(cairo.FORMAT_ARGB32, 10, 10)
    ctx_s = cairo.Context(scratch)
    layout_s = PangoCairo.create_layout(ctx_s)
    pctx = layout_s.get_context()
    pctx.set_language(Pango.Language.from_string("ar"))
    pctx.set_base_dir(Pango.Direction.RTL if rtl else Pango.Direction.LTR)
    layout_s.set_auto_dir(False)

    weight = "Bold" if bold else "Regular"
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
    return _cairo_surface_to_pil_rgba(surf)


def render_pango_paragraph_rgba(
    text: str,
    max_width_px: int,
    max_height_px: int,
    start_font_size: float = 38.0,
    min_font_size: float = 28.0,
    color_rgb: Tuple[int, int, int] = TEXT_COLOR_RGB,
    opacity: float = 1.0,
) -> Image.Image:
    """
    Render wrapped RTL Arabic prose inside max_width_px x max_height_px,
    auto-fitting font size so it sits cleanly on 2 to 4 short balanced lines.
    """
    pad_x = 18
    pad_y = 20

    chosen_size = start_font_size
    chosen_spacing = int(round(start_font_size * 0.38 * Pango.SCALE))
    best_extents = None

    font_size = start_font_size
    while font_size >= min_font_size:
        scratch = cairo.ImageSurface(cairo.FORMAT_ARGB32, 10, 10)
        ctx_s = cairo.Context(scratch)
        layout_s = PangoCairo.create_layout(ctx_s)
        pctx = layout_s.get_context()
        pctx.set_language(Pango.Language.from_string("ar"))
        pctx.set_base_dir(Pango.Direction.RTL)
        layout_s.set_auto_dir(False)

        desc = Pango.FontDescription.from_string(f"{FONT_FAMILY} Regular")
        desc.set_absolute_size(int(round(font_size * Pango.SCALE)))
        layout_s.set_font_description(desc)
        layout_s.set_width(int(round(max_width_px * Pango.SCALE)))
        layout_s.set_wrap(Pango.WrapMode.WORD_CHAR)
        layout_s.set_alignment(Pango.Alignment.RIGHT)
        spacing = int(round(font_size * 0.36 * Pango.SCALE))
        layout_s.set_spacing(spacing)
        layout_s.set_text(text, -1)

        line_count = layout_s.get_line_count()
        ink, logical = layout_s.get_pixel_extents()
        min_x = min(ink.x, logical.x, 0)
        min_y = min(ink.y, logical.y, 0)
        max_x = max(ink.x + ink.width, logical.x + logical.width, max_width_px)
        max_y = max(ink.y + ink.height, logical.y + logical.height)
        total_h = max_y - min_y

        chosen_size = font_size
        chosen_spacing = spacing
        best_extents = (min_x, min_y, max_x, max_y)

        if line_count <= 4 and total_h <= max_height_px:
            break
        font_size -= 2.0

    assert best_extents is not None
    min_x, min_y, max_x, max_y = best_extents
    surf_w = max(1, (max_x - min_x) + 2 * pad_x)
    surf_h = max(1, (max_y - min_y) + 2 * pad_y)

    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, surf_w, surf_h)
    ctx = cairo.Context(surf)
    ctx.translate(pad_x - min_x, pad_y - min_y)

    layout = PangoCairo.create_layout(ctx)
    pctx2 = layout.get_context()
    pctx2.set_language(Pango.Language.from_string("ar"))
    pctx2.set_base_dir(Pango.Direction.RTL)
    layout.set_auto_dir(False)

    desc = Pango.FontDescription.from_string(f"{FONT_FAMILY} Regular")
    desc.set_absolute_size(int(round(chosen_size * Pango.SCALE)))
    layout.set_font_description(desc)
    layout.set_width(int(round(max_width_px * Pango.SCALE)))
    layout.set_wrap(Pango.WrapMode.WORD_CHAR)
    layout.set_alignment(Pango.Alignment.RIGHT)
    layout.set_spacing(chosen_spacing)
    layout.set_text(text, -1)

    r, g, b = color_rgb
    ctx.set_source_rgba(r / 255.0, g / 255.0, b / 255.0, opacity)
    PangoCairo.show_layout(ctx, layout)
    return _cairo_surface_to_pil_rgba(surf)


def add_subtle_shadow(
    img_rgba: Image.Image,
    offset: Tuple[int, int] = (0, 2),
    blur_radius: float = 4.5,
    shadow_alpha: float = 0.48,
) -> Image.Image:
    """Composite a subtle dark drop shadow beneath an RGBA text layer for crisp readability."""
    alpha_mask = img_rgba.getchannel("A")
    shadow = Image.new("RGBA", img_rgba.size, (0, 0, 0, 0))
    scaled_alpha = alpha_mask.point(lambda a: int(round(a * shadow_alpha)))
    black_layer = Image.new("RGBA", img_rgba.size, (0, 0, 0, 255))
    black_layer.putalpha(scaled_alpha)

    ox, oy = offset
    shadow.paste(black_layer, (ox, oy))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return Image.alpha_composite(shadow, img_rgba)


def prepare_background(
    img_path: Path, darken_alpha: float, title_layer: Image.Image
) -> np.ndarray:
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
    im = im.filter(ImageFilter.GaussianBlur(radius=1.4))

    arr = np.asarray(im, dtype=np.float32)
    arr *= 1.0 - darken_alpha

    # Subtle radial vignette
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
    title_img = render_pango_line_rgba(
        title_text,
        font_size_px=32,
        color_rgb=TEXT_COLOR_RGB,
        opacity=0.60,
        bold=False,
        rtl=True,
    )
    title_img = add_subtle_shadow(title_img, offset=(0, 2), blur_radius=4.0, shadow_alpha=0.38)
    x = (WIDTH - title_img.width) // 2
    y = 32
    canvas.alpha_composite(title_img, (x, y))
    return canvas


def build_panel_layer() -> Tuple[np.ndarray, np.ndarray]:
    """
    Build the static split-screen chrome layer:
      - Left half: rounded dark semi-transparent explanation card (55% black) with delicate border
      - Center: whisper-quiet vertical divider hairline
    Returned as (rgb_float32, alpha_float32) for fast compositing.
    """
    # Draw at 2x supersampling for ultra-smooth rounded corners
    scale = 2
    hi = Image.new("RGBA", (WIDTH * scale, HEIGHT * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(hi)

    box_alpha_u8 = int(round(255 * BOX_BG_ALPHA))
    x0, y0 = BOX_X * scale, BOX_Y * scale
    x1, y1 = (BOX_X + BOX_W) * scale, (BOX_Y + BOX_H) * scale
    draw.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=BOX_RADIUS * scale,
        fill=(0, 0, 0, box_alpha_u8),
        outline=(TEXT_COLOR_RGB[0], TEXT_COLOR_RGB[1], TEXT_COLOR_RGB[2], 26),
        width=2,
    )

    panel = hi.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)

    # Very subtle vertical divider at x=960 fading out at top/bottom
    div_arr = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
    y_top, y_bot = 165, 915
    ys = np.arange(y_top, y_bot)
    norm = (ys - y_top) / float(y_bot - y_top)
    env = np.sin(math.pi * norm) ** 0.7
    div_arr[ys, 960, 0] = TEXT_COLOR_RGB[0]
    div_arr[ys, 960, 1] = TEXT_COLOR_RGB[1]
    div_arr[ys, 960, 2] = TEXT_COLOR_RGB[2]
    div_arr[ys, 960, 3] = np.clip(env * 30.0, 0, 255).astype(np.uint8)
    panel = Image.alpha_composite(panel, Image.fromarray(div_arr, mode="RGBA"))

    arr = np.asarray(panel, dtype=np.uint8)
    rgb = arr[..., :3].astype(np.float32)
    alpha = arr[..., 3:4].astype(np.float32) / 255.0
    return rgb, alpha


def _render_two_line_verse_block(
    canvas: Image.Image,
    verse: dict,
    center_y: int,
    start_font_size: float,
    min_font_size: float,
    opacity: float,
    line_gap_ratio: float,
) -> None:
    """Render a numbered 2-line verse (hemistich1 above hemistich2) into the right column."""
    line1_text = f"{RLM}{verse['index']}-{RLM} {verse['hemistich1']}"
    line2_text = verse["hemistich2"]

    font_size = start_font_size
    while font_size >= min_font_size:
        h1 = render_pango_line_rgba(
            line1_text, font_size_px=font_size, color_rgb=TEXT_COLOR_RGB, opacity=opacity, rtl=True
        )
        h2 = render_pango_line_rgba(
            line2_text, font_size_px=font_size, color_rgb=TEXT_COLOR_RGB, opacity=opacity, rtl=True
        )
        if h1.width <= RIGHT_MAX_W and h2.width <= RIGHT_MAX_W:
            break
        font_size -= 2.0

    # Right-align line 1 to RIGHT_ANCHOR_X; subtly indent line 2 while keeping inside [RIGHT_MIN_X, RIGHT_ANCHOR_X]
    x1 = max(RIGHT_MIN_X, RIGHT_ANCHOR_X - h1.width)
    x2 = max(RIGHT_MIN_X, (RIGHT_ANCHOR_X - HEMISTICH2_INDENT) - h2.width)

    # Vertical placement centered around center_y
    step_y = int(round(font_size * line_gap_ratio))
    y1 = center_y - step_y // 2 - h1.height // 2
    y2 = center_y + step_y // 2 - h2.height // 2

    canvas.alpha_composite(h1, (x1, y1))
    canvas.alpha_composite(h2, (x2, y2))


def build_explained_text_overlay(
    verses: List[dict],
    explanations: Dict[int, str],
    v_pos: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Render the dynamic text layer for verse position v_pos (0-indexed):
      - Right half: previous verse (35%), active verse (100%), next verse (35%)
      - Left half: active verse explanation centered inside the explanation card
      - Bottom center: quiet verse counter (e.g. 1 / 88)
    Returned as (rgb_float32, alpha_float32).
    """
    total = len(verses)
    active_v = verses[v_pos]
    prev_v = verses[v_pos - 1] if v_pos > 0 else None
    next_v = verses[v_pos + 1] if v_pos + 1 < total else None

    canvas = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))

    # 1. Right column: previous (dimmed 35%), active (bright 100%), next (dimmed 35%)
    if prev_v is not None:
        _render_two_line_verse_block(
            canvas,
            prev_v,
            center_y=PREV_VERSE_CY,
            start_font_size=34.0,
            min_font_size=26.0,
            opacity=0.35,
            line_gap_ratio=1.65,
        )

    _render_two_line_verse_block(
        canvas,
        active_v,
        center_y=ACTIVE_VERSE_CY,
        start_font_size=46.0,
        min_font_size=34.0,
        opacity=1.0,
        line_gap_ratio=1.72,
    )

    if next_v is not None:
        _render_two_line_verse_block(
            canvas,
            next_v,
            center_y=NEXT_VERSE_CY,
            start_font_size=34.0,
            min_font_size=26.0,
            opacity=0.35,
            line_gap_ratio=1.65,
        )

    # 2. Left half: explanation text inside the rounded box
    exp_text = explanations[active_v["index"]]
    inner_w = BOX_W - 2 * BOX_PAD_X
    inner_h = BOX_H - 2 * BOX_PAD_Y
    exp_img = render_pango_paragraph_rgba(
        exp_text,
        max_width_px=inner_w,
        max_height_px=inner_h,
        start_font_size=38.0,
        min_font_size=28.0,
        color_rgb=TEXT_COLOR_RGB,
        opacity=0.96,
    )
    # Right-align inside the padded box area, vertically centered inside BOX_Y..BOX_Y+BOX_H
    exp_x = BOX_X + BOX_PAD_X + (inner_w - exp_img.width) // 2
    exp_y = BOX_Y + (BOX_H - exp_img.height) // 2
    canvas.alpha_composite(exp_img, (exp_x, exp_y))

    # 3. Bottom center quiet verse counter
    counter_text = f"{active_v['index']} / {total}"
    cnt_img = render_pango_line_rgba(
        counter_text,
        font_size_px=26,
        color_rgb=TEXT_COLOR_RGB,
        opacity=0.55,
        bold=False,
        rtl=False,
    )
    cx = (WIDTH - cnt_img.width) // 2
    cy = HEIGHT - 96
    canvas.alpha_composite(cnt_img, (cx, cy))

    # Apply subtle dark shadow across the text layer for crispness
    canvas = add_subtle_shadow(canvas, offset=(0, 2), blur_radius=4.5, shadow_alpha=0.46)

    arr = np.asarray(canvas, dtype=np.uint8)
    rgb = arr[..., :3].astype(np.float32)
    alpha = arr[..., 3:4].astype(np.float32) / 255.0
    return rgb, alpha


def composite_rgba(
    base_rgb: np.ndarray,
    ov_rgb: np.ndarray,
    ov_alpha: np.ndarray,
    fade: float,
) -> np.ndarray:
    a = ov_alpha * fade
    out = base_rgb.astype(np.float32) * (1.0 - a) + ov_rgb * a
    return np.clip(out, 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render Explained Split-Screen Mu'allaqah 1080p video via PangoCairo + FFmpeg."
    )
    parser.add_argument("--poem", type=str, default="labid", help="Poem slug under poems/<slug>/")
    parser.add_argument("--poems-dir", type=Path, default=Path("poems"))
    parser.add_argument("--timings", type=Path, default=None)
    parser.add_argument("--explanations", type=Path, default=None)
    parser.add_argument("--audio", type=Path, default=None)
    parser.add_argument("--out-video", type=Path, default=None)
    parser.add_argument("--preview-dir", type=Path, default=None)
    parser.add_argument("--fps", type=int, default=15, choices=[10, 15])
    parser.add_argument("--crf", type=int, default=26)
    parser.add_argument("--fade-sec", type=float, default=0.4, help="Total transition fade duration in seconds")
    parser.add_argument("--bg-xfade-sec", type=float, default=1.5)
    args = parser.parse_args()

    verify_font_installed(FONT_FAMILY)

    poem_dir = args.poems_dir / args.poem
    manifest_path = poem_dir / "poem.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Poem manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    out_dir = Path("out") / f"{args.poem}-explained"
    timings_path = args.timings or (out_dir / "timings.json")
    explanations_path = args.explanations or (poem_dir / "explanations.txt")
    audio_path = args.audio or (poem_dir / manifest.get("audio", "audio.opus"))
    out_video = args.out_video or (out_dir / f"{args.poem}-muallaqah-explained.mp4")
    preview_dir = args.preview_dir or (out_dir / "previews")

    data = json.loads(timings_path.read_text(encoding="utf-8"))
    verses: List[dict] = data["verses"]
    total_verses = len(verses)
    duration = float(data["duration"])
    title_text = manifest.get("title") or data.get("title") or args.poem
    sections: List[dict] = manifest.get("sections", [])
    if not sections:
        raise ValueError(f"No sections defined in {manifest_path}")

    explanations = parse_explanations(explanations_path)
    missing = [v["index"] for v in verses if v["index"] not in explanations]
    if missing:
        raise ValueError(f"Missing explanations for verse indices: {missing[:10]}")

    fps = args.fps
    total_frames = int(math.ceil(duration * fps))

    out_video.parent.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[render_explained:{args.poem}] Preparing {len(sections)} background(s), quiet header, and split-screen card...",
        flush=True,
    )
    title_layer = build_title_layer(title_text)
    panel_rgb, panel_alpha = build_panel_layer()

    bg_plain: Dict[int, np.ndarray] = {}
    bg_plain_bytes: Dict[int, bytes] = {}
    bg_with_panel: Dict[int, np.ndarray] = {}
    for bg_id, sec in enumerate(sections, 1):
        bg_path = poem_dir / sec["bg"]
        if not bg_path.exists():
            raise FileNotFoundError(f"Missing background image: {bg_path}")
        darken = float(sec.get("darken", 0.50))
        plain = prepare_background(bg_path, darken, title_layer)
        bg_plain[bg_id] = plain
        bg_plain_bytes[bg_id] = plain.tobytes()
        bg_with_panel[bg_id] = composite_rgba(plain, panel_rgb, panel_alpha, 1.0)

    # Background crossfade midpoints between adjacent sections
    transitions: List[Tuple[float, int, int]] = []
    for i in range(total_verses - 1):
        b_cur = int(verses[i].get("bg", 1))
        b_nxt = int(verses[i + 1].get("bg", 1))
        if b_cur != b_nxt:
            t_mid = 0.5 * (verses[i]["end"] + verses[i + 1]["start"])
            transitions.append((t_mid, b_cur, b_nxt))

    half_xf = args.bg_xfade_sec / 2.0

    def get_bg_state(t: float) -> Tuple[int, Optional[Tuple[int, int, float]]]:
        for t_mid, b_from, b_to in transitions:
            if (t_mid - half_xf) < t < (t_mid + half_xf):
                a = smoothstep((t - (t_mid - half_xf)) / args.bg_xfade_sec)
                return 0, (b_from, b_to, a)
        cur_bg = int(verses[0].get("bg", 1)) if verses else 1
        for t_mid, _b_from, b_to in transitions:
            if t >= t_mid + half_xf:
                cur_bg = b_to
        return cur_bg, None

    # Save visual preview PNGs (1 per section, showing full split-screen layout)
    for bg_id, _sec in enumerate(sections, 1):
        sec_positions = [i for i, v in enumerate(verses) if int(v.get("bg", 1)) == bg_id]
        if not sec_positions:
            continue
        pos = sec_positions[0] if bg_id == 1 else sec_positions[len(sec_positions) // 2]
        ov_rgb, ov_alpha = build_explained_text_overlay(verses, explanations, pos)
        frame_rgb = composite_rgba(bg_with_panel[bg_id], ov_rgb, ov_alpha, 1.0)
        out_png = preview_dir / f"preview_explained_s{bg_id}_v{verses[pos]['index']:02d}.png"
        Image.fromarray(frame_rgb, mode="RGB").save(out_png)
        print(f"[render_explained:{args.poem}] Saved preview frame: {out_png}", flush=True)

    # First and last verse boundaries for smooth panel fade-in/out at intro/outro
    first_start = verses[0]["start"] if verses else 0.0
    last_end = verses[-1]["end"] if verses else duration
    half_fade = args.fade_sec / 2.0  # 0.2s out + 0.2s in = 0.4s clean transition without Arabic ghosting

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
    print(
        f"[render_explained] Starting FFmpeg ({total_frames} frames @ {fps}fps, CRF={args.crf}, -tune stillimage)...",
        flush=True,
    )
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    v_ptr = 0
    cached_v_pos: Optional[int] = None
    cached_ov_rgb: Optional[np.ndarray] = None
    cached_ov_alpha: Optional[np.ndarray] = None
    cached_static_key: Optional[Tuple[int, int]] = None  # (v_pos, bg_id)
    cached_static_bytes: Optional[bytes] = None

    try:
        for f_idx in range(total_frames):
            t = f_idx / fps

            while v_ptr < total_verses and t >= verses[v_ptr]["end"]:
                v_ptr += 1

            active_pos = (
                v_ptr
                if (v_ptr < total_verses and verses[v_ptr]["start"] <= t < verses[v_ptr]["end"])
                else None
            )

            static_bg_id, xfade_info = get_bg_state(t)

            if active_pos is None:
                if static_bg_id != 0:
                    proc.stdin.write(bg_plain_bytes[static_bg_id])
                else:
                    b1, b2, a = xfade_info  # type: ignore[misc]
                    blended = (
                        bg_plain[b1].astype(np.float32) * (1.0 - a)
                        + bg_plain[b2].astype(np.float32) * a
                    )
                    proc.stdin.write(np.clip(blended, 0, 255).astype(np.uint8).tobytes())
            else:
                if cached_v_pos != active_pos:
                    cached_ov_rgb, cached_ov_alpha = build_explained_text_overlay(
                        verses, explanations, active_pos
                    )
                    cached_v_pos = active_pos
                    cached_static_key = None
                    cached_static_bytes = None

                active_v = verses[active_pos]
                v_start = active_v["start"]
                v_end = active_v["end"]
                v_dur = max(0.05, v_end - v_start)

                # Intro/outro panel fade (only at very first verse start and very last verse end)
                if active_pos == 0 and t < first_start + args.fade_sec:
                    panel_fade = smoothstep((t - first_start) / args.fade_sec)
                    text_fade = panel_fade
                elif active_pos == total_verses - 1 and t > last_end - args.fade_sec:
                    panel_fade = smoothstep((last_end - t) / args.fade_sec)
                    text_fade = panel_fade
                else:
                    panel_fade = 1.0
                    eff_half = min(half_fade, v_dur / 3.0)
                    if t < v_start + eff_half:
                        text_fade = smoothstep((t - v_start) / eff_half)
                    elif t > v_end - eff_half:
                        text_fade = smoothstep((v_end - t) / eff_half)
                    else:
                        text_fade = 1.0

                if static_bg_id != 0 and panel_fade >= 0.9999 and text_fade >= 0.9999:
                    # Fast path: 100% static frame -> reuse precomputed bytes
                    key = (active_pos, static_bg_id)
                    if cached_static_key != key:
                        frame_rgb = composite_rgba(
                            bg_with_panel[static_bg_id],
                            cached_ov_rgb,  # type: ignore[arg-type]
                            cached_ov_alpha,  # type: ignore[arg-type]
                            1.0,
                        )
                        cached_static_bytes = frame_rgb.tobytes()
                        cached_static_key = key
                    proc.stdin.write(cached_static_bytes)  # type: ignore[arg-type]
                else:
                    if static_bg_id != 0:
                        if panel_fade >= 0.9999:
                            cur_bg = bg_with_panel[static_bg_id]
                        else:
                            cur_bg = composite_rgba(
                                bg_plain[static_bg_id], panel_rgb, panel_alpha, panel_fade
                            )
                    else:
                        b1, b2, a = xfade_info  # type: ignore[misc]
                        if panel_fade >= 0.9999:
                            cur_bg = np.clip(
                                bg_with_panel[b1].astype(np.float32) * (1.0 - a)
                                + bg_with_panel[b2].astype(np.float32) * a,
                                0,
                                255,
                            ).astype(np.uint8)
                        else:
                            plain_blended = np.clip(
                                bg_plain[b1].astype(np.float32) * (1.0 - a)
                                + bg_plain[b2].astype(np.float32) * a,
                                0,
                                255,
                            ).astype(np.uint8)
                            cur_bg = composite_rgba(plain_blended, panel_rgb, panel_alpha, panel_fade)

                    frame_rgb = composite_rgba(
                        cur_bg,
                        cached_ov_rgb,  # type: ignore[arg-type]
                        cached_ov_alpha,  # type: ignore[arg-type]
                        text_fade,
                    )
                    proc.stdin.write(frame_rgb.tobytes())

            if (f_idx + 1) % (fps * 60) == 0:
                pct = 100.0 * (f_idx + 1) / total_frames
                print(
                    f"[render_explained] Encoded {(f_idx + 1) // fps}s / {int(duration)}s ({pct:.1f}%)...",
                    flush=True,
                )
    finally:
        proc.stdin.close()

    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg exited with status {ret}")

    size_mb = out_video.stat().st_size / (1024 * 1024)
    print(
        f"[render_explained:{args.poem}] Done! Video saved to {out_video} ({size_mb:.2f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
