from __future__ import annotations

from pathlib import Path


def _load_font(size: int):
    """Load a system font at the given size, falling back to default."""
    from PIL import ImageFont
    candidates = [
        ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
        ("/System/Library/Fonts/Helvetica.ttc", 0),
        ("/System/Library/Fonts/SFNS.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 0),
    ]
    for path, idx in candidates:
        try:
            return ImageFont.truetype(path, size=size, index=idx)
        except (OSError, IOError):
            pass
    return ImageFont.load_default(size=size)


def _wrap_text(text: str, font, draw, max_px: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        test = " ".join(current + [word])
        w = draw.textlength(test, font=font)
        if w > max_px and current:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    return lines


def generate_subtitle_png(
    text: str,
    output_path: Path,
    width: int = 1920,
    height: int = 1080,
    font_size: int = 46,
    margin_bottom: int = 50,
    max_width_frac: float = 0.85,
) -> Path:
    """Generate a full-resolution RGBA PNG with subtitle text at the bottom.

    The background is fully transparent; only the text + box are visible.
    Composite with FFmpeg overlay=x=0:y=0:format=auto to burn it in.
    """
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font = _load_font(font_size)

    max_text_px = int(width * max_width_frac)
    lines = _wrap_text(text, font, draw, max_text_px)

    line_h = font_size + 10
    padding = 18
    box_h = len(lines) * line_h + padding * 2
    box_w = max(draw.textlength(ln, font=font) for ln in lines) + padding * 2
    box_x = (width - box_w) // 2
    box_y = height - box_h - margin_bottom

    # Semi-transparent black background box
    draw.rectangle(
        [(box_x - 8, box_y - 8), (box_x + box_w + 8, box_y + box_h + 8)],
        fill=(0, 0, 0, 165),
    )

    y = box_y + padding
    for line in lines:
        lw = draw.textlength(line, font=font)
        x = (width - lw) // 2
        draw.text((x, y), line, font=font, fill=(255, 255, 255, 255))
        y += line_h

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(output_path), "PNG")
    return output_path


def generate_all_subtitle_pngs(
    subtitles: object,
    output_dir: Path,
    width: int = 1920,
    height: int = 1080,
) -> list[tuple[Path, float, float]]:
    """Generate one transparent RGBA PNG per subtitle cue.

    Returns list of (png_path, start_time_s, end_time_s).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    result: list[tuple[Path, float, float]] = []
    for cue in subtitles.cues:  # type: ignore[attr-defined]
        png_path = output_dir / f"sub_{cue.cue_index:04d}.png"
        if not png_path.exists():
            generate_subtitle_png(cue.text, png_path, width=width, height=height)
        result.append((png_path, float(cue.start_time_s), float(cue.end_time_s)))
    return result


def composite_title_on_image(
    image_path: Path,
    title: str,
    font_size: int = 52,
    margin_top: int = 40,
) -> Path:
    """Overlay the scene title text at the top of an image (in-place).

    Uses a semi-transparent black box so it works on any background.
    Returns the same image_path.
    """
    if not title:
        return image_path

    from PIL import Image, ImageDraw

    img = Image.open(str(image_path)).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _load_font(font_size)

    w, h = img.size
    max_text_px = int(w * 0.8)
    lines = _wrap_text(title, font, draw, max_text_px)[:2]

    line_h = font_size + 8
    padding = 16
    box_h = len(lines) * line_h + padding * 2
    box_w = max(draw.textlength(ln, font=font) for ln in lines) + padding * 2
    box_x = (w - box_w) // 2
    box_y = margin_top

    # Semi-transparent overlay box
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    overlay_draw.rectangle(
        [(box_x - 8, box_y - 8), (box_x + box_w + 8, box_y + box_h + 8)],
        fill=(0, 0, 0, 180),
    )
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img)

    y = box_y + padding
    for line in lines:
        lw = draw.textlength(line, font=font)
        x = (w - lw) // 2
        draw.text((x, y), line, font=font, fill=(255, 255, 255))
        y += line_h

    img.save(str(image_path), "PNG")
    return image_path
