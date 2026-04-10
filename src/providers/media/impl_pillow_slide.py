from __future__ import annotations

from pathlib import Path

from src.providers.media.base import MediaAssetClient

# Sentinel tokens used to pass scene metadata via the prompt string.
# The ABC stays unchanged; the Pillow client parses these; other clients
# receive the full string and treat it as a plain text prompt.
_SEP = "||"
_T_TITLE = "||TITLE||"
_T_NARRATION = "||NARRATION||"
_T_END = "||END||"

# macOS font candidates — (path, face_index)
_FONTS_BOLD: list[tuple[str, int]] = [
    ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
    ("/System/Library/Fonts/Helvetica.ttc", 0),
    ("/System/Library/Fonts/SFCompactDisplay-Bold.otf", 0),
    ("/System/Library/Fonts/SFNS.ttf", 0),
]
_FONTS_REGULAR: list[tuple[str, int]] = [
    ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
    ("/System/Library/Fonts/Helvetica.ttc", 0),
    ("/System/Library/Fonts/SFNS.ttf", 0),
]
_FONTS_MONO: list[tuple[str, int]] = [
    ("/System/Library/Fonts/SFNSMono.ttf", 0),
    ("/System/Library/Fonts/Menlo.ttc", 0),
    ("/System/Library/Fonts/Monaco.ttf", 0),
    ("/System/Library/Fonts/Courier New.ttf", 0),
]

# Design tokens
_COLOR_BG_TOP = (10, 16, 42)
_COLOR_BG_BOTTOM = (18, 28, 62)
_COLOR_ACCENT = (0, 122, 255)
_COLOR_TITLE = (240, 242, 248)
_COLOR_NARRATION = (180, 190, 210)
_COLOR_SCENE_NUM = (120, 140, 180)
_COLOR_WATERMARK = (60, 75, 110)

_ACCENT_X = 100
_ACCENT_W = 8
_MARGIN_LEFT = 132
_MARGIN_RIGHT = 120


def _load_font(candidates: list[tuple[str, int]], size: int):
    from PIL import ImageFont
    for path, idx in candidates:
        try:
            return ImageFont.truetype(path, size=size, index=idx)
        except (OSError, IOError):
            pass
    return ImageFont.load_default(size=size)


def _wrap_text(text: str, font, draw, max_px: int) -> list[str]:
    """Greedy word-wrap — returns list of lines fitting within max_px."""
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


def _parse_prompt(prompt: str) -> tuple[str, str, str]:
    """Extract (title, narration, raw_prompt) from a structured prompt string."""
    if not prompt.startswith(_T_TITLE):
        return "", "", prompt
    end_idx = prompt.find(_T_END)
    if end_idx == -1:
        return "", "", prompt
    meta = prompt[:end_idx]
    raw = prompt[end_idx + len(_T_END):].strip()
    title = ""
    narration = ""
    after_title = meta[len(_T_TITLE):]
    if _T_NARRATION in after_title:
        parts = after_title.split(_T_NARRATION, 1)
        title = parts[0].strip()
        narration = parts[1].strip()
    else:
        title = after_title.strip()
    return title, narration, raw


class PillowSlideClient(MediaAssetClient):
    """Generates professional dark-slide backgrounds using Pillow only.

    Each slide shows the scene title as a large heading and the narration
    as body text, on a dark navy gradient with an accent bar.  No model
    downloads required — uses only Pillow (already installed as a dependency
    of the diffusers extra, or installable via the pillow_slide extra).
    """

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        project_name: str = "",
    ):
        self.width = width
        self.height = height
        self.project_name = project_name

    def generate_image(self, *, prompt: str, output_path: Path, negative_prompt: str | None = None) -> Path:
        from PIL import Image, ImageDraw

        title, narration, raw_prompt = _parse_prompt(prompt)

        # Derive a display title from raw_prompt when none is injected
        if not title:
            title = raw_prompt.split(".")[0].strip()[:80]

        # Derive scene number from output_path (e.g. scene_0003.png → "03")
        stem = Path(output_path).stem  # "scene_0003"
        scene_num = ""
        if stem.startswith("scene_"):
            try:
                scene_num = f"SCENE {int(stem.split('_', 1)[1]):02d}"
            except ValueError:
                pass

        img = Image.new("RGB", (self.width, self.height))
        draw = ImageDraw.Draw(img)

        self._draw_gradient(img)
        self._draw_accent_bar(draw)
        self._draw_content(draw, title, narration, scene_num)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        img.save(str(output_path), "PNG")
        return Path(output_path)

    def generate_video_clip(self, *, prompt: str, duration_s: float, output_path: Path, negative_prompt: str | None = None) -> Path:
        raise NotImplementedError(
            "PillowSlideClient only generates still images. "
            "Use ImageStage + render_scene_sequence_video instead."
        )

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _draw_gradient(self, img) -> None:
        """Scanline vertical gradient from _COLOR_BG_TOP to _COLOR_BG_BOTTOM."""
        from PIL import Image
        w, h = img.size
        r0, g0, b0 = _COLOR_BG_TOP
        r1, g1, b1 = _COLOR_BG_BOTTOM
        for y in range(h):
            t = y / max(h - 1, 1)
            r = int(r0 + (r1 - r0) * t)
            g = int(g0 + (g1 - g0) * t)
            b = int(b0 + (b1 - b0) * t)
            # draw a 1-pixel-high stripe
            stripe = Image.new("RGB", (w, 1), (r, g, b))
            img.paste(stripe, (0, y))

    def _draw_accent_bar(self, draw) -> None:
        draw.rectangle(
            [(_ACCENT_X, 0), (_ACCENT_X + _ACCENT_W, self.height)],
            fill=_COLOR_ACCENT,
        )

    def _draw_content(self, draw, title: str, narration: str, scene_num: str) -> None:
        usable_w = self.width - _MARGIN_LEFT - _MARGIN_RIGHT

        font_title = _load_font(_FONTS_BOLD, 68)
        font_narration = _load_font(_FONTS_REGULAR, 36)
        font_small = _load_font(_FONTS_MONO, 22)

        # Scene number — top right
        if scene_num:
            sw = draw.textlength(scene_num, font=font_small)
            draw.text(
                (self.width - _MARGIN_RIGHT - sw, 60),
                scene_num,
                font=font_small,
                fill=_COLOR_SCENE_NUM,
            )

        # Title — up to 2 lines
        title_lines = _wrap_text(title, font_title, draw, usable_w)[:2]
        y = 200
        for line in title_lines:
            draw.text((_MARGIN_LEFT, y), line, font=font_title, fill=_COLOR_TITLE)
            y += 80

        # Blue divider
        div_y = y + 20
        draw.rectangle(
            [(_MARGIN_LEFT, div_y), (_MARGIN_LEFT + 400, div_y + 2)],
            fill=_COLOR_ACCENT,
        )

        # Narration — up to 5 lines
        if narration:
            y = div_y + 40
            narration_lines = _wrap_text(narration, font_narration, draw, usable_w)[:5]
            for line in narration_lines:
                draw.text((_MARGIN_LEFT, y), line, font=font_narration, fill=_COLOR_NARRATION)
                y += 48

        # Watermark — bottom right
        if self.project_name:
            label = self.project_name
            ww = draw.textlength(label, font=font_small)
            draw.text(
                (self.width - _MARGIN_RIGHT - ww, self.height - 50),
                label,
                font=font_small,
                fill=_COLOR_WATERMARK,
            )
