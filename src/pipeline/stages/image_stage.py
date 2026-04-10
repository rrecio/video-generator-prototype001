from __future__ import annotations

from pathlib import Path

from src.domain.schemas import ScenePlanV1, ScriptV1
from src.providers.media.base import MediaAssetClient
from src.render.subtitle_overlay import composite_title_on_image

# Quality tags appended to every AI image/video prompt (short — leaves room for scene content).
_AI_QUALITY_TAGS = "cinematic, photorealistic, sharp focus, 8k uhd, dramatic lighting"

# SDXL CLIP encoder silently truncates at 77 tokens (~55 words).
_PROMPT_MAX_WORDS = 50

_DEFAULT_NEGATIVE = (
    "blurry, low quality, distorted, watermark, text overlay, "
    "ugly, deformed, oversaturated, noisy, grain, duplicate"
)


def _is_pillow_client(media: MediaAssetClient) -> bool:
    """True when the client renders text slides (PillowSlideClient)."""
    return type(media).__name__ == "PillowSlideClient"


def _build_pillow_prompt(
    raw_parts: list[str],
    title: str,
    narration: str,
) -> str:
    """Sentinel-encoded prompt consumed by PillowSlideClient."""
    safe_title = title.replace("||", " ")
    safe_narration = narration.replace("||", " ")
    base = ". ".join(p for p in raw_parts if p)
    return f"||TITLE||{safe_title}||NARRATION||{safe_narration}||END||\n{base}"


def _truncate_to_words(text: str, max_words: int = _PROMPT_MAX_WORDS) -> str:
    """Truncate to at most max_words words to stay within SDXL's 77-token CLIP limit."""
    words = text.split()
    return " ".join(words[:max_words]) if len(words) > max_words else text


def _build_ai_prompt(
    raw_parts: list[str],
    visual_description: str,
    title: str,
    narration: str = "",
) -> str:
    """Build a SDXL/FLUX-quality prompt that fits within the 77-token CLIP limit.

    Priority order (most scene-specific first):
      1. background_prompt — richest visual specification
      2. narration hint   — first 8 words ground the scene in what's being said
      3. quality tags     — always kept, abbreviated
    """
    bg = raw_parts[0].strip().rstrip(".") if raw_parts else ""
    narration_hint = " ".join(narration.split()[:8]) if narration else ""
    # camera + visual_intent as secondary (may be truncated)
    secondary = ", ".join(
        p.strip().rstrip(".") for p in raw_parts[1:] if p.strip()
    )
    parts = [p for p in [bg, narration_hint, secondary] if p]
    base = _truncate_to_words(", ".join(parts), max_words=_PROMPT_MAX_WORDS)
    return f"{base}, {_AI_QUALITY_TAGS}"


class ImageStage:
    """Generate one background image (or video clip) per scene."""

    def __init__(self, media: MediaAssetClient):
        self.media = media
        self._use_pillow = _is_pillow_client(media)

    def run(
        self,
        scene_plan: ScenePlanV1,
        output_dir: Path,
        script: ScriptV1 | None = None,
    ) -> dict[int, Path]:
        visuals_dir = output_dir / "visuals"
        visuals_dir.mkdir(parents=True, exist_ok=True)
        _script_scenes = {s.scene_index: s for s in script.scenes} if script else {}
        images: dict[int, Path] = {}

        for scene in scene_plan.scenes:
            # Use .mp4 extension when the client generates video clips
            ext = ".mp4" if self._client_produces_video() else ".png"
            path = visuals_dir / f"scene_{scene.scene_index:04d}{ext}"

            if not path.exists():
                first_shot = scene.shots[0] if scene.shots else None
                sc = _script_scenes.get(scene.scene_index)

                raw_parts: list[str] = []
                if first_shot:
                    raw_parts.append(first_shot.background_prompt)
                    raw_parts.append(first_shot.camera_prompt)
                raw_parts.append(scene.visual_intent)

                title = sc.scene_title if sc else ""
                narration = (sc.narration or "") if sc else ""
                visual_desc = (sc.visual_description or "") if sc else ""
                negative = (first_shot.negative_prompt if first_shot else "") or _DEFAULT_NEGATIVE

                if self._use_pillow:
                    prompt = _build_pillow_prompt(raw_parts, title, narration)
                    self.media.generate_image(prompt=prompt, output_path=path)
                elif self._client_produces_video():
                    prompt = _build_ai_prompt(raw_parts, visual_desc, title, narration=narration)
                    duration = sum(s.duration_estimate_s for s in scene.shots) if scene.shots else 5.0
                    self.media.generate_video_clip(
                        prompt=prompt,
                        duration_s=duration,
                        output_path=path,
                        negative_prompt=negative or _DEFAULT_NEGATIVE,
                    )
                else:
                    prompt = _build_ai_prompt(raw_parts, visual_desc, title, narration=narration)
                    self.media.generate_image(
                        prompt=prompt,
                        output_path=path,
                        negative_prompt=negative or _DEFAULT_NEGATIVE,
                    )
                    # Composite scene title onto AI image (Pillow, no libass/drawtext needed)
                    if title and path.suffix.lower() == ".png":
                        composite_title_on_image(path, title)

            images[scene.scene_index] = path

        return images

    def _client_produces_video(self) -> bool:
        """True if this media client generates mp4 clips rather than images."""
        return type(self.media).__name__ in ("HFTextToVideoClient",)
