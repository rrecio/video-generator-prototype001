from __future__ import annotations

from pathlib import Path

from src.providers.media.base import MediaAssetClient

# sdxl-turbo is a distilled SDXL model: 1-4 inference steps, guidance_scale=0.
# ~6.5 GB download (fp16); cached in ~/.cache/huggingface/ after first run.
_DEFAULT_MODEL = "stabilityai/sdxl-turbo"


def _auto_device() -> str:
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


class DiffusersImageClient(MediaAssetClient):
    """MediaAssetClient that runs image generation locally via the diffusers library.

    Fully offline after the model is downloaded on first use.

    Install: pip install '.[diffusers]'

    Recommended model for Apple Silicon (MPS): stabilityai/sdxl-turbo
      - 4 inference steps, no guidance needed
      - ~6.5 GB download (fp16 weights)
    """

    def __init__(
        self,
        model_id: str = _DEFAULT_MODEL,
        device: str = "auto",
        num_inference_steps: int = 20,
        guidance_scale: float = 7.5,
        width: int = 1024,
        height: int = 576,
        negative_prompt: str | None = None,
    ):
        try:
            import torch
            from diffusers import AutoPipelineForText2Image  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "diffusers and torch are not installed. "
                "Install with: pip install '.[diffusers]'"
            ) from exc

        resolved_device = _auto_device() if device == "auto" else device
        self.pipe = AutoPipelineForText2Image.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            variant="fp16",
        ).to(resolved_device)

        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.width = width
        self.height = height
        self.negative_prompt = negative_prompt

    def generate_image(
        self,
        *,
        prompt: str,
        output_path: Path,
        negative_prompt: str | None = None,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        neg = negative_prompt or self.negative_prompt
        kwargs: dict = dict(
            prompt=prompt,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            width=self.width,
            height=self.height,
        )
        if neg:
            kwargs["negative_prompt"] = neg
        result = self.pipe(**kwargs)
        result.images[0].save(str(output_path))
        return output_path

    def generate_video_clip(
        self,
        *,
        prompt: str,
        duration_s: float,
        output_path: Path,
        negative_prompt: str | None = None,
    ) -> Path:
        raise NotImplementedError("Use ImageStage + render_scene_sequence_video instead.")
