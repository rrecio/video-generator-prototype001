from __future__ import annotations

import json
from pathlib import Path

import typer
import yaml

from src.domain.schemas import (
    AudioPlanV1,
    ProjectSpecV1,
    ScenePlanV1,
    ScriptV1,
    SubtitlesV1,
    TimelineV1,
)
from src.pipeline.orchestrator import PipelineOrchestrator
from src.providers.media.impl_diffusers import DiffusersImageClient
from src.providers.media.impl_hf_inference import HFInferenceImageClient
from src.providers.media.impl_pillow_slide import PillowSlideClient
from src.providers.ollama.impl_ollama import OllamaJsonClient
from src.providers.stt.impl_whisper_local import WhisperLocalSTTClient
from src.providers.tts.impl_macos_say import MacOSSayTTSClient
from src.providers.tts.impl_piper import PiperTTSClient

app = typer.Typer(add_completion=False)


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
        if not isinstance(loaded, dict):
            raise ValueError(f"YAML file must be an object: {path}")
        return loaded


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=True, indent=2)


@app.command()
def validate_project_spec(path: Path) -> None:
    """Validate a `project_spec.json` file."""
    ProjectSpecV1.model_validate(_load_json(path))
    typer.echo("OK: project_spec.json")


@app.command()
def validate_script(path: Path) -> None:
    """Validate a `script.json` file."""
    ScriptV1.model_validate(_load_json(path))
    typer.echo("OK: script.json")


@app.command()
def validate_scene_plan(path: Path) -> None:
    """Validate a `scene_plan.json` file."""
    ScenePlanV1.model_validate(_load_json(path))
    typer.echo("OK: scene_plan.json")


@app.command()
def validate_audio_plan(path: Path) -> None:
    """Validate an `audio_plan.json` file."""
    AudioPlanV1.model_validate(_load_json(path))
    typer.echo("OK: audio_plan.json")


@app.command()
def validate_subtitles(path: Path) -> None:
    """Validate a `subtitles.json` file."""
    SubtitlesV1.model_validate(_load_json(path))
    typer.echo("OK: subtitles.json")


@app.command()
def validate_timeline(path: Path) -> None:
    """Validate a `timeline.json` file."""
    TimelineV1.model_validate(_load_json(path))
    typer.echo("OK: timeline.json")


_AVATAR_FACE_PROMPT = (
    "professional headshot portrait photograph, 35mm lens, confident businessperson, "
    "navy blazer, neutral light gray seamless background, studio Rembrandt lighting, "
    "catchlight in eyes, sharp focus on eyes, natural skin pores and texture, "
    "frontal facing, direct eye contact with camera, slight professional smile, "
    "centered square composition, 8k resolution, RAW photo, photorealistic, hyperrealistic"
)
_AVATAR_FACE_NEGATIVE = (
    "cartoon, illustration, anime, painting, digital art, distorted face, asymmetric eyes, "
    "blurry, low quality, text, watermark, multiple people, extreme angle, profile view, "
    "sunglasses, hat, beard stubble, heavy makeup, over-exposed, under-exposed, "
    "bad anatomy, extra limbs, floating head"
)


@app.command()
def generate_avatar_face(
    project_spec: Path,
    out_dir: Path = Path("artifacts/latest"),
    diffusers_model: str = "stabilityai/sdxl-turbo",
    diffusers_steps: int = 40,
    diffusers_guidance: float = 7.5,
    face_size: int = 768,
) -> None:
    """Generate a realistic AI presenter face for use as --avatar-image.

    Saves the portrait to {out_dir}/avatar_face.png.
    Requires diffusers to be installed: pip install '.[diffusers]'

    Higher --face-size (768 or 1024) and --diffusers-steps (40+) give more realistic results.
    Provide your own photo via --avatar-image for a real person instead of AI-generated.
    """
    spec = ProjectSpecV1.model_validate(_load_json(project_spec))
    out_dir.mkdir(parents=True, exist_ok=True)
    face_path = out_dir / "avatar_face.png"

    media = DiffusersImageClient(
        model_id=diffusers_model,
        num_inference_steps=diffusers_steps,
        guidance_scale=diffusers_guidance,
        width=face_size,
        height=face_size,
        negative_prompt=_AVATAR_FACE_NEGATIVE,
    )
    typer.echo(f"Generating presenter face for {spec.project_id} ({face_size}×{face_size}, {diffusers_steps} steps)...")
    media.generate_image(
        prompt=_AVATAR_FACE_PROMPT,
        output_path=face_path,
        negative_prompt=_AVATAR_FACE_NEGATIVE,
    )
    typer.echo(f"OK: avatar face saved to {face_path}")


@app.command()
def run_script_scene(
    project_spec: Path,
    out_dir: Path = Path("artifacts/latest"),
    model_config: Path = Path("config/models.ollama.yaml"),
    script_prompt: Path = Path("prompts/script_system.md"),
    scene_prompt: Path = Path("prompts/scene_breakdown.md"),
    ollama_base_url: str = "http://localhost:11434",
) -> None:
    """
    Run M2 pipeline (project_spec -> script -> scene_plan) using local Ollama.
    """
    spec = ProjectSpecV1.model_validate(_load_json(project_spec))
    model_cfg = _load_yaml(model_config)
    stages = model_cfg.get("ollama", {}).get("stages", {})
    script_model = stages.get("script_writer") or stages.get("script_planner")
    scene_model = stages.get("scene_planner")
    if not script_model or not scene_model:
        raise typer.BadParameter("Missing `script_writer/script_planner` or `scene_planner` in model config.")

    orchestrator = PipelineOrchestrator(
        llm=OllamaJsonClient(base_url=ollama_base_url),
        script_model=script_model,
        scene_model=scene_model,
        script_prompt_path=str(script_prompt),
        scene_prompt_path=str(scene_prompt),
    )
    artifacts = orchestrator.run(spec)
    _write_json(out_dir / "project_spec.json", artifacts["project_spec"].model_dump(mode="json"))
    _write_json(out_dir / "script.json", artifacts["script"].model_dump(mode="json"))
    _write_json(out_dir / "scene_plan.json", artifacts["scene_plan"].model_dump(mode="json"))
    typer.echo(f"OK: wrote script + scene_plan to {out_dir}")


def _build_tts_client(
    tts_backend: str,
    piper_bin: str,
    piper_model_path: str | None,
    kokoro_voice: str,
    elevenlabs_api_key: str | None,
    elevenlabs_voice_id: str | None,
):
    if tts_backend == "say":
        return MacOSSayTTSClient()
    elif tts_backend == "piper":
        return PiperTTSClient(piper_bin=piper_bin, model_path=piper_model_path)
    elif tts_backend == "kokoro":
        from src.providers.tts.impl_kokoro import KokoroTTSClient
        return KokoroTTSClient(default_voice=kokoro_voice)
    elif tts_backend == "elevenlabs":
        from src.providers.tts.impl_elevenlabs import ElevenLabsTTSClient
        return ElevenLabsTTSClient(
            api_key=elevenlabs_api_key,
            default_voice_id=elevenlabs_voice_id or "EXAVITQu4vr4xnSDxMaL",
        )
    else:
        raise typer.BadParameter(f"Unknown tts-backend: {tts_backend!r}. Choose: say, piper, kokoro, elevenlabs")


@app.command()
def run_m3_local(
    project_spec: Path,
    out_dir: Path = Path("artifacts/latest"),
    model_config: Path = Path("config/models.ollama.yaml"),
    script_prompt: Path = Path("prompts/script_system.md"),
    scene_prompt: Path = Path("prompts/scene_breakdown.md"),
    ollama_base_url: str = "http://localhost:11434",
    tts_backend: str = "say",
    piper_bin: str = "piper",
    piper_model_path: str | None = None,
    default_voice_profile: str = "default",
    use_whisper_stt: bool = False,
    whisper_model_size: str = "small",
    kokoro_voice: str = "af_heart",
    elevenlabs_api_key: str | None = None,
    elevenlabs_voice_id: str | None = None,
    styled_subtitles: bool = False,
) -> None:
    """
    Run M3 pipeline: project_spec -> script -> scene_plan -> audio_plan -> subtitles.

    TTS backends: say (macOS), piper, kokoro (local, pip install '.[kokoro]'), elevenlabs (cloud).
    Use --styled-subtitles for speaker-coloured ASS subtitle format.
    """
    spec = ProjectSpecV1.model_validate(_load_json(project_spec))
    model_cfg = _load_yaml(model_config)
    stages = model_cfg.get("ollama", {}).get("stages", {})
    script_model = stages.get("script_writer") or stages.get("script_planner")
    scene_model = stages.get("scene_planner")
    if not script_model or not scene_model:
        raise typer.BadParameter("Missing `script_writer/script_planner` or `scene_planner` in model config.")

    stt_client = WhisperLocalSTTClient(model_size=whisper_model_size) if use_whisper_stt else None
    tts_client = _build_tts_client(tts_backend, piper_bin, piper_model_path, kokoro_voice, elevenlabs_api_key, elevenlabs_voice_id)

    orchestrator = PipelineOrchestrator(
        llm=OllamaJsonClient(base_url=ollama_base_url),
        script_model=script_model,
        scene_model=scene_model,
        script_prompt_path=str(script_prompt),
        scene_prompt_path=str(scene_prompt),
        tts=tts_client,
        stt=stt_client,
        output_dir=str(out_dir),
        default_voice_profile=default_voice_profile,
        styled_subtitles=styled_subtitles,
    )
    artifacts = orchestrator.run(spec)
    _write_json(out_dir / "project_spec.json", artifacts["project_spec"].model_dump(mode="json"))
    _write_json(out_dir / "script.json", artifacts["script"].model_dump(mode="json"))
    _write_json(out_dir / "scene_plan.json", artifacts["scene_plan"].model_dump(mode="json"))
    _write_json(out_dir / "audio_plan.json", artifacts["audio_plan"].model_dump(mode="json"))
    _write_json(out_dir / "subtitles.json", artifacts["subtitles"].model_dump(mode="json"))
    _write_json(out_dir / "timeline.json", artifacts["timeline"].model_dump(mode="json"))
    typer.echo(f"OK: wrote script + scene_plan + audio_plan + subtitles + timeline to {out_dir}")


@app.command()
def run_m4_render(
    project_spec: Path,
    out_dir: Path = Path("artifacts/latest"),
    model_config: Path = Path("config/models.ollama.yaml"),
    script_prompt: Path = Path("prompts/script_system.md"),
    scene_prompt: Path = Path("prompts/scene_breakdown.md"),
    ollama_base_url: str = "http://localhost:11434",
    tts_backend: str = "say",
    piper_bin: str = "piper",
    piper_model_path: str | None = None,
    default_voice_profile: str = "default",
    use_whisper_stt: bool = False,
    whisper_model_size: str = "small",
    kokoro_voice: str = "af_heart",
    elevenlabs_api_key: str | None = None,
    elevenlabs_voice_id: str | None = None,
    styled_subtitles: bool = False,
    image_backend: str = "none",
    hf_token: str | None = None,
    hf_model: str = "black-forest-labs/FLUX.1-schnell",
    diffusers_model: str = "stabilityai/sdxl-turbo",
    diffusers_steps: int = 20,
    diffusers_guidance: float = 7.5,
    hf_video_model: str = "Lightricks/LTX-Video",
    hf_video_frames: int = 97,
    avatar_image: Path | None = None,
    avatar_backend: str = "none",
    sadtalker_script_path: str = "inference.py",
    did_api_key: str | None = None,
    replicate_api_token: str | None = None,
    avatar_hf_space: str = "fffiloni/latentsync",
    avatar_hf_token: str | None = None,
    avatar_auto_face: bool = False,
    avatar_pip_width: int = 640,
    avatar_pip_height: int = 640,
    avatar_pip_position: str = "bottom-center",
    avatar_preprocess: str = "crop",
) -> None:
    """
    Run M4 pipeline and render a draft video with FFmpeg.

    Image backends: none, pillow_slide, hf_inference, hf_inference_video (img2vid), diffusers, diffusers-turbo, hf_text_to_video.
    TTS backends: say (macOS), piper, kokoro (local), elevenlabs (cloud).
    Avatar: --avatar-backend sadtalker-auto|static|did|replicate|sadtalker --avatar-image face.jpg
    """
    spec = ProjectSpecV1.model_validate(_load_json(project_spec))
    model_cfg = _load_yaml(model_config)
    stages = model_cfg.get("ollama", {}).get("stages", {})
    script_model = stages.get("script_writer") or stages.get("script_planner")
    scene_model = stages.get("scene_planner")
    if not script_model or not scene_model:
        raise typer.BadParameter("Missing `script_writer/script_planner` or `scene_planner` in model config.")

    stt_client = WhisperLocalSTTClient(model_size=whisper_model_size) if use_whisper_stt else None
    tts_client = _build_tts_client(tts_backend, piper_bin, piper_model_path, kokoro_voice, elevenlabs_api_key, elevenlabs_voice_id)

    if image_backend == "hf_inference":
        media_client = HFInferenceImageClient(api_token=hf_token, model=hf_model)
    elif image_backend == "hf_inference_video":
        media_client = HFInferenceImageClient(api_token=hf_token, model=hf_model, enable_video=True)
    elif image_backend == "hf_text_to_video":
        from src.providers.media.impl_hf_video import HFTextToVideoClient
        media_client = HFTextToVideoClient(api_token=hf_token, model=hf_video_model, num_frames=hf_video_frames)
    elif image_backend == "diffusers":
        media_client = DiffusersImageClient(
            model_id=diffusers_model,
            num_inference_steps=diffusers_steps,
            guidance_scale=diffusers_guidance,
        )
    elif image_backend == "diffusers-turbo":
        media_client = DiffusersImageClient(
            model_id=diffusers_model,
            num_inference_steps=4,
            guidance_scale=0.0,
        )
    elif image_backend == "pillow_slide":
        media_client = PillowSlideClient(
            width=spec.output.resolution.width,
            height=spec.output.resolution.height,
            project_name=spec.project_id,
        )
    else:
        media_client = None

    # If --avatar-auto-face is set, generate a realistic presenter face first.
    resolved_avatar_image = avatar_image
    if avatar_auto_face and avatar_image is None and avatar_backend != "none" and media_client is not None:
        resolved_avatar_image = out_dir / "avatar_face.png"
        if not resolved_avatar_image.exists():
            typer.echo("Generating AI presenter face...")
            media_client.generate_image(
                prompt=_AVATAR_FACE_PROMPT,
                output_path=resolved_avatar_image,
                negative_prompt=_AVATAR_FACE_NEGATIVE,
            )
            typer.echo(f"  → saved to {resolved_avatar_image}")

    avatar_client = None
    if avatar_backend != "none":
        if avatar_backend == "hf_space":
            from src.providers.avatar.impl_hf_space import LatentSyncHFClient
            avatar_client = LatentSyncHFClient(space=avatar_hf_space, hf_token=avatar_hf_token)
        elif avatar_backend == "static":
            from src.providers.avatar.impl_static import StaticAvatarClient
            avatar_client = StaticAvatarClient()
        elif avatar_backend == "did":
            from src.providers.avatar.impl_did import DIDTalkingHeadClient
            avatar_client = DIDTalkingHeadClient(api_key=did_api_key)
        elif avatar_backend == "replicate":
            from src.providers.avatar.impl_replicate import ReplicateTalkingHeadClient
            avatar_client = ReplicateTalkingHeadClient(api_token=replicate_api_token)
        elif avatar_backend == "sadtalker-auto":
            from src.providers.avatar.impl_sadtalker_auto import SadTalkerAutoClient
            avatar_client = SadTalkerAutoClient(device="mps", preprocess=avatar_preprocess)
        elif avatar_backend == "sadtalker":
            from src.providers.avatar.impl_sadtalker import SadTalkerAvatarClient
            avatar_client = SadTalkerAvatarClient(sadtalker_script_path=sadtalker_script_path)
        else:
            raise typer.BadParameter(
                f"Unknown avatar-backend: {avatar_backend!r}. "
                "Choose: sadtalker-auto, hf_space, static, did, replicate, sadtalker"
            )
        if resolved_avatar_image is None:
            typer.echo(
                "Warning: --avatar-backend is set but no --avatar-image provided. "
                "Pass --avatar-image path/to/face.jpg or add --avatar-auto-face."
            )

    orchestrator = PipelineOrchestrator(
        llm=OllamaJsonClient(base_url=ollama_base_url),
        script_model=script_model,
        scene_model=scene_model,
        script_prompt_path=str(script_prompt),
        scene_prompt_path=str(scene_prompt),
        tts=tts_client,
        stt=stt_client,
        media=media_client,
        output_dir=str(out_dir),
        default_voice_profile=default_voice_profile,
        enable_render=True,
        styled_subtitles=styled_subtitles,
        avatar=avatar_client,
        avatar_image_path=str(resolved_avatar_image) if resolved_avatar_image is not None else None,
        avatar_pip_width=avatar_pip_width,
        avatar_pip_height=avatar_pip_height,
        avatar_pip_position=avatar_pip_position,
    )
    artifacts = orchestrator.run(spec)
    _write_json(out_dir / "project_spec.json", artifacts["project_spec"].model_dump(mode="json"))
    _write_json(out_dir / "script.json", artifacts["script"].model_dump(mode="json"))
    _write_json(out_dir / "scene_plan.json", artifacts["scene_plan"].model_dump(mode="json"))
    _write_json(out_dir / "audio_plan.json", artifacts["audio_plan"].model_dump(mode="json"))
    _write_json(out_dir / "subtitles.json", artifacts["subtitles"].model_dump(mode="json"))
    _write_json(out_dir / "timeline.json", artifacts["timeline"].model_dump(mode="json"))
    typer.echo(f"OK: rendered draft video at {artifacts['rendered_video_path']}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()

