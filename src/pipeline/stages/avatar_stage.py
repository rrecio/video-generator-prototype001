from __future__ import annotations

from pathlib import Path

from src.domain.schemas import AudioPlanV1, AvatarClipV1, AvatarPlanV1
from src.providers.avatar.base import AvatarClient


def _prepare_chromakey_face(face_path: Path) -> tuple[Path, str | None]:
    """Return (face_path_for_sadtalker, chroma_color | None).

    If rembg is installed: removes background from face image, composites on
    #00FF00, saves as _chromakey_{stem}.png next to the original. SadTalker
    then animates against this known colour, enabling FFmpeg chromakey removal
    during compositing.
    If rembg is absent: returns original path and None (opaque PiP fallback).
    """
    try:
        from rembg import remove, new_session  # type: ignore
        from PIL import Image  # type: ignore
    except ImportError:
        return face_path, None

    chroma_hex = "#00FF00"
    out_path = face_path.parent / f"_chromakey_{face_path.name}"
    if not out_path.exists():
        session = new_session("u2net_human_seg")
        orig = Image.open(face_path).convert("RGBA")
        fg = remove(orig, session=session)
        bg = Image.new("RGBA", fg.size, (0, 255, 0, 255))
        Image.alpha_composite(bg, fg).convert("RGB").save(out_path)
    return out_path, chroma_hex


class AvatarStage:
    """Generate per-utterance talking-head video clips from a face image + audio.

    Each utterance in the audio plan gets its own clip; clips are cached on disk
    so re-running the pipeline skips already-generated files.
    """

    def __init__(self, avatar: AvatarClient, output_dir: Path):
        self.avatar = avatar
        self.output_dir = output_dir

    def run(
        self,
        *,
        audio_plan: AudioPlanV1,
        avatar_image_path: Path,
    ) -> AvatarPlanV1:
        avatar_dir = self.output_dir / "avatar"
        avatar_dir.mkdir(parents=True, exist_ok=True)

        face_path_for_gen, chroma_color = _prepare_chromakey_face(avatar_image_path)

        clips: list[AvatarClipV1] = []
        for track in audio_plan.tracks:
            for utt in track.utterances:
                if not utt.audio_file_path:
                    continue
                clip_path = avatar_dir / f"avatar_{utt.utterance_index:04d}.mp4"
                if not clip_path.exists():
                    self.avatar.generate_talking_head(
                        face_image_path=face_path_for_gen,
                        audio_wav_path=Path(utt.audio_file_path),
                        output_path=clip_path,
                    )
                clips.append(
                    AvatarClipV1(
                        speaker=utt.speaker,
                        clip_path=str(clip_path),
                        start_time_s=float(utt.start_time_s or 0.0),
                        duration_s=float(utt.duration_s or 0.0),
                    )
                )

        return AvatarPlanV1(
            avatar_plan_version="v1",
            project_id=audio_plan.project_id,
            avatar_image_path=str(avatar_image_path),
            chroma_key_color=chroma_color,
            clips=clips,
        )
