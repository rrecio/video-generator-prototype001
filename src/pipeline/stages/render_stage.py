from __future__ import annotations

from pathlib import Path

from src.domain.schemas import AudioPlanV1, AvatarPlanV1, ProjectSpecV1, SubtitlesV1, TimelineV1
from src.render.ffmpeg_runner import FFmpegRunner
from src.render.subtitle_overlay import generate_all_subtitle_pngs


class RenderStage:
    def __init__(self, output_dir: Path, ffmpeg_runner: FFmpegRunner | None = None):
        self.output_dir = output_dir
        self.ffmpeg_runner = ffmpeg_runner or FFmpegRunner()

    def run(
        self,
        *,
        project_spec: ProjectSpecV1,
        audio_plan: AudioPlanV1,
        subtitles: SubtitlesV1,
        timeline: TimelineV1,
        scene_images: dict[int, Path] | None = None,
        avatar_plan: AvatarPlanV1 | None = None,
        avatar_pip_width: int = 380,
        avatar_pip_height: int = 380,
        avatar_pip_position: str = "bottom-left",
    ) -> Path:
        output_video = self.output_dir / "render" / f"{project_spec.project_id}_draft.{project_spec.output.format}"
        mixed_audio = self._build_concat_audio(audio_plan)
        # Always write SRT/ASS for archival.
        if subtitles.format == "ass" and subtitles.styled_content:
            self._write_ass(subtitles)
        else:
            self._write_srt(subtitles)

        # Generate per-cue subtitle PNG overlays (no libass/drawtext needed).
        w = project_spec.output.resolution.width
        h = project_spec.output.resolution.height
        sub_dir = self.output_dir / "render" / "_sub_pngs"
        subtitle_pngs = generate_all_subtitle_pngs(subtitles, sub_dir, width=w, height=h)

        staging_dir = self.output_dir / "render" / "_staging"
        staging_dir.mkdir(parents=True, exist_ok=True)
        base_video = staging_dir / "base.mp4"

        # Pass 1: render scenes + audio, WITHOUT subtitle overlay
        if scene_images is not None:
            scene_frames = [
                (
                    scene_images.get(scene.scene_index),
                    scene.duration_s,
                    scene.motion_style,
                    scene.scene_title,
                )
                for scene in sorted(timeline.scenes, key=lambda s: s.start_time_s)
            ]
            self.ffmpeg_runner.render_scene_sequence_video(
                output_path=base_video,
                scene_frames=scene_frames,
                fps=project_spec.output.fps,
                width=w,
                height=h,
                audio_path=mixed_audio,
                subtitle_pngs=None,
            )
        else:
            self.ffmpeg_runner.render_color_video(
                output_path=base_video,
                duration_s=timeline.duration_s,
                width=w,
                height=h,
                fps=project_spec.output.fps,
                audio_path=mixed_audio,
                subtitle_pngs=None,
            )

        # Pass 2: composite avatar (middle layer, above background, below subtitles)
        if avatar_plan is not None and avatar_plan.clips:
            avatar_base = staging_dir / "avatar.mp4"
            self.ffmpeg_runner.composite_avatar_clips(
                base_video=base_video,
                avatar_plan=avatar_plan,
                output_path=avatar_base,
                pip_width=avatar_pip_width,
                pip_height=avatar_pip_height,
                pip_position=avatar_pip_position,
                chroma_key_color=avatar_plan.chroma_key_color,
            )
            pre_subtitle_video = avatar_base
            final_video = output_video.with_stem(output_video.stem + "_avatar")
        else:
            pre_subtitle_video = base_video
            final_video = output_video

        # Pass 3: overlay subtitles as the topmost layer
        self.ffmpeg_runner.apply_subtitle_pngs_to_video(
            base_video=pre_subtitle_video,
            subtitle_pngs=subtitle_pngs,
            output_path=final_video,
        )
        return final_video

    def _build_concat_audio(self, audio_plan: AudioPlanV1) -> Path | None:
        utterances = []
        for track in audio_plan.tracks:
            utterances.extend(track.utterances)
        utterances.sort(key=lambda u: u.utterance_index)
        audio_paths = [Path(u.audio_file_path) for u in utterances if u.audio_file_path]
        if not audio_paths:
            return None

        concat_file = self.output_dir / "render" / "audio_concat.txt"
        concat_file.parent.mkdir(parents=True, exist_ok=True)
        concat_file.write_text(
            "\n".join([f"file '{p.absolute().as_posix()}'" for p in audio_paths]) + "\n",
            encoding="utf-8",
        )
        out_audio = self.output_dir / "render" / "voiceover.wav"
        cmd = [
            self.ffmpeg_runner.ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c",
            "copy",
            str(out_audio),
        ]
        from subprocess import run

        result = run(cmd, capture_output=True, check=False)
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(f"ffmpeg audio concat failed: {stderr}")
        return out_audio

    def _write_ass(self, subtitles: SubtitlesV1) -> Path:
        ass_path = self.output_dir / "render" / "subtitles.ass"
        ass_path.parent.mkdir(parents=True, exist_ok=True)
        ass_path.write_text(subtitles.styled_content or "", encoding="utf-8")
        return ass_path

    def _write_srt(self, subtitles: SubtitlesV1) -> Path:
        srt_path = self.output_dir / "render" / "subtitles.srt"
        srt_path.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for cue in subtitles.cues:
            lines.extend(
                [
                    str(cue.cue_index + 1),
                    f"{_fmt_srt_time(cue.start_time_s)} --> {_fmt_srt_time(cue.end_time_s)}",
                    cue.text,
                    "",
                ]
            )
        srt_path.write_text("\n".join(lines), encoding="utf-8")
        return srt_path


def _fmt_srt_time(seconds: float) -> str:
    ms_total = int(round(seconds * 1000))
    hours = ms_total // 3_600_000
    rem = ms_total % 3_600_000
    minutes = rem // 60_000
    rem = rem % 60_000
    secs = rem // 1000
    ms = rem % 1000
    return f"{hours:02}:{minutes:02}:{secs:02},{ms:03}"

