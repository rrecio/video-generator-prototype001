from __future__ import annotations

from pathlib import Path
from subprocess import run


def _escape_drawtext(text: str) -> str:
    """Escape a string for use inside an FFmpeg drawtext filter value."""
    return (
        text
        .replace("\\", "\\\\")
        .replace("'", "\\'")
        .replace(":", "\\:")
        .replace(",", "\\,")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


def _wrap_text(text: str, max_chars: int = 55) -> list[str]:
    """Word-wrap text into lines of at most max_chars characters."""
    words = text.split()
    lines: list[str] = []
    current: list[str] = []
    length = 0
    for word in words:
        if length + len(word) + (1 if current else 0) > max_chars and current:
            lines.append(" ".join(current))
            current = [word]
            length = len(word)
        else:
            current.append(word)
            length += len(word) + (1 if len(current) > 1 else 0)
    if current:
        lines.append(" ".join(current))
    return lines


class FFmpegRunner:
    def __init__(self, ffmpeg_bin: str = "ffmpeg"):
        self.ffmpeg_bin = ffmpeg_bin

    # ------------------------------------------------------------------ #
    # Subtitle overlay via PNG + FFmpeg overlay filter (no libass/freetype)
    # ------------------------------------------------------------------ #

    def _build_subtitle_overlay_filter(
        self,
        subtitle_pngs: list[tuple[object, float, float]],
        first_png_index: int,
    ) -> tuple[list[str], str]:
        """Build filter_complex and extra -i args for PNG subtitle overlays.

        first_png_index: the -i slot index where the first PNG input will land.
        Returns (extra_input_args, filter_complex_string).
        The last output label is [vout].
        """
        extra_inputs: list[str] = []
        filter_parts: list[str] = []
        prev = "[0:v]"

        for idx, (png_path, start_s, end_s) in enumerate(subtitle_pngs):
            input_idx = first_png_index + idx
            extra_inputs += ["-i", str(Path(png_path).absolute())]  # type: ignore[arg-type]
            out_label = f"[vsub{idx}]" if idx < len(subtitle_pngs) - 1 else "[vout]"
            filter_parts.append(
                f"{prev}[{input_idx}:v]overlay=x=0:y=0:format=auto"
                f":enable='between(t,{start_s:.3f},{end_s:.3f})'{out_label}"
            )
            prev = out_label

        return extra_inputs, ";".join(filter_parts)

    # ------------------------------------------------------------------ #
    # Public render methods                                               #
    # ------------------------------------------------------------------ #

    def render_color_video(
        self,
        *,
        output_path: Path,
        duration_s: float,
        width: int,
        height: int,
        fps: int,
        audio_path: Path | None = None,
        subtitle_pngs: list[tuple[object, float, float]] | None = None,
        # Legacy params kept for backwards compatibility — ignored.
        subtitles: object | None = None,
        subtitle_path: Path | None = None,
        subtitle_format: str = "srt",
        subtitle_srt_path: Path | None = None,
    ) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        duration = max(duration_s, 0.1)
        n_base = 1 + (1 if audio_path else 0)
        cmd = [
            self.ffmpeg_bin, "-y",
            "-f", "lavfi",
            "-i", f"color=c=black:s={width}x{height}:d={duration}:r={fps}",
        ]
        if audio_path is not None:
            cmd += ["-i", str(audio_path)]

        # PNGs start after: [0]=lavfi, [1]=audio (if present)
        first_png = 1 + (1 if audio_path else 0)
        if subtitle_pngs:
            extra_inputs, filter_complex = self._build_subtitle_overlay_filter(subtitle_pngs, first_png)
            cmd += extra_inputs
            cmd += ["-filter_complex", filter_complex, "-map", "[vout]"]
            if audio_path is not None:
                cmd += ["-map", "1:a", "-shortest", "-c:a", "aac"]
        else:
            if audio_path is not None:
                cmd += ["-shortest", "-c:a", "aac"]

        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(output_path)]
        result = run(cmd, capture_output=True, check=False)
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(f"ffmpeg failed: {stderr}")

    def _build_zoompan_filter(
        self,
        motion_style: str,
        width: int,
        height: int,
        fps: int,
        duration: float,
    ) -> str | None:
        """Return a zoompan vf expression for the given motion style, or None for static."""
        total_frames = max(int(duration * fps), 1)
        if motion_style == "zoom_in":
            z = "min(zoom+0.0015,1.5)"
            x = "iw/2-(iw/zoom/2)"
            y = "ih/2-(ih/zoom/2)"
        elif motion_style == "zoom_out":
            z = "max(zoom-0.0015,1.0)"
            x = "iw/2-(iw/zoom/2)"
            y = "ih/2-(ih/zoom/2)"
        elif motion_style == "pan_left":
            step = width / (total_frames * 4.0)
            z = "1"
            x = f"iw/2-(iw/zoom/2)+on*{step:.4f}"
            y = "ih/2-(ih/zoom/2)"
        elif motion_style == "pan_right":
            step = width / (total_frames * 4.0)
            z = "1"
            x = f"iw/2-(iw/zoom/2)-on*{step:.4f}"
            y = "ih/2-(ih/zoom/2)"
        else:
            return None
        return (
            f"scale={width * 2}:{height * 2},"
            f"zoompan=z='{z}':x='{x}':y='{y}'"
            f":d={total_frames}:s={width}x{height}:fps={fps}"
        )

    def render_scene_sequence_video(
        self,
        *,
        output_path: Path,
        scene_frames: list[tuple[Path | None, float, str, str]],
        fps: int,
        width: int,
        height: int,
        audio_path: Path | None = None,
        subtitle_pngs: list[tuple[object, float, float]] | None = None,
        # Legacy params kept for backwards compatibility — ignored.
        subtitles: object | None = None,
        subtitle_path: Path | None = None,
        subtitle_format: str = "srt",
        subtitle_srt_path: Path | None = None,
    ) -> None:
        """Render a video from (image_or_clip, duration_s, motion_style, scene_title) tuples.

        Strategy:
          1. Create a per-scene video clip from each image/clip (or black if None).
          2. Concatenate clips into a silent video.
          3. Mix audio + Pillow-generated subtitle PNG overlays into the final output.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        clips_dir = output_path.parent / "_clips"
        clips_dir.mkdir(parents=True, exist_ok=True)

        clip_paths: list[Path] = []
        for i, (image_path, duration, motion_style, scene_title) in enumerate(scene_frames):
            clip_path = clips_dir / f"clip_{i:04d}.mp4"
            self._create_scene_clip(
                image_path=image_path,
                output_path=clip_path,
                duration=max(duration, 0.1),
                width=width,
                height=height,
                fps=fps,
                motion_style=motion_style,
            )
            clip_paths.append(clip_path)

        silent_video = output_path.parent / "_silent.mp4"
        self._concat_clips(clip_paths, silent_video)

        # Pass 3: add audio + subtitle PNG overlay
        cmd = [self.ffmpeg_bin, "-y", "-i", str(silent_video)]
        if audio_path is not None:
            cmd += ["-i", str(audio_path)]

        # PNGs start after: [0]=silent_video, [1]=audio (if present)
        first_png = 1 + (1 if audio_path else 0)
        if subtitle_pngs:
            extra_inputs, filter_complex = self._build_subtitle_overlay_filter(subtitle_pngs, first_png)
            cmd += extra_inputs
            cmd += ["-filter_complex", filter_complex, "-map", "[vout]"]
            if audio_path is not None:
                cmd += ["-map", "1:a", "-shortest", "-c:a", "aac"]
        else:
            if audio_path is not None:
                cmd += ["-shortest", "-c:a", "aac"]

        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(output_path)]
        result = run(cmd, capture_output=True, check=False)
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(f"ffmpeg scene sequence render failed: {stderr}")

    def _create_scene_clip(
        self,
        *,
        image_path: Path | None,
        output_path: Path,
        duration: float,
        width: int,
        height: int,
        fps: int,
        motion_style: str = "static",
        scene_title: str = "",  # kept for API compatibility; title is now composited by Pillow
    ) -> None:
        if image_path is not None and image_path.suffix.lower() == ".mp4":
            # Pre-generated video clip — trim/pad to duration and rescale.
            vf = (
                f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
            )
            cmd = [
                self.ffmpeg_bin, "-y",
                "-i", str(image_path.absolute()),
                "-t", str(duration),
                "-vf", vf,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(fps),
                "-an",
                str(output_path),
            ]
        elif image_path is not None:
            zoompan_vf = self._build_zoompan_filter(motion_style, width, height, fps, duration)
            vf = zoompan_vf if zoompan_vf else (
                f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
            )
            cmd = [
                self.ffmpeg_bin, "-y",
                "-loop", "1",
                "-i", str(image_path.absolute()),
                "-t", str(duration),
                "-vf", vf,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(fps),
                str(output_path),
            ]
        else:
            cmd = [
                self.ffmpeg_bin, "-y",
                "-f", "lavfi",
                "-i", f"color=c=black:s={width}x{height}:d={duration}:r={fps}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(output_path),
            ]
        result = run(cmd, capture_output=True, check=False)
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(f"ffmpeg clip creation failed: {stderr}")

    def _concat_clips(self, clip_paths: list[Path], output_path: Path) -> None:
        concat_file = output_path.parent / "_concat_clips.txt"
        concat_file.write_text(
            "\n".join([f"file '{p.absolute().as_posix()}'" for p in clip_paths]) + "\n",
            encoding="utf-8",
        )
        cmd = [
            self.ffmpeg_bin, "-y",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_file),
            "-c", "copy",
            str(output_path),
        ]
        result = run(cmd, capture_output=True, check=False)
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(f"ffmpeg clip concat failed: {stderr}")

    def apply_subtitle_pngs_to_video(
        self,
        *,
        base_video: Path,
        subtitle_pngs: list[tuple[object, float, float]],
        output_path: Path,
    ) -> None:
        """Overlay subtitle PNGs onto a video, preserving embedded audio via stream copy."""
        import shutil
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not subtitle_pngs:
            shutil.copy2(base_video, output_path)
            return
        cmd = [self.ffmpeg_bin, "-y", "-i", str(base_video.absolute())]
        extra_inputs, filter_complex = self._build_subtitle_overlay_filter(subtitle_pngs, first_png_index=1)
        cmd += extra_inputs
        cmd += [
            "-filter_complex", filter_complex,
            "-map", "[vout]",
            "-map", "0:a?",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            str(output_path),
        ]
        result = run(cmd, capture_output=True, check=False)
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(f"ffmpeg subtitle overlay failed: {stderr}")

    def composite_avatar_clips(
        self,
        *,
        base_video: Path,
        avatar_plan: object,  # AvatarPlanV1 — imported lazily to avoid circular deps
        output_path: Path,
        pip_width: int = 380,
        pip_height: int = 380,
        pip_margin: int = 20,
        pip_position: str = "bottom-left",
        chroma_key_color: str | None = None,
    ) -> None:
        """Overlay talking-head clips as picture-in-picture on the base video.

        pip_position: "bottom-center" | "bottom-left" | "bottom-right" |
                      "top-center"    | "top-left"    | "top-right"
        Each AvatarClipV1 is overlaid for its [start, end] time window.
        """
        clips = avatar_plan.clips  # type: ignore[attr-defined]
        if not clips:
            import shutil
            shutil.copy2(base_video, output_path)
            return

        # Compute x/y expressions for the chosen PiP position.
        m = pip_margin
        w, h = pip_width, pip_height
        _pos = {
            "bottom-left":   (str(m), f"main_h-{h}-{m}"),
            "bottom-center": (f"(main_w-{w})/2", f"main_h-{h}-{m}"),
            "bottom-right":  (f"main_w-{w}-{m}", f"main_h-{h}-{m}"),
            "top-left":      (str(m), str(m)),
            "top-center":    (f"(main_w-{w})/2", str(m)),
            "top-right":     (f"main_w-{w}-{m}", str(m)),
        }
        x_expr, y_expr = _pos.get(pip_position, _pos["bottom-center"])

        output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [self.ffmpeg_bin, "-y", "-i", str(base_video.absolute())]
        for clip in clips:
            cmd += ["-i", str(Path(clip.clip_path).absolute())]

        if chroma_key_color:
            hex_color = chroma_key_color.lstrip("#")
            chroma_filter = f"chromakey=color=0x{hex_color}:similarity=0.25:blend=0.05,"
            pad_color = "#00000000"
        else:
            chroma_filter = ""
            pad_color = "black"

        filter_parts: list[str] = []
        prev_label = "[0:v]"
        n_clips = len(clips)
        for i, clip in enumerate(clips):
            out_label = f"[v{i}]" if i < n_clips - 1 else "[vout]"
            scale = (
                f"[{i + 1}:v]{chroma_filter}"
                f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color={pad_color}[pip{i}]"
            )
            s = round(float(clip.start_time_s), 3)
            e = round(float(clip.start_time_s) + float(clip.duration_s), 3)
            overlay = (
                f"{prev_label}[pip{i}]overlay=format=auto:"
                f"x={x_expr}:y={y_expr}:"
                f"enable='between(t,{s},{e})'"
                f"{out_label}"
            )
            filter_parts.append(scale)
            filter_parts.append(overlay)
            prev_label = out_label

        cmd += [
            "-filter_complex", ";".join(filter_parts),
            "-map", "[vout]",
            "-map", "0:a?",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            str(output_path),
        ]
        result = run(cmd, capture_output=True, check=False)
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(f"ffmpeg avatar composite failed: {stderr}")

    def _has_subtitles_filter(self) -> bool:
        """Return True if this ffmpeg build includes the subtitles/ass (libass) filter."""
        result = run(
            [self.ffmpeg_bin, "-filters"],
            capture_output=True,
            check=False,
        )
        # ffmpeg -filters may write to stdout or stderr depending on build/OS.
        output = result.stdout + result.stderr
        return b"subtitles" in output or b" ass " in output

