from __future__ import annotations

from src.domain.schemas import AudioPlanV1, ScenePlanV1, TimelineScenePlacementV1, TimelineV1


class TimelineBuilder:
    def build(
        self,
        *,
        project_id: str,
        scene_plan: ScenePlanV1,
        audio_plan: AudioPlanV1,
        scene_titles: dict[int, str] | None = None,
    ) -> TimelineV1:
        utterances = []
        for track in audio_plan.tracks:
            utterances.extend(track.utterances)
        utterances.sort(key=lambda u: u.utterance_index)

        by_index = {u.utterance_index: u for u in utterances}
        placements: list[TimelineScenePlacementV1] = []
        cursor = 0.0
        for scene in sorted(scene_plan.scenes, key=lambda s: s.scene_index):
            duration = 0.0
            for utt_index in scene.narration_utterances:
                utt = by_index.get(utt_index)
                if utt and utt.duration_s:
                    duration += float(utt.duration_s)
            # Fallback to sum of shot estimates if no utterance mapping exists.
            if duration <= 0.0:
                duration = sum(float(shot.duration_estimate_s) for shot in scene.shots)
            duration = max(duration, 0.001)
            motion_style = scene.shots[0].motion_style if scene.shots else "static"
            title = (scene_titles or {}).get(scene.scene_index, "")
            placements.append(
                TimelineScenePlacementV1(
                    scene_index=scene.scene_index,
                    start_time_s=round(cursor, 3),
                    duration_s=round(duration, 3),
                    motion_style=motion_style,
                    scene_title=title,
                )
            )
            cursor += duration

        return TimelineV1(
            timeline_version="v1",
            project_id=project_id,
            duration_s=round(cursor, 3),
            scenes=placements,
        )

