from __future__ import annotations

from src.domain.schemas import AudioPlanV1, ScenePlanV1, TimelineV1
from src.render.timeline_builder import TimelineBuilder


class TimelineStage:
    def __init__(self, builder: TimelineBuilder | None = None):
        self.builder = builder or TimelineBuilder()

    def run(
        self,
        *,
        project_id: str,
        scene_plan: ScenePlanV1,
        audio_plan: AudioPlanV1,
        scene_titles: dict[int, str] | None = None,
    ) -> TimelineV1:
        return self.builder.build(
            project_id=project_id,
            scene_plan=scene_plan,
            audio_plan=audio_plan,
            scene_titles=scene_titles,
        )

