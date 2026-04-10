from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

ModelT = TypeVar("ModelT", bound=BaseModel)


class ArtifactStore:
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir

    def artifact_path(self, name: str) -> Path:
        return self.output_dir / f"{name}.json"

    def exists(self, name: str) -> bool:
        return self.artifact_path(name).exists()

    def write_model(self, name: str, model: BaseModel) -> Path:
        path = self.artifact_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(model.model_dump(mode="json"), ensure_ascii=True, indent=2), encoding="utf-8")
        return path

    def read_model(self, name: str, model_cls: type[ModelT]) -> ModelT:
        payload = json.loads(self.artifact_path(name).read_text(encoding="utf-8"))
        return model_cls.model_validate(payload)

    def write_json(self, name: str, payload: dict[str, Any]) -> Path:
        path = self.artifact_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")
        return path

