from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_json(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True)
class StageRunKey:
    run_id: str
    stage_name: str
    input_hash: str


class RunManifestStore:
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.manifest_path = output_dir / "run_manifest.json"

    def init_manifest(self, *, run_id: str, project_id: str) -> None:
        if self.manifest_path.exists():
            return
        payload = {
            "manifest_version": "v1",
            "run_id": run_id,
            "project_id": project_id,
            "created_at": _utc_iso(),
            "stages": [],
        }
        self._write(payload)

    def append_stage(
        self,
        *,
        run_id: str,
        stage_name: str,
        input_payload: dict[str, Any],
        output_artifact: str,
        cached: bool,
    ) -> StageRunKey:
        manifest = self._read()
        input_hash = _sha256_json(input_payload)
        key = StageRunKey(run_id=run_id, stage_name=stage_name, input_hash=input_hash)
        manifest["stages"].append(
            {
                "stage_name": stage_name,
                "input_hash": input_hash,
                "output_artifact": output_artifact,
                "cached": cached,
                "created_at": _utc_iso(),
            }
        )
        self._write(manifest)
        return key

    def has_stage(self, *, stage_name: str, input_payload: dict[str, Any]) -> dict[str, Any] | None:
        if not self.manifest_path.exists():
            return None
        manifest = self._read()
        input_hash = _sha256_json(input_payload)
        for stage in manifest.get("stages", []):
            if stage.get("stage_name") == stage_name and stage.get("input_hash") == input_hash:
                return stage
        return None

    def _read(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {"manifest_version": "v1", "stages": []}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def _write(self, payload: dict[str, Any]) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")

