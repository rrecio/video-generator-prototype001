# Sample Project Pack

This folder provides a ready-to-run `project_spec.json` for smoke testing.

Run M3 (no final render):

```bash
.venv/bin/python -m src.main run-m3-local examples/sample_project/project_spec.json --out-dir artifacts/sample_project
```

Run M4 (draft render):

```bash
.venv/bin/python -m src.main run-m4-render examples/sample_project/project_spec.json --out-dir artifacts/sample_project
```

