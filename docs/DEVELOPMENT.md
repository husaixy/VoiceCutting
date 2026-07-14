# Development

VoiceCutting v0.1 is developed and tested on Windows with Python 3.10.

```powershell
conda create -n voicecutting python=3.10
conda activate voicecutting
pip install -e ".[dev]"
python -m ruff check .
python -m pytest
python -m build
python -m pip check
```

Unit and integration tests simulate pyannote output and do not access gated models. For a local
real-model smoke test, complete `hf auth login`, accept the three model agreements documented in
the README, and run both automatic and fixed-speaker modes against a private local recording.

Do not commit recordings, generated outputs, credentials, local agent settings, model caches,
coverage data, or build artifacts. Pull requests should include a regression test for every changed
behavior and must keep total coverage at or above 80%.

The v0.1 quality gate verifies execution and timeline alignment, not DER. Accuracy claims require a
labeled benchmark and belong to the v0.2 roadmap.
