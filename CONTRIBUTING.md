# Contributing to VoiceCutting

VoiceCutting v0.1 targets Windows and Python 3.10. Bug reports and focused pull requests are
welcome.

## Development setup

```powershell
conda create -n voicecutting python=3.10
conda activate voicecutting
pip install -e ".[dev]"
```

Install FFmpeg and complete `hf auth login` only when running the real pyannote pipeline.
Unit tests use simulated model output and do not require a HuggingFace token.

## Checks

```powershell
python -m ruff check .
python -m pytest
python -m build
```

Keep changes focused, add tests for changed behavior, and never commit recordings, generated
tracks, model caches, credentials, or HuggingFace tokens.
