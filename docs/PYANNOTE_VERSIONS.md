# pyannote.audio compatibility

VoiceCutting v0.1 intentionally uses `pyannote.audio==3.1.1` and Python 3.10. The project metadata
also constrains NumPy, Torch, HuggingFace Hub, and pyannote subpackages because unconstrained newer
subpackages can require NumPy 2 and break the tested 3.1 stack.

Install the project as a unit instead of upgrading individual ML packages:

```powershell
pip install .
python -m pip check
```

The result adapter accepts both the pyannote 3.x `Annotation` return type and the 4.x
`DiarizeOutput.speaker_diarization` shape. This is an output compatibility layer only; v0.1 does
not claim that a full pyannote 4.x dependency environment is supported.

To inspect the installed versions:

```powershell
python -c "import numpy, torch, pyannote.audio; print(numpy.__version__, torch.__version__, pyannote.audio.__version__)"
```
