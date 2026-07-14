# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**VoiceCutting** is a Python-based speaker diarization tool optimized for video editing workflows. Unlike general-purpose diarization tools, VoiceCutting is designed to generate **timeline-aligned audio tracks** that can be directly imported into video editing software (剪映/Premiere Pro/DaVinci Resolve) for per-speaker audio adjustment.

**Core Value Proposition:**
- Automatic speaker count estimation (no manual `--num-speakers` required)
- Per-speaker audio tracks with perfect timeline alignment
- Intelligent post-processing to eliminate "ghost speakers" and merge fragmented segments
- Production-ready for 30-120 minute meeting recordings

## Development Setup

### Environment (conda-based)

```bash
# Create conda environment
conda create -n voicecutting python=3.10
conda activate voicecutting

# Install dependencies
pip install -r requirements.txt

# Install in editable mode (recommended for development)
pip install -e .

# Authenticate with HuggingFace (required for pyannote.audio models)
hf auth login
# Then accept model terms at:
# - https://huggingface.co/pyannote/speaker-diarization-3.1
# - https://huggingface.co/pyannote/segmentation-3.0
# - https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM
```

### Running the Tool

```bash
# Basic usage
diarysplit meeting.mp4 --out out/

# Common options
diarysplit meeting.mp4 \
  --out out/ \
  --min-speakers 1 \
  --max-speakers 10 \
  --export-csv

# Advanced tuning
diarysplit meeting.mp4 --out out/ \
  --min-seg-ms 400 \
  --merge-gap-ms 250 \
  --min-speaker-total-ms 3000 \
  --keep-unknown
```

### Testing

```bash
# Run all tests
pytest

# Run specific test module
pytest tests/test_postprocessing.py

# Run with coverage
pytest --cov=voicecutting tests/
```

## Core Architecture

### Processing Pipeline

The main entry point is `DiarizationPipeline` in `voicecutting/pipeline.py`, which orchestrates:

```
Audio Extraction → Speaker Diarization (includes VAD) → Post-Processing → Export
```

1. **Audio Extraction** (`core/audio_extraction.py`): Extract audio from video/audio files using ffmpeg
2. **Speaker Diarization** (`core/diarization.py`): Uses pyannote.audio pipeline which includes:
   - VAD (Voice Activity Detection)
   - Speaker embedding extraction
   - Automatic clustering to determine speaker count
3. **Post-Processing** (`core/postprocessing.py`): Apply editing-optimized rules (see below)
4. **Export** (`core/export.py`): Generate aligned tracks + annotation files

**Important**: The pipeline uses pyannote.audio's integrated diarization pipeline, which handles VAD internally. The code supports both pyannote.audio 3.x and 4.x versions with compatibility handling in `diarization.py:143-177`.

### Post-Processing Rules (Critical Differentiator)

These rules are what make VoiceCutting "editing-friendly" vs. academic diarization tools:

**Default Parameters** (hardcoded defaults):
- `min_segment_ms = 400`: Minimum segment duration
- `merge_gap_ms = 250`: Maximum gap to merge adjacent same-speaker segments
- `min_speaker_total_ms = 3000`: Minimum total duration for a speaker to be kept
- `confidence = null`: pyannote 3.1 does not expose calibrated per-segment confidence

**Rules**:
1. **Segment Merging**: Same speaker segments with gap < 250ms → merge
2. **Short Segment Filtering**:
   - Segments < 400ms are reassigned when surrounded by the same speaker, otherwise `unknown`
   - If surrounded by same speaker → merge into that speaker
3. **Ghost Speaker Elimination**: Speakers with total duration < 3s → reassign to `unknown`
4. **Overlap Detection**: Mark simultaneous speech (rare in meetings, but must be detected)

### Export Formats

**Primary Output** (default, strongly recommended):
- `speaker_0_full.wav`, `speaker_1_full.wav`, ...
  - **Same length** as original audio
  - **Same sample rate** as original
  - **Same start time** (timestamp 0)
  - Non-speaker segments filled with silence (zeros)
  - 📌 Import into editing software → automatically aligned, no manual work needed

**Secondary Output** (optional):
- `speaker_i_concat.wav`: Concatenated speech segments only
- `speaker_i_concat_map.json`: Timestamp mapping for concatenated version

**Annotation Files**:
- `segments.json` (required):
  ```json
  {
    "duration_ms": 120000,
    "sample_rate": 16000,
    "speakers": ["speaker_0", "speaker_1"],
    "segments": [
      {"start_ms": 0, "end_ms": 2500, "speaker_id": "speaker_0", "confidence": 0.92, "overlap": false},
      ...
    ],
    "unknown_segments": [...],
    "overlap_segments": [...],
    "speaker_stats": {
      "speaker_0": {"total_ms": 45000, "ratio": 0.375, "avg_segment_ms": 2100, "num_segments": 21},
      ...
    }
  }
  ```
- `segments.rttm` (optional, industry standard format)
- `segments.csv` (optional, for quick inspection)

## Key Design Constraints

### Memory Management
- Must handle 30-120 minute meetings without OOM
- Consider chunked processing for embeddings if needed
- Stream audio processing where possible

### Reproducibility
- Results must be consistent across runs on same machine
- Set random seeds for clustering algorithms
- Document any non-deterministic components

### Editing Software Compatibility
- All `speaker_i_full.wav` files must be **perfectly aligned**
- Sample rate consistency is critical
- Use standard WAV format (PCM 16-bit or 32-bit float)

## Quality Standards

### Functional Acceptance
- ✅ Automatic speaker count estimation within ±1 of ground truth
- ✅ No "ghost speakers" (speakers with < 3s total duration)
- ✅ `speaker_i_full.wav` timeline-aligned with original video
- ✅ Adjusting individual speaker track in editing software doesn't affect others

### Quality Metrics
- v0.1 does not claim a DER, unknown ratio, or speaker-count accuracy target.
- Descriptive statistics are available; a labeled benchmark is planned for v0.2.

## Implementation Status

### ✅ Completed Features
- Audio extraction from video/audio files
- Speaker diarization with pyannote.audio integration
- Automatic speaker count estimation
- Post-processing rules (merge, filter, ghost elimination)
- Export `speaker_i_full.wav` (aligned tracks)
- Export `speaker_i_concat.wav` (optional concatenated tracks)
- Full CLI interface with all parameters
- JSON/RTTM/CSV export formats
- Overlap detection
- Speaker statistics reporting
- GPU support (`--device cuda`)

### 🔄 Areas for Enhancement
- Performance optimization for very long files (>2 hours)
- Confidence calibration for better `unknown` detection
- Additional export formats if needed
- Multi-language meeting support

## Technology Stack

### Current Implementation
- **Speaker Diarization**: `pyannote.audio` (speaker-diarization-3.1 pipeline)
  - Includes integrated VAD, speaker embedding, and clustering
  - Supports both 3.x and 4.x versions (compatibility layer in code)
  - Requires HuggingFace authentication (`hf auth login`)
- **Audio Processing**: `librosa`, `soundfile`, `numpy`
- **Video/Audio Extraction**: `ffmpeg-python` with subprocess fallback
- **CLI**: `click`
- **Testing**: `pytest`, `pytest-cov`

### Key Dependencies
- `torch` and `torchaudio` for pyannote.audio
- `scikit-learn` and `hdbscan` for clustering algorithms
- `pandas` for data manipulation
- FFmpeg (system dependency) for audio/video extraction

## Project Behavior Boundaries

### What the Tool Guarantees
- ✅ Stable speaker count estimation (not affected by minor noise)
- ✅ Memory-efficient processing of long meetings
- ✅ Deterministic results (or controlled randomness with seed)
- ✅ Editing-software-ready outputs (aligned tracks)

### What the Tool Does NOT Guarantee
- ❌ Perfect handling of extended simultaneous speech (crosstalk)
- ❌ Perfect separation of very similar voices
- ❌ Classifying keyboard clicks, page turns as speech (can mark as `unknown`)

## Common Development Workflows

### Adding a New Post-Processing Rule
1. Add logic to `postprocessing.py` module
2. Add unit tests in `tests/test_postprocessing.py`
3. Verify on a local meeting sample (check segment stats and track alignment)
4. Update default parameters in config if needed

### Testing with Real Meeting Files
```bash
# Process test file
diarysplit tests/data/meeting_sample.mp4 --out tests/output/

# Check descriptive statistics (DER is not computed in v0.1)
python scripts/evaluate_diarization.py tests/output/segments.json

# Manually verify in editing software
# Import all speaker_i_full.wav into Premiere/Resolve, check alignment
```

### Debugging Speaker Count Issues
- Review speaker_stats in output: is there a "ghost speaker" with very low total_ms?
- Adjust `min_speaker_total_ms` threshold if needed
- Check if pyannote.audio authentication is working (403 errors indicate missing model access)
- Use `--num-speakers N` to override auto-detection if you know the exact count
- Enable debug logging to see detailed pipeline output

### Debugging pyannote.audio Issues
If you encounter authentication errors:
1. Ensure you've run `hf auth login` with a valid HuggingFace token
2. Accept terms for all three required models (see URLs in setup section)
3. Check `~/.cache/huggingface/` for cached models
4. The code will provide detailed error messages with links to accept model terms

### Working with Different pyannote.audio Versions
The code handles both 3.x and 4.x versions automatically:
- **4.x**: Uses `diarization.speaker_diarization` attribute (DiarizeOutput object)
- **3.x**: Uses Annotation object directly with `itertracks()`
- See `voicecutting/core/diarization.py:143-177` for compatibility logic

## Notes for Future Development

- Consider GPU acceleration for embedding extraction on long files
- Explore incremental/streaming diarization for very long recordings (>2 hours)
- Add confidence calibration for more reliable `unknown` detection
- Support for multi-language meetings (if needed)
