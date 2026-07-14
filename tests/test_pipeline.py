"""Integration-style tests for pipeline orchestration."""

import json
import numpy as np
import soundfile as sf

from voicecutting.config import DiarizationConfig
from voicecutting.core.diarization import DiarizationSegment
from voicecutting.pipeline import DiarizationPipeline


def test_pipeline_exports_aligned_tracks(monkeypatch, tmp_path):
    config = DiarizationConfig(
        min_speaker_total_ms=0,
        concat_tracks=True,
        export_rttm=True,
        export_csv=True,
        random_seed=7,
    )
    pipeline = DiarizationPipeline(config)
    audio = np.linspace(-0.25, 0.25, 16000, dtype=np.float32)

    monkeypatch.setattr(pipeline.audio_extractor, "extract", lambda _: (audio, 16000))
    monkeypatch.setattr(
        pipeline.diarizer,
        "diarize",
        lambda *_: ([
            DiarizationSegment(0, 500, "speaker_0", None),
            DiarizationSegment(500, 1000, "speaker_1", None),
        ], {"num_speakers": 2}),
    )

    result = pipeline.process("ignored.wav", tmp_path / "new-output")

    assert result["speakers"] == ["speaker_0", "speaker_1"]
    assert set(result["audio_files"]) == {"full_tracks", "concat_tracks"}
    for path in result["audio_files"]["full_tracks"].values():
        track, rate = sf.read(path)
        assert rate == 16000
        assert len(track) == len(audio)

    data = json.loads((tmp_path / "new-output" / "segments.json").read_text())
    assert data["segments"][0]["confidence"] is None
    assert (tmp_path / "new-output" / "segments.rttm").exists()
    assert (tmp_path / "new-output" / "segments.csv").exists()


def test_random_seed_is_repeatable():
    pipeline = DiarizationPipeline(DiarizationConfig(random_seed=123))
    pipeline._set_random_seed()
    first = np.random.random(3)
    pipeline._set_random_seed()
    second = np.random.random(3)
    assert np.array_equal(first, second)
