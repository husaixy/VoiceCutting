"""Tests for pyannote output compatibility and normalization."""

import numpy as np
import pytest

from voicecutting.core.diarization import DiarizationSegment, SpeakerDiarizer


class Turn:
    def __init__(self, start, end):
        self.start = start
        self.end = end


class Annotation:
    def itertracks(self, yield_label=False):
        yield Turn(1.0, 2.0), None, "SPEAKER_01"
        yield Turn(0.0, 0.5), None, "SPEAKER_00"


class FakePipeline:
    def __init__(self, output):
        self.output = output
        self.params = None

    def __call__(self, audio, **params):
        self.params = params
        assert audio["waveform"].shape == (1, 1600)
        return self.output


def run_diarizer(output, **kwargs):
    diarizer = SpeakerDiarizer(**kwargs)
    diarizer._pipeline = FakePipeline(output)
    segments, metadata = diarizer.diarize(
        np.zeros(1600, dtype=np.float32), 16000
    )
    return diarizer, segments, metadata


def test_pyannote_3_output_and_auto_speakers():
    diarizer, segments, metadata = run_diarizer(
        Annotation(), min_speakers=2, max_speakers=5
    )
    assert [segment.speaker_id for segment in segments] == ["speaker_0", "speaker_1"]
    assert all(segment.confidence is None for segment in segments)
    assert diarizer._pipeline.params == {"min_speakers": 2, "max_speakers": 5}
    assert metadata["speaker_label_map"] == {
        "SPEAKER_00": "speaker_0",
        "SPEAKER_01": "speaker_1",
    }


def test_pyannote_4_output_and_fixed_speakers():
    output = type("DiarizeOutput", (), {"speaker_diarization": Annotation()})()
    diarizer, segments, _ = run_diarizer(output, num_speakers=2)
    assert len(segments) == 2
    assert diarizer._pipeline.params == {"num_speakers": 2}


def test_unknown_output_raises():
    with pytest.raises(RuntimeError, match="Unknown diarization output"):
        run_diarizer(object())


def test_overlap_detection_with_unknown_confidence():
    diarizer = SpeakerDiarizer()
    overlaps = diarizer.detect_overlaps([
        DiarizationSegment(0, 1000, "speaker_0", None),
        DiarizationSegment(500, 1500, "speaker_1", 0.8),
        DiarizationSegment(1600, 2000, "speaker_1", 0.9),
    ])
    assert len(overlaps) == 1
    assert (overlaps[0].start_ms, overlaps[0].end_ms) == (500, 1000)
    assert overlaps[0].confidence is None
