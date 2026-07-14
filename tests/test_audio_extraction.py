"""Tests for header-free ffmpeg audio extraction."""

import numpy as np
import pytest
import soundfile as sf

from voicecutting.core.audio_extraction import AudioExtractor


def test_extract_preserves_exact_sample_count(tmp_path):
    sample_rate = 16000
    source = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
    input_file = tmp_path / "input.wav"
    output_file = tmp_path / "nested" / "output.wav"
    sf.write(input_file, source, sample_rate, subtype="PCM_16")

    audio, actual_rate = AudioExtractor(sample_rate).extract(
        str(input_file), str(output_file)
    )

    assert actual_rate == sample_rate
    assert len(audio) == len(source)
    assert output_file.exists()


def test_extract_missing_file():
    with pytest.raises(FileNotFoundError):
        AudioExtractor().extract("missing.wav")


def test_get_duration(tmp_path):
    input_file = tmp_path / "duration.wav"
    sf.write(input_file, np.zeros(8000, dtype=np.float32), 16000)
    assert AudioExtractor().get_duration(str(input_file)) == pytest.approx(0.5, abs=0.01)
