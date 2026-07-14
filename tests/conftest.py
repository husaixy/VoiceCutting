"""Test configuration and fixtures."""

import pytest
import numpy as np


@pytest.fixture
def sample_audio():
    """Generate a simple test audio signal."""
    sample_rate = 16000
    duration_seconds = 10
    samples = int(sample_rate * duration_seconds)

    # Generate a simple sine wave
    t = np.linspace(0, duration_seconds, samples)
    audio = np.sin(2 * np.pi * 440 * t).astype(np.float32) * 0.5

    return audio, sample_rate


@pytest.fixture
def temp_output_dir(tmp_path):
    """Create a temporary output directory."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    return output_dir
