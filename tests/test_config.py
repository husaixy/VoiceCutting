"""Tests for configuration module."""

import pytest
from voicecutting.config import DiarizationConfig, DEFAULT_CONFIG


class TestDiarizationConfig:
    """Test suite for DiarizationConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = DiarizationConfig()

        # Post-processing defaults
        assert config.min_segment_ms == 400
        assert config.merge_gap_ms == 250
        assert config.min_speaker_total_ms == 3000
        assert config.min_confidence is None

        # Speaker estimation
        assert config.num_speakers is None
        assert config.min_speakers == 1
        assert config.max_speakers == 10

        # Export options
        assert config.full_tracks is True
        assert config.concat_tracks is False
        assert config.export_json is True
        assert config.export_rttm is False
        assert config.export_csv is False

        # Audio processing
        assert config.sample_rate == 16000

    def test_custom_config(self):
        """Test custom configuration values."""
        config = DiarizationConfig(
            min_segment_ms=500,
            merge_gap_ms=300,
            num_speakers=3,
            export_rttm=True
        )

        assert config.min_segment_ms == 500
        assert config.merge_gap_ms == 300
        assert config.num_speakers == 3
        assert config.export_rttm is True

        # Check defaults still work
        assert config.min_confidence is None

    def test_default_config_instance(self):
        """Test DEFAULT_CONFIG instance."""
        assert isinstance(DEFAULT_CONFIG, DiarizationConfig)
        assert DEFAULT_CONFIG.min_segment_ms == 400

    @pytest.mark.parametrize("kwargs", [
        {"min_segment_ms": -1},
        {"min_speakers": 0},
        {"min_speakers": 3, "max_speakers": 2},
        {"num_speakers": 0},
        {"sample_rate": 0},
        {"device": "mps"},
        {"random_seed": -1},
    ])
    def test_invalid_config(self, kwargs):
        with pytest.raises(ValueError):
            DiarizationConfig(**kwargs)
