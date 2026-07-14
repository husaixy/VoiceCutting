"""Tests for export module."""

import json
import numpy as np
from pathlib import Path

from voicecutting.core.diarization import DiarizationSegment
from voicecutting.core.export import AudioExporter, AnnotationExporter


class TestAudioExporter:
    """Test suite for AudioExporter."""

    def test_export_full_tracks(self, temp_output_dir):
        """Test export of full-length aligned tracks."""
        sample_rate = 16000
        duration_seconds = 5
        audio = np.random.randn(sample_rate * duration_seconds).astype(np.float32) * 0.1

        segments = [
            DiarizationSegment(0, 2000, "speaker_0", 0.9),
            DiarizationSegment(2000, 3000, "speaker_1", 0.9),
            DiarizationSegment(3000, 5000, "speaker_0", 0.9),
        ]

        speakers = ["speaker_0", "speaker_1"]

        exporter = AudioExporter(sample_rate=sample_rate)
        output_files = exporter.export_full_tracks(
            audio, segments, temp_output_dir, speakers
        )

        # Check that files were created
        assert "speaker_0" in output_files
        assert "speaker_1" in output_files

        assert Path(output_files["speaker_0"]).exists()
        assert Path(output_files["speaker_1"]).exists()

    def test_export_concat_tracks(self, temp_output_dir):
        """Test export of concatenated tracks."""
        sample_rate = 16000
        duration_seconds = 5
        audio = np.random.randn(sample_rate * duration_seconds).astype(np.float32) * 0.1

        segments = [
            DiarizationSegment(0, 2000, "speaker_0", 0.9),
            DiarizationSegment(2000, 3000, "speaker_1", 0.9),
            DiarizationSegment(3000, 5000, "speaker_0", 0.9),
        ]

        speakers = ["speaker_0", "speaker_1"]

        exporter = AudioExporter(sample_rate=sample_rate)
        output_files = exporter.export_concat_tracks(
            audio, segments, temp_output_dir, speakers
        )

        # Check that files were created
        assert "speaker_0" in output_files
        assert "speaker_1" in output_files

        assert Path(output_files["speaker_0"]["audio_file"]).exists()
        assert Path(output_files["speaker_0"]["map_file"]).exists()


class TestAnnotationExporter:
    """Test suite for AnnotationExporter."""

    def test_export_json(self, temp_output_dir):
        """Test JSON export."""
        segments = [
            DiarizationSegment(0, 2000, "speaker_0", 0.9),
            DiarizationSegment(2000, 3000, "speaker_1", 0.9),
        ]

        speakers = ["speaker_0", "speaker_1"]
        speaker_stats = {
            "speaker_0": {"total_ms": 2000, "num_segments": 1, "ratio": 0.4, "avg_segment_ms": 2000},
            "speaker_1": {"total_ms": 1000, "num_segments": 1, "ratio": 0.2, "avg_segment_ms": 1000}
        }

        output_file = temp_output_dir / "segments.json"

        AnnotationExporter.export_json(
            segments=segments,
            output_file=output_file,
            duration_ms=5000,
            sample_rate=16000,
            speakers=speakers,
            speaker_stats=speaker_stats
        )

        # Check file exists
        assert output_file.exists()

        # Load and verify contents
        with open(output_file, 'r') as f:
            data = json.load(f)

        assert data["duration_ms"] == 5000
        assert data["sample_rate"] == 16000
        assert len(data["speakers"]) == 2
        assert len(data["segments"]) == 2
        assert data["segments"][0]["speaker_id"] == "speaker_0"

    def test_export_rttm(self, temp_output_dir):
        """Test RTTM export."""
        segments = [
            DiarizationSegment(0, 2000, "speaker_0", 0.9),
            DiarizationSegment(2000, 3000, "speaker_1", 0.9),
        ]

        output_file = temp_output_dir / "segments.rttm"

        AnnotationExporter.export_rttm(segments, output_file)

        # Check file exists
        assert output_file.exists()

        # Read and verify format
        with open(output_file, 'r') as f:
            lines = f.readlines()

        assert len(lines) == 2
        assert lines[0].startswith("SPEAKER")
        assert "speaker_0" in lines[0]
        assert "speaker_1" in lines[1]

    def test_export_csv(self, temp_output_dir):
        """Test CSV export."""
        segments = [
            DiarizationSegment(0, 2000, "speaker_0", 0.9),
            DiarizationSegment(2000, 3000, "speaker_1", 0.9),
        ]

        output_file = temp_output_dir / "segments.csv"

        AnnotationExporter.export_csv(segments, output_file)

        # Check file exists
        assert output_file.exists()

        # Read and verify contents
        with open(output_file, 'r') as f:
            lines = f.readlines()

        # Should have header + 2 data rows
        assert len(lines) == 3
        assert "start_ms" in lines[0]
        assert "speaker_0" in lines[1]
        assert "speaker_1" in lines[2]
