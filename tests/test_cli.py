"""Tests for the public command-line interface."""

from click.testing import CliRunner

from voicecutting.cli import main


class FakePipeline:
    last_config = None

    def __init__(self, config):
        FakePipeline.last_config = config

    def process(self, input_file, output_dir):
        return {
            "duration_ms": 1000,
            "sample_rate": 16000,
            "speakers": ["speaker_0"],
            "segments": [{}],
            "unknown_segments": [],
            "overlap_segments": [],
            "speaker_stats": {
                "speaker_0": {
                    "total_ms": 1000,
                    "ratio": 1.0,
                    "num_segments": 1,
                }
            },
        }


def test_cli_fixed_speaker_options(monkeypatch, tmp_path):
    monkeypatch.setattr("voicecutting.cli.DiarizationPipeline", FakePipeline)
    input_file = tmp_path / "input.wav"
    input_file.write_bytes(b"placeholder")

    result = CliRunner().invoke(main, [
        str(input_file), "--out", str(tmp_path / "out"),
        "--num-speakers", "2", "--min-speakers", "1", "--max-speakers", "4",
    ])

    assert result.exit_code == 0, result.output
    assert FakePipeline.last_config.num_speakers == 2
    assert FakePipeline.last_config.max_speakers == 4


def test_cli_rejects_invalid_speaker_range(tmp_path):
    input_file = tmp_path / "input.wav"
    input_file.write_bytes(b"placeholder")
    result = CliRunner().invoke(main, [
        str(input_file), "--out", str(tmp_path / "out"),
        "--min-speakers", "4", "--max-speakers", "2",
    ])
    assert result.exit_code == 2
    assert "min_speakers" in result.output
