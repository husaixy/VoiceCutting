"""Configuration module with default parameters for VoiceCutting."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class DiarizationConfig:
    """Configuration for speaker diarization and post-processing."""

    # Post-processing parameters (editing-optimized defaults)
    min_segment_ms: int = 400
    """Minimum segment duration in milliseconds"""

    merge_gap_ms: int = 250
    """Maximum gap to merge adjacent same-speaker segments (ms)"""

    min_speaker_total_ms: int = 3000
    """Minimum total duration for a speaker to be kept (prevents ghost speakers)"""

    min_confidence: Optional[float] = None
    """Optional threshold used only when segments contain confidence scores"""

    # Speaker estimation
    num_speakers: Optional[int] = None
    """Fixed number of speakers (overrides auto if set)"""

    min_speakers: int = 1
    """Minimum number of speakers to consider"""

    max_speakers: int = 10
    """Maximum number of speakers to consider"""

    # Export options
    full_tracks: bool = True
    """Export full-length aligned tracks (speaker_i_full.wav)"""

    concat_tracks: bool = False
    """Export concatenated tracks (speaker_i_concat.wav)"""

    export_json: bool = True
    """Export segments.json"""

    export_rttm: bool = False
    """Export RTTM format"""

    export_csv: bool = False
    """Export CSV format"""

    keep_unknown: bool = True
    """Keep unknown/unassigned segments in output"""

    # Audio processing
    sample_rate: int = 16000
    """Target sample rate for processing"""

    # Other
    device: str = "cpu"
    """Device for inference ('cpu' or 'cuda')"""

    random_seed: int = 42
    """Random seed for reproducibility"""

    def __post_init__(self):
        """Validate configuration values early."""
        if self.min_segment_ms < 0 or self.merge_gap_ms < 0:
            raise ValueError("Segment durations and merge gaps must be non-negative")
        if self.min_speaker_total_ms < 0:
            raise ValueError("Minimum speaker duration must be non-negative")
        if self.min_speakers < 1 or self.max_speakers < self.min_speakers:
            raise ValueError("Speaker range must satisfy 1 <= min_speakers <= max_speakers")
        if self.num_speakers is not None and self.num_speakers < 1:
            raise ValueError("num_speakers must be at least 1")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("device must be 'cpu' or 'cuda'")
        if self.random_seed < 0:
            raise ValueError("random_seed must be non-negative")


# Default configuration instance
DEFAULT_CONFIG = DiarizationConfig()
