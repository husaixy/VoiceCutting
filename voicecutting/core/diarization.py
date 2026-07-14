"""Speaker diarization module."""

import logging
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import torch

logger = logging.getLogger(__name__)


@dataclass
class DiarizationSegment:
    """Represents a diarization segment with speaker label."""

    start_ms: int
    end_ms: int
    speaker_id: str
    confidence: Optional[float] = None
    overlap: bool = False

    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms

    def __repr__(self):
        overlap_str = " [OVERLAP]" if self.overlap else ""
        confidence = "unknown" if self.confidence is None else f"{self.confidence:.2f}"
        return f"DiarizationSegment({self.start_ms}ms-{self.end_ms}ms, {self.speaker_id}, conf={confidence}{overlap_str})"


class SpeakerDiarizer:
    """Speaker diarization using pyannote.audio."""

    def __init__(
        self,
        device: str = "cpu",
        num_speakers: Optional[int] = None,
        min_speakers: int = 1,
        max_speakers: int = 10
    ):
        """
        Initialize speaker diarizer.

        Args:
            device: Device for inference ('cpu' or 'cuda')
            num_speakers: Fixed number of speakers (None for auto-detection)
            min_speakers: Minimum number of speakers to consider
            max_speakers: Maximum number of speakers to consider
        """
        self.device = device
        self.num_speakers = num_speakers
        self.min_speakers = min_speakers
        self.max_speakers = max_speakers

        # Lazy load model
        self._pipeline = None

    def _load_pipeline(self):
        """Lazy load the diarization pipeline."""
        if self._pipeline is None:
            try:
                from pyannote.audio import Pipeline

                logger.info("Loading pyannote diarization pipeline...")

                # In pyannote.audio 4.0+, authentication is handled automatically
                # via hf auth login, no need to pass token
                self._pipeline = Pipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1"
                )

                if torch.cuda.is_available() and self.device == "cuda":
                    self._pipeline.to(torch.device("cuda"))
                    logger.info("Using CUDA for diarization")
                else:
                    logger.info("Using CPU for diarization")

                logger.info("Diarization pipeline loaded successfully")

            except Exception as e:
                error_msg = str(e)
                if "403" in error_msg or "gated" in error_msg.lower() or "access" in error_msg.lower():
                    raise RuntimeError(
                        f"Error loading diarization pipeline: Access denied.\n"
                        f"Please:\n"
                        f"1. Visit https://huggingface.co/pyannote/speaker-diarization-3.1\n"
                        f"2. Click 'Agree and access repository'\n"
                        f"3. Also accept: https://huggingface.co/pyannote/segmentation-3.0\n"
                        f"4. And accept: https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM\n"
                        f"5. Run: hf auth login\n"
                        f"Original error: {e}"
                    )
                raise RuntimeError(f"Error loading diarization pipeline: {e}")

    def diarize(
        self,
        audio: np.ndarray,
        sample_rate: int
    ) -> Tuple[List[DiarizationSegment], Dict[str, any]]:
        """
        Perform speaker diarization on audio.

        Args:
            audio: Audio array (mono, float32)
            sample_rate: Sample rate of audio
        Returns:
            Tuple of (diarization_segments, metadata)
        """
        self._load_pipeline()

        logger.info("Running speaker diarization...")

        # Prepare audio for pyannote
        waveform = torch.from_numpy(audio).unsqueeze(0)  # Add channel dimension
        audio_dict = {
            "waveform": waveform,
            "sample_rate": sample_rate
        }

        # Run diarization
        params = {}
        if self.num_speakers is not None:
            params["num_speakers"] = self.num_speakers
        else:
            params["min_speakers"] = self.min_speakers
            params["max_speakers"] = self.max_speakers

        diarization = self._pipeline(audio_dict, **params)

        # Debug: log the type of diarization output
        logger.info(f"Diarization output type: {type(diarization)}")

        # Convert to DiarizationSegment list
        # Handle both pyannote.audio 3.x and 4.x output formats
        segments = []
        speakers_found = set()

        # pyannote.audio 4.x returns a DiarizeOutput object
        if hasattr(diarization, 'speaker_diarization'):
            # Use speaker_diarization attribute (Annotation object)
            annotation = diarization.speaker_diarization
            logger.info(f"Using speaker_diarization attribute (pyannote.audio 4.x), type: {type(annotation)}")

            # Annotation objects support itertracks
            for turn, _, speaker in annotation.itertracks(yield_label=True):
                start_ms = int(turn.start * 1000)
                end_ms = int(turn.end * 1000)
                speaker_id = str(speaker)

                segments.append(DiarizationSegment(
                    start_ms=start_ms,
                    end_ms=end_ms,
                    speaker_id=speaker_id,
                    confidence=None
                ))
                speakers_found.add(speaker_id)
        elif hasattr(diarization, 'itertracks'):
            # pyannote.audio 3.x - Annotation object directly
            logger.info("Using Annotation object directly (pyannote.audio 3.x)")
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                start_ms = int(turn.start * 1000)
                end_ms = int(turn.end * 1000)
                # Keep speaker IDs consistent with 4.x format
                speaker_id = str(speaker)

                segments.append(DiarizationSegment(
                    start_ms=start_ms,
                    end_ms=end_ms,
                    speaker_id=speaker_id,
                    confidence=None
                ))
                speakers_found.add(speaker_id)
        else:
            raise RuntimeError(f"Unknown diarization output format: {type(diarization)}")

        # Normalize backend labels to stable editing-friendly IDs.
        speaker_map = {
            raw_id: f"speaker_{index}"
            for index, raw_id in enumerate(sorted(speakers_found))
        }
        for segment in segments:
            segment.speaker_id = speaker_map[segment.speaker_id]
        speakers_found = set(speaker_map.values())

        # Sort segments by start time
        segments.sort(key=lambda s: s.start_ms)

        logger.info(f"Diarization found {len(speakers_found)} speakers in {len(segments)} segments")
        logger.info(f"Speakers: {sorted(speakers_found)}")

        # Compute metadata
        metadata = {
            "num_speakers": len(speakers_found),
            "speakers": sorted(speakers_found),
            "total_segments": len(segments),
            "speaker_label_map": speaker_map,
        }

        return segments, metadata

    def detect_overlaps(self, segments: List[DiarizationSegment]) -> List[DiarizationSegment]:
        """
        Detect overlapping speech segments.

        Args:
            segments: List of diarization segments

        Returns:
            List of overlap segments
        """
        overlaps = []

        for i, seg1 in enumerate(segments):
            for seg2 in segments[i+1:]:
                # Check if segments overlap
                if seg1.speaker_id != seg2.speaker_id:
                    overlap_start = max(seg1.start_ms, seg2.start_ms)
                    overlap_end = min(seg1.end_ms, seg2.end_ms)

                    if overlap_start < overlap_end:
                        # Create overlap segment
                        confidence = None
                        if seg1.confidence is not None and seg2.confidence is not None:
                            confidence = min(seg1.confidence, seg2.confidence)

                        overlap_seg = DiarizationSegment(
                            start_ms=overlap_start,
                            end_ms=overlap_end,
                            speaker_id=f"{seg1.speaker_id}+{seg2.speaker_id}",
                            confidence=confidence,
                            overlap=True
                        )
                        overlaps.append(overlap_seg)

        if overlaps:
            logger.info(f"Detected {len(overlaps)} overlap segments")

        return overlaps
