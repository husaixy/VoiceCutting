"""Main processing pipeline for VoiceCutting."""

import logging
import random
from pathlib import Path
from typing import Dict
import numpy as np

from voicecutting.config import DiarizationConfig
from voicecutting.core.audio_extraction import AudioExtractor
from voicecutting.core.diarization import SpeakerDiarizer
from voicecutting.core.postprocessing import SegmentPostProcessor
from voicecutting.core.export import AudioExporter, AnnotationExporter

logger = logging.getLogger(__name__)


class DiarizationPipeline:
    """Main pipeline for speaker diarization and audio export."""

    def __init__(self, config: DiarizationConfig):
        """
        Initialize pipeline with configuration.

        Args:
            config: Diarization configuration
        """
        self.config = config

        # Initialize components
        self.audio_extractor = AudioExtractor(sample_rate=config.sample_rate)
        self.diarizer = SpeakerDiarizer(
            device=config.device,
            num_speakers=config.num_speakers,
            min_speakers=config.min_speakers,
            max_speakers=config.max_speakers
        )
        self.postprocessor = SegmentPostProcessor(
            min_segment_ms=config.min_segment_ms,
            merge_gap_ms=config.merge_gap_ms,
            min_speaker_total_ms=config.min_speaker_total_ms,
            min_confidence=config.min_confidence
        )
        self.audio_exporter = AudioExporter(sample_rate=config.sample_rate)
        self.annotation_exporter = AnnotationExporter()

    def _set_random_seed(self):
        """Apply best-effort deterministic settings for supported backends."""
        import torch

        random.seed(self.config.random_seed)
        np.random.seed(self.config.random_seed)
        torch.manual_seed(self.config.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.random_seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    def process(self, input_file: str, output_dir: Path) -> Dict:
        """
        Run complete diarization pipeline.

        Args:
            input_file: Path to input audio/video file
            output_dir: Output directory for results

        Returns:
            Dictionary containing processing results and metadata
        """
        logger.info("=" * 60)

        self._set_random_seed()
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Starting VoiceCutting pipeline")
        logger.info("=" * 60)

        # Step 1: Extract audio
        logger.info("[1/5] Extracting audio...")
        audio, sample_rate = self.audio_extractor.extract(input_file)
        duration_ms = int(len(audio) / sample_rate * 1000)

        # Step 2: Speaker Diarization (includes VAD internally)
        # Note: VAD is skipped as standalone step since diarization pipeline includes it
        logger.info("[2/5] Running speaker diarization (includes VAD)...")
        segments, metadata = self.diarizer.diarize(audio, sample_rate)

        # Step 3: Post-processing
        logger.info("[3/5] Post-processing segments...")
        segments = self.postprocessor.process(segments, keep_unknown=self.config.keep_unknown)

        # Detect overlaps
        overlap_segments = self.diarizer.detect_overlaps(segments)

        # Compute speaker stats
        speaker_stats = self.postprocessor.compute_speaker_stats(segments)

        # Get list of speakers (excluding unknown)
        speakers = sorted([
            s for s in set(seg.speaker_id for seg in segments)
            if s != "unknown"
        ])

        # Step 4: Export audio tracks
        logger.info("[4/5] Exporting audio tracks...")
        audio_files = {}

        if self.config.full_tracks:
            full_track_files = self.audio_exporter.export_full_tracks(
                audio, segments, output_dir, speakers
            )
            audio_files["full_tracks"] = full_track_files

        if self.config.concat_tracks:
            concat_track_files = self.audio_exporter.export_concat_tracks(
                audio, segments, output_dir, speakers
            )
            audio_files["concat_tracks"] = concat_track_files

        # Step 5: Export annotations
        logger.info("[5/5] Exporting annotations...")

        # Separate unknown segments
        unknown_segments = [seg for seg in segments if seg.speaker_id == "unknown"]
        main_segments = [seg for seg in segments if seg.speaker_id != "unknown"]

        if self.config.export_json:
            json_file = output_dir / "segments.json"
            self.annotation_exporter.export_json(
                segments=main_segments,
                output_file=json_file,
                duration_ms=duration_ms,
                sample_rate=sample_rate,
                speakers=speakers,
                speaker_stats=speaker_stats,
                unknown_segments=unknown_segments if unknown_segments else None,
                overlap_segments=overlap_segments if overlap_segments else None
            )

        if self.config.export_rttm:
            rttm_file = output_dir / "segments.rttm"
            self.annotation_exporter.export_rttm(main_segments, rttm_file)

        if self.config.export_csv:
            csv_file = output_dir / "segments.csv"
            self.annotation_exporter.export_csv(main_segments, csv_file)

        logger.info("=" * 60)
        logger.info("Pipeline completed successfully!")
        logger.info("=" * 60)

        # Return results
        return {
            "duration_ms": duration_ms,
            "sample_rate": sample_rate,
            "speakers": speakers,
            "segments": [
                {
                    "start_ms": seg.start_ms,
                    "end_ms": seg.end_ms,
                    "speaker_id": seg.speaker_id,
                    "confidence": seg.confidence,
                    "overlap": seg.overlap
                }
                for seg in main_segments
            ],
            "unknown_segments": [
                {
                    "start_ms": seg.start_ms,
                    "end_ms": seg.end_ms
                }
                for seg in unknown_segments
            ] if unknown_segments else [],
            "overlap_segments": [
                {
                    "start_ms": seg.start_ms,
                    "end_ms": seg.end_ms,
                    "speaker_id": seg.speaker_id
                }
                for seg in overlap_segments
            ] if overlap_segments else [],
            "speaker_stats": speaker_stats,
            "audio_files": audio_files
        }
