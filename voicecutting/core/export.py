"""Export module for generating output files."""

import logging
import json
import csv
from pathlib import Path
from typing import List, Dict
import numpy as np
import soundfile as sf

from voicecutting.core.diarization import DiarizationSegment

logger = logging.getLogger(__name__)


class AudioExporter:
    """Export per-speaker audio tracks."""

    def __init__(self, sample_rate: int = 16000):
        """
        Initialize audio exporter.

        Args:
            sample_rate: Sample rate for output audio files
        """
        self.sample_rate = sample_rate

    def _sample_bounds(self, seg: DiarizationSegment, audio_length: int):
        """Convert a segment to clamped sample bounds."""
        start_sample = int(seg.start_ms / 1000 * self.sample_rate)
        end_sample = int(seg.end_ms / 1000 * self.sample_rate)
        start_sample = max(0, min(start_sample, audio_length))
        end_sample = max(0, min(end_sample, audio_length))
        return start_sample, end_sample

    def export_full_tracks(
        self,
        audio: np.ndarray,
        segments: List[DiarizationSegment],
        output_dir: Path,
        speakers: List[str]
    ) -> Dict[str, str]:
        """
        Export full-length aligned tracks (speaker_i_full.wav).

        Each track has the same length as the original audio,
        with non-speaker segments filled with silence.

        Args:
            audio: Original audio array
            segments: Diarization segments
            output_dir: Output directory
            speakers: List of speaker IDs

        Returns:
            Dictionary mapping speaker_id to output file path
        """
        logger.info("Exporting full-length aligned tracks...")

        output_dir.mkdir(parents=True, exist_ok=True)
        output_files = {}
        audio_length = len(audio)

        for speaker_id in speakers:
            if speaker_id == "unknown":
                continue  # Skip unknown speaker for separate tracks

            # Create empty track (all zeros)
            speaker_track = np.zeros_like(audio)

            # Fill in speaker segments
            for seg in segments:
                if seg.speaker_id == speaker_id:
                    start_sample, end_sample = self._sample_bounds(seg, audio_length)

                    if start_sample < end_sample:
                        speaker_track[start_sample:end_sample] = audio[start_sample:end_sample]

            # Save track
            output_file = output_dir / f"{speaker_id}_full.wav"
            sf.write(output_file, speaker_track, self.sample_rate)
            output_files[speaker_id] = str(output_file)

            logger.info(f"Exported: {output_file}")

        return output_files

    def export_concat_tracks(
        self,
        audio: np.ndarray,
        segments: List[DiarizationSegment],
        output_dir: Path,
        speakers: List[str]
    ) -> Dict[str, Dict]:
        """
        Export concatenated tracks (speaker_i_concat.wav) with mapping.

        Args:
            audio: Original audio array
            segments: Diarization segments
            output_dir: Output directory
            speakers: List of speaker IDs

        Returns:
            Dictionary mapping speaker_id to {audio_file, map_file}
        """
        logger.info("Exporting concatenated tracks...")

        output_dir.mkdir(parents=True, exist_ok=True)
        output_files = {}
        audio_length = len(audio)

        for speaker_id in speakers:
            if speaker_id == "unknown":
                continue

            # Collect all segments for this speaker
            speaker_segments = [seg for seg in segments if seg.speaker_id == speaker_id]

            if not speaker_segments:
                continue

            # Concatenate audio
            concat_audio = []
            segment_map = []

            current_pos_ms = 0
            for seg in speaker_segments:
                start_sample, end_sample = self._sample_bounds(seg, audio_length)

                # Extract segment audio
                segment_audio = audio[start_sample:end_sample]
                concat_audio.append(segment_audio)

                # Record mapping
                segment_duration_ms = len(segment_audio) / self.sample_rate * 1000
                segment_map.append({
                    "original_start_ms": seg.start_ms,
                    "original_end_ms": seg.end_ms,
                    "concat_start_ms": int(current_pos_ms),
                    "concat_end_ms": int(current_pos_ms + segment_duration_ms)
                })
                current_pos_ms += segment_duration_ms

            # Concatenate all segments
            concat_audio = np.concatenate(concat_audio)

            # Save audio file
            audio_file = output_dir / f"{speaker_id}_concat.wav"
            sf.write(audio_file, concat_audio, self.sample_rate)

            # Save mapping file
            map_file = output_dir / f"{speaker_id}_concat_map.json"
            with open(map_file, 'w', encoding='utf-8') as f:
                json.dump(segment_map, f, indent=2)

            output_files[speaker_id] = {
                "audio_file": str(audio_file),
                "map_file": str(map_file)
            }

            logger.info(f"Exported: {audio_file} (with mapping)")

        return output_files


class AnnotationExporter:
    """Export annotation files (JSON, RTTM, CSV)."""

    @staticmethod
    def export_json(
        segments: List[DiarizationSegment],
        output_file: Path,
        duration_ms: int,
        sample_rate: int,
        speakers: List[str],
        speaker_stats: Dict[str, Dict],
        unknown_segments: List[DiarizationSegment] = None,
        overlap_segments: List[DiarizationSegment] = None
    ):
        """
        Export segments to JSON format.

        Args:
            segments: All segments
            output_file: Output JSON file path
            duration_ms: Total audio duration
            sample_rate: Audio sample rate
            speakers: List of speaker IDs
            speaker_stats: Speaker statistics
            unknown_segments: Unknown segments (optional)
            overlap_segments: Overlap segments (optional)
        """
        logger.info(f"Exporting JSON: {output_file}")

        output_file.parent.mkdir(parents=True, exist_ok=True)

        data = {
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
                for seg in segments
            ],
            "speaker_stats": speaker_stats
        }

        if unknown_segments:
            data["unknown_segments"] = [
                {
                    "start_ms": seg.start_ms,
                    "end_ms": seg.end_ms,
                    "confidence": seg.confidence
                }
                for seg in unknown_segments
            ]

        if overlap_segments:
            data["overlap_segments"] = [
                {
                    "start_ms": seg.start_ms,
                    "end_ms": seg.end_ms,
                    "speaker_id": seg.speaker_id,
                    "confidence": seg.confidence
                }
                for seg in overlap_segments
            ]

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info("JSON exported successfully")

    @staticmethod
    def export_rttm(segments: List[DiarizationSegment], output_file: Path):
        """
        Export segments to RTTM format (industry standard).

        RTTM format:
        SPEAKER <filename> 1 <start> <duration> <NA> <NA> <speaker> <NA> <NA>

        Args:
            segments: Diarization segments
            output_file: Output RTTM file path
        """
        logger.info(f"Exporting RTTM: {output_file}")

        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w', encoding='utf-8') as f:
            for seg in segments:
                start_sec = seg.start_ms / 1000
                duration_sec = seg.duration_ms() / 1000
                speaker = seg.speaker_id

                # RTTM format line
                line = f"SPEAKER {output_file.stem} 1 {start_sec:.3f} {duration_sec:.3f} <NA> <NA> {speaker} <NA> <NA>\n"
                f.write(line)

        logger.info("RTTM exported successfully")

    @staticmethod
    def export_csv(segments: List[DiarizationSegment], output_file: Path):
        """
        Export segments to CSV format.

        Args:
            segments: Diarization segments
            output_file: Output CSV file path
        """
        logger.info(f"Exporting CSV: {output_file}")

        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['start_ms', 'end_ms', 'duration_ms', 'speaker_id', 'confidence', 'overlap'])

            for seg in segments:
                writer.writerow([
                    seg.start_ms,
                    seg.end_ms,
                    seg.duration_ms(),
                    seg.speaker_id,
                    "" if seg.confidence is None else seg.confidence,
                    seg.overlap
                ])

        logger.info("CSV exported successfully")
