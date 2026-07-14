"""Post-processing module for diarization segments.

This module implements editing-optimized post-processing rules that make
VoiceCutting different from academic diarization tools.
"""

import logging
from typing import List, Dict, Optional
from collections import defaultdict

from voicecutting.core.diarization import DiarizationSegment

logger = logging.getLogger(__name__)


class SegmentPostProcessor:
    """Post-process diarization segments for editing-friendly output."""

    def __init__(
        self,
        min_segment_ms: int = 400,
        merge_gap_ms: int = 250,
        min_speaker_total_ms: int = 3000,
        min_confidence: Optional[float] = None
    ):
        """
        Initialize post-processor.

        Args:
            min_segment_ms: Minimum segment duration
            merge_gap_ms: Maximum gap to merge adjacent same-speaker segments
            min_speaker_total_ms: Minimum total duration for a speaker
            min_confidence: Minimum confidence threshold
        """
        self.min_segment_ms = min_segment_ms
        self.merge_gap_ms = merge_gap_ms
        self.min_speaker_total_ms = min_speaker_total_ms
        self.min_confidence = min_confidence

    def process(
        self,
        segments: List[DiarizationSegment],
        keep_unknown: bool = True
    ) -> List[DiarizationSegment]:
        """
        Apply all post-processing rules.

        Args:
            segments: Input diarization segments
            keep_unknown: Keep unknown segments in output

        Returns:
            Post-processed segments
        """
        logger.info("Starting post-processing...")
        logger.info(f"Input: {len(segments)} segments")

        # Sort by start time
        segments = sorted(segments, key=lambda s: s.start_ms)

        # Step 1: Merge adjacent same-speaker segments
        segments = self._merge_adjacent_segments(segments)
        logger.info(f"After merging: {len(segments)} segments")

        # Step 2: Filter short segments with low confidence
        segments = self._filter_short_segments(segments)
        logger.info(f"After filtering short segments: {len(segments)} segments")

        # Step 3: Eliminate ghost speakers
        segments = self._eliminate_ghost_speakers(segments)
        logger.info(f"After ghost elimination: {len(segments)} segments")

        # Step 4: Final cleanup - remove unknown if requested
        if not keep_unknown:
            segments = [s for s in segments if s.speaker_id != "unknown"]
            logger.info(f"After removing unknown: {len(segments)} segments")

        logger.info("Post-processing completed")
        return segments

    def _merge_adjacent_segments(self, segments: List[DiarizationSegment]) -> List[DiarizationSegment]:
        """
        Merge adjacent segments of the same speaker if gap < merge_gap_ms.

        Args:
            segments: Input segments (sorted by start_ms)

        Returns:
            Merged segments
        """
        if not segments:
            return []

        merged = []
        current = segments[0]

        for next_seg in segments[1:]:
            # Check if same speaker and gap is small enough
            gap_ms = next_seg.start_ms - current.end_ms

            if (current.speaker_id == next_seg.speaker_id and
                gap_ms >= 0 and gap_ms <= self.merge_gap_ms):
                confidences = [
                    value for value in (current.confidence, next_seg.confidence)
                    if value is not None
                ]
                # Merge: extend current segment to include next
                current = DiarizationSegment(
                    start_ms=current.start_ms,
                    end_ms=next_seg.end_ms,
                    speaker_id=current.speaker_id,
                    confidence=max(confidences) if confidences else None,
                    overlap=current.overlap or next_seg.overlap
                )
            else:
                # Cannot merge, save current and move to next
                merged.append(current)
                current = next_seg

        # Don't forget the last segment
        merged.append(current)

        return merged

    def _filter_short_segments(self, segments: List[DiarizationSegment]) -> List[DiarizationSegment]:
        """
        Filter segments shorter than min_segment_ms.

        Rules:
        - If confidence < min_confidence → mark as unknown
        - If surrounded by same speaker → merge into that speaker
        - Otherwise → mark as unknown

        Args:
            segments: Input segments

        Returns:
            Filtered segments
        """
        filtered = []

        for i, seg in enumerate(segments):
            duration = seg.duration_ms()

            if duration >= self.min_segment_ms:
                # Long enough, keep as is
                filtered.append(seg)
            else:
                # Too short
                if (seg.confidence is not None and
                    self.min_confidence is not None and
                    seg.confidence < self.min_confidence):
                    # Low confidence → unknown
                    seg.speaker_id = "unknown"
                    filtered.append(seg)
                else:
                    # Check if surrounded by same speaker
                    prev_speaker = segments[i-1].speaker_id if i > 0 else None
                    next_speaker = segments[i+1].speaker_id if i < len(segments)-1 else None

                    if prev_speaker == next_speaker and prev_speaker is not None:
                        # Surrounded by same speaker, merge into it
                        seg.speaker_id = prev_speaker
                        filtered.append(seg)
                    else:
                        # Not surrounded, mark as unknown
                        seg.speaker_id = "unknown"
                        filtered.append(seg)

        # After filtering, merge again (in case unknown segments can be merged)
        return self._merge_adjacent_segments(filtered)

    def _eliminate_ghost_speakers(self, segments: List[DiarizationSegment]) -> List[DiarizationSegment]:
        """
        Eliminate "ghost speakers" with total duration < min_speaker_total_ms.

        Reassign their segments to "unknown".

        Args:
            segments: Input segments

        Returns:
            Segments with ghost speakers eliminated
        """
        # Calculate total duration per speaker
        speaker_durations = defaultdict(int)
        for seg in segments:
            speaker_durations[seg.speaker_id] += seg.duration_ms()

        # Identify ghost speakers
        ghost_speakers = {
            speaker for speaker, total_ms in speaker_durations.items()
            if total_ms < self.min_speaker_total_ms and speaker != "unknown"
        }

        if ghost_speakers:
            logger.info(f"Ghost speakers detected: {ghost_speakers}")

        # Reassign ghost speaker segments to unknown
        for seg in segments:
            if seg.speaker_id in ghost_speakers:
                seg.speaker_id = "unknown"

        # Merge again after reassignment
        return self._merge_adjacent_segments(segments)

    def compute_speaker_stats(self, segments: List[DiarizationSegment]) -> Dict[str, Dict]:
        """
        Compute statistics for each speaker.

        Args:
            segments: Diarization segments

        Returns:
            Dictionary mapping speaker_id to stats dict
        """
        stats = defaultdict(lambda: {
            "total_ms": 0,
            "num_segments": 0,
            "segment_durations": []
        })

        for seg in segments:
            stats[seg.speaker_id]["total_ms"] += seg.duration_ms()
            stats[seg.speaker_id]["num_segments"] += 1
            stats[seg.speaker_id]["segment_durations"].append(seg.duration_ms())

        # Compute derived stats
        total_duration = sum(s["total_ms"] for s in stats.values())

        for speaker_id, speaker_stats in stats.items():
            speaker_stats["ratio"] = speaker_stats["total_ms"] / total_duration if total_duration > 0 else 0
            speaker_stats["avg_segment_ms"] = (
                sum(speaker_stats["segment_durations"]) / len(speaker_stats["segment_durations"])
                if speaker_stats["segment_durations"] else 0
            )
            # Remove temporary list to keep output clean
            del speaker_stats["segment_durations"]

        return dict(stats)
