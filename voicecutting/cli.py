"""Command-line interface for VoiceCutting."""

import click
from pathlib import Path
from typing import Optional
import logging

from voicecutting.config import DiarizationConfig
from voicecutting.pipeline import DiarizationPipeline


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@click.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.option('--out', '-o', 'output_dir', type=click.Path(), required=True,
              help='Output directory for results')
@click.option('--num-speakers', type=int, default=None,
              help='Fixed number of speakers (overrides auto-estimation)')
@click.option('--min-speakers', type=click.IntRange(min=1), default=1, show_default=True,
              help='Minimum number of speakers for auto-estimation')
@click.option('--max-speakers', type=click.IntRange(min=1), default=10, show_default=True,
              help='Maximum number of speakers for auto-estimation')
@click.option('--full-tracks/--no-full-tracks', default=True,
              help='Export full-length aligned tracks (speaker_i_full.wav)')
@click.option('--concat-tracks/--no-concat-tracks', default=False,
              help='Export concatenated tracks (speaker_i_concat.wav)')
@click.option('--export-json/--no-export-json', default=True,
              help='Export segments.json')
@click.option('--export-rttm/--no-export-rttm', default=False,
              help='Export RTTM format')
@click.option('--export-csv/--no-export-csv', default=False,
              help='Export CSV format')
@click.option('--min-seg-ms', type=int, default=400,
              help='Minimum segment duration (ms)')
@click.option('--merge-gap-ms', type=int, default=250,
              help='Maximum gap to merge adjacent same-speaker segments (ms)')
@click.option('--min-speaker-total-ms', type=int, default=3000,
              help='Minimum total duration for a speaker (ms)')
@click.option('--keep-unknown/--no-keep-unknown', default=True,
              help='Keep unknown/unassigned segments')
@click.option('--device', type=str, default='cpu',
              help='Device for inference (cpu or cuda)')
@click.option('--seed', type=int, default=42,
              help='Random seed for reproducibility')
def main(
    input_file: str,
    output_dir: str,
    num_speakers: Optional[int],
    min_speakers: int,
    max_speakers: int,
    full_tracks: bool,
    concat_tracks: bool,
    export_json: bool,
    export_rttm: bool,
    export_csv: bool,
    min_seg_ms: int,
    merge_gap_ms: int,
    min_speaker_total_ms: int,
    keep_unknown: bool,
    device: str,
    seed: int
):
    """
    VoiceCutting: Speaker diarization tool optimized for video editing.

    Extract per-speaker audio tracks from meeting recordings for easy editing
    in video software like 剪映, Premiere Pro, or DaVinci Resolve.
    """
    try:
        config = DiarizationConfig(
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            full_tracks=full_tracks,
            concat_tracks=concat_tracks,
            export_json=export_json,
            export_rttm=export_rttm,
            export_csv=export_csv,
            min_segment_ms=min_seg_ms,
            merge_gap_ms=merge_gap_ms,
            min_speaker_total_ms=min_speaker_total_ms,
            keep_unknown=keep_unknown,
            device=device,
            random_seed=seed
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"Processing: {input_file}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Configuration: {config}")

    try:
        # Initialize pipeline
        pipeline = DiarizationPipeline(config)

        # Run diarization
        result = pipeline.process(input_file, output_path)

        # Display summary
        logger.info("=" * 60)
        logger.info("Processing completed successfully!")
        logger.info("=" * 60)
        logger.info(f"Duration: {result['duration_ms'] / 1000:.2f}s")
        logger.info(f"Sample rate: {result['sample_rate']} Hz")
        logger.info(f"Speakers detected: {len(result['speakers'])}")

        for speaker_id, stats in result.get('speaker_stats', {}).items():
            logger.info(f"  {speaker_id}: {stats['total_ms']/1000:.2f}s "
                       f"({stats['ratio']*100:.1f}%), "
                       f"{stats['num_segments']} segments")

        logger.info(f"Total segments: {len(result['segments'])}")
        if 'unknown_segments' in result and result['unknown_segments']:
            logger.info(f"Unknown segments: {len(result['unknown_segments'])}")
        if 'overlap_segments' in result and result['overlap_segments']:
            logger.info(f"Overlap segments: {len(result['overlap_segments'])}")

        logger.info("=" * 60)
        logger.info(f"Output files saved to: {output_dir}")

    except Exception as e:
        logger.error(f"Error during processing: {e}", exc_info=True)
        raise click.ClickException(str(e))


if __name__ == '__main__':
    main()
