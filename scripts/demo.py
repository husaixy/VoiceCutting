"""Quick demo script to test VoiceCutting on a sample file."""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from voicecutting.config import DiarizationConfig
from voicecutting.pipeline import DiarizationPipeline


def run_demo(input_file: str, output_dir: str):
    """
    Run a simple demo of VoiceCutting.

    Args:
        input_file: Path to input audio/video file
        output_dir: Output directory
    """
    print("=" * 60)
    print("VoiceCutting Demo")
    print("=" * 60)
    print()

    # Create configuration
    config = DiarizationConfig(
        full_tracks=True,
        export_json=True,
        export_csv=True,
        device='cpu'  # Change to 'cuda' if GPU available
    )

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Initialize pipeline
    print("Initializing pipeline...")
    pipeline = DiarizationPipeline(config)

    # Run processing
    print(f"Processing: {input_file}")
    print()

    try:
        result = pipeline.process(input_file, output_path)

        # Display results
        print()
        print("=" * 60)
        print("Results Summary")
        print("=" * 60)
        print(f"Duration: {result['duration_ms']/1000:.2f}s")
        print(f"Speakers: {len(result['speakers'])}")
        print()

        for speaker_id in result['speakers']:
            stats = result['speaker_stats'][speaker_id]
            print(f"{speaker_id}:")
            print(f"  Duration: {stats['total_ms']/1000:.2f}s ({stats['ratio']*100:.1f}%)")
            print(f"  Segments: {stats['num_segments']}")
            print(f"  Avg segment: {stats['avg_segment_ms']/1000:.2f}s")

        print()
        print("Output files:")
        print(f"  Directory: {output_dir}")
        track_count = sum(len(group) for group in result["audio_files"].values())
        print(f"  Audio tracks: {track_count} files")
        print("  Annotations: segments.json, segments.csv")
        print()
        print("Success! Import speaker_*_full.wav into your video editor.")

    except Exception as e:
        print(f"Error: {e}")
        raise


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="VoiceCutting Demo")
    parser.add_argument('input', help='Input audio/video file')
    parser.add_argument('--out', default='demo_output', help='Output directory')

    args = parser.parse_args()

    run_demo(args.input, args.out)
