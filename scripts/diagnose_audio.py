"""Diagnostic script to analyze audio and diarization issues."""

import sys
import logging
from pathlib import Path
import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from voicecutting.core.audio_extraction import AudioExtractor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def analyze_audio(input_file: str):
    """Analyze audio file to diagnose diarization issues."""
    logger.info(f"Analyzing: {input_file}")

    # Extract audio
    extractor = AudioExtractor(sample_rate=16000)
    audio, sr = extractor.extract(input_file)

    # Basic stats
    duration_s = len(audio) / sr
    logger.info(f"Duration: {duration_s:.2f}s")
    logger.info(f"Sample rate: {sr} Hz")
    logger.info(f"Audio shape: {audio.shape}")
    logger.info(f"Audio dtype: {audio.dtype}")

    # Audio quality metrics
    rms = np.sqrt(np.mean(audio**2))
    peak = np.abs(audio).max()
    logger.info(f"RMS level: {rms:.4f}")
    logger.info(f"Peak level: {peak:.4f}")
    logger.info(f"Dynamic range: {20*np.log10(peak/rms) if rms > 0 else 0:.2f} dB")

    # Check for silence
    silence_threshold = 0.01
    silence_ratio = np.sum(np.abs(audio) < silence_threshold) / len(audio)
    logger.info(f"Silence ratio (< {silence_threshold}): {silence_ratio*100:.2f}%")

    # Segment analysis (divide into 10 chunks)
    chunk_size = len(audio) // 10
    logger.info("\nAudio segment analysis (10 chunks):")
    for i in range(10):
        start = i * chunk_size
        end = start + chunk_size if i < 9 else len(audio)
        chunk = audio[start:end]
        chunk_rms = np.sqrt(np.mean(chunk**2))
        logger.info(f"  Chunk {i+1:2d} ({start/sr:.1f}s - {end/sr:.1f}s): RMS={chunk_rms:.4f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python diagnose_audio.py <audio_file>")
        sys.exit(1)

    analyze_audio(sys.argv[1])
