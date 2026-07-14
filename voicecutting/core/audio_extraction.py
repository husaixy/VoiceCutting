"""Audio extraction from video/audio files."""

import ffmpeg
import logging
from pathlib import Path
from typing import Tuple
import soundfile as sf
import numpy as np

logger = logging.getLogger(__name__)


class AudioExtractor:
    """Extract audio from video/audio files using ffmpeg."""

    def __init__(self, sample_rate: int = 16000):
        """
        Initialize audio extractor.

        Args:
            sample_rate: Target sample rate for extraction
        """
        self.sample_rate = sample_rate

    def extract(self, input_file: str, output_file: str = None) -> Tuple[np.ndarray, int]:
        """
        Extract audio from input file.

        Args:
            input_file: Path to input video/audio file
            output_file: Optional path to save extracted audio (WAV format)

        Returns:
            Tuple of (audio_array, sample_rate)
        """
        input_path = Path(input_file)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")

        logger.info(f"Extracting audio from: {input_file}")

        try:
            # Use ffmpeg to extract audio
            out, _ = (
                ffmpeg
                .input(str(input_path))
                .output('pipe:', format='s16le', acodec='pcm_s16le', ac=1, ar=str(self.sample_rate))
                .run(capture_stdout=True, capture_stderr=True, quiet=True)
            )

            # Raw PCM contains no container header, so every byte is audio data.
            audio = np.frombuffer(out, np.int16).astype(np.float32) / 32768.0

            logger.info(f"Audio extracted: {len(audio)/self.sample_rate:.2f}s @ {self.sample_rate}Hz")

            # Save to file if requested
            if output_file:
                output_path = Path(output_file)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(output_path, audio, self.sample_rate)
                logger.info(f"Audio saved to: {output_file}")

            return audio, self.sample_rate

        except ffmpeg.Error as e:
            error_msg = e.stderr.decode() if e.stderr else str(e)
            raise RuntimeError(f"FFmpeg error: {error_msg}")

    def get_duration(self, input_file: str) -> float:
        """
        Get duration of audio/video file in seconds.

        Args:
            input_file: Path to input file

        Returns:
            Duration in seconds
        """
        try:
            probe = ffmpeg.probe(input_file)
            duration = float(probe['format']['duration'])
            return duration
        except Exception as e:
            raise RuntimeError(f"Error getting duration: {e}")
