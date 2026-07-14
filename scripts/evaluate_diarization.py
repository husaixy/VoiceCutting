"""Summarize VoiceCutting JSON or RTTM output without claiming DER."""

import argparse
import json
from pathlib import Path


def load_segments(path: Path):
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return [
            (segment["start_ms"] / 1000, segment["end_ms"] / 1000, segment["speaker_id"])
            for segment in data.get("segments", [])
        ]
    if path.suffix.lower() == ".rttm":
        segments = []
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 8 and parts[0] == "SPEAKER":
                start = float(parts[3])
                segments.append((start, start + float(parts[4]), parts[7]))
        return segments
    raise ValueError("Expected a .json or .rttm file")


def summarize(segments):
    speakers = {}
    durations = []
    for start, end, speaker in segments:
        duration = max(0.0, end - start)
        durations.append(duration)
        item = speakers.setdefault(speaker, {"duration_sec": 0.0, "segments": 0})
        item["duration_sec"] += duration
        item["segments"] += 1
    return {
        "num_segments": len(segments),
        "num_speakers": len(speakers),
        "total_speech_sec": sum(durations),
        "average_segment_sec": sum(durations) / len(durations) if durations else 0.0,
        "speakers": speakers,
        "note": "This report contains descriptive statistics only; DER is not computed.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="VoiceCutting segments.json or RTTM file")
    args = parser.parse_args()
    print(json.dumps(summarize(load_segments(args.input)), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
