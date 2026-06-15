"""CLI demo: run the full VAD pipeline on an audio file.

Usage
-----
::

    python demo.py --input audio.wav --output segments.json --aggressiveness 2

    # Use the spectral-subtraction denoiser and GMM VAD:
    python demo.py --input audio.wav --denoiser spectral_subtraction --engine gmm

    # Load config from YAML:
    python demo.py --input audio.wav --config config.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Voice Activity Detection demo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input", "-i", required=True, help="Path to input audio file")
    p.add_argument("--output", "-o", default=None, help="Path for JSON output (stdout if omitted)")
    p.add_argument(
        "--config", "-c", default=None,
        help="YAML config file (overrides individual flags)"
    )
    p.add_argument(
        "--aggressiveness", "-a", type=int, default=2, choices=[0, 1, 2, 3],
        help="WebRTC VAD aggressiveness level (0 = least aggressive, 3 = most)"
    )
    p.add_argument(
        "--denoiser", default="noisereduce",
        choices=["noisereduce", "spectral_subtraction"],
        help="Noise suppression backend"
    )
    p.add_argument(
        "--engine", default="auto",
        choices=["webrtc", "gmm", "auto"],
        help="VAD engine (auto = WebRTC with GMM fallback)"
    )
    p.add_argument(
        "--min-speech-ms", type=int, default=250,
        help="Minimum speech segment duration (ms)"
    )
    p.add_argument(
        "--min-silence-ms", type=int, default=300,
        help="Minimum silence gap to split segments (ms)"
    )
    p.add_argument(
        "--sample-rate", type=int, default=16_000,
        help="Target sample rate; audio is resampled if necessary"
    )
    p.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable DEBUG-level logging"
    )
    return p.parse_args()


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stderr,
    )


def build_config(args: argparse.Namespace):
    """Build a VADConfig from CLI arguments (or load from YAML)."""
    from vad.denoiser import DenoiserConfig
    from vad.features import FeatureConfig
    from vad.pipeline import VADConfig
    from vad.vad_engine import VADEngineConfig

    if args.config:
        return VADConfig.from_yaml(args.config)

    return VADConfig(
        sample_rate=args.sample_rate,
        denoiser=DenoiserConfig(backend=args.denoiser),
        vad_engine=VADEngineConfig(
            engine=args.engine,
            aggressiveness=args.aggressiveness,
            min_speech_duration_ms=args.min_speech_ms,
            min_silence_duration_ms=args.min_silence_ms,
        ),
        feature=FeatureConfig(sample_rate=args.sample_rate),
    )


def main() -> int:
    args = parse_args()
    setup_logging(args.verbose)
    logger = logging.getLogger("demo")

    audio_path = Path(args.input)
    if not audio_path.exists():
        logger.error("Input file not found: %s", audio_path)
        return 1

    config = build_config(args)

    from vad.pipeline import VADPipeline

    logger.info("Initialising VAD pipeline …")
    pipeline = VADPipeline(config)

    logger.info("Processing: %s", audio_path)
    t0 = time.perf_counter()
    segments = pipeline.process(str(audio_path))
    elapsed_ms = (time.perf_counter() - t0) * 1_000

    # Compute basic stats
    from vad.utils import load_audio, total_speech_duration

    audio, sr = load_audio(audio_path, target_sr=config.sample_rate)
    total_dur = len(audio) / sr
    speech_dur = total_speech_duration(segments)

    output_payload = {
        "input": str(audio_path.resolve()),
        "total_duration_sec": round(total_dur, 4),
        "speech_duration_sec": round(speech_dur, 4),
        "speech_ratio": round(speech_dur / max(total_dur, 1e-9), 4),
        "n_segments": len(segments),
        "latency_ms": round(elapsed_ms, 1),
        "config": {
            "denoiser": config.denoiser.backend,
            "engine": config.vad_engine.engine,
            "aggressiveness": config.vad_engine.aggressiveness,
            "sample_rate": config.sample_rate,
        },
        "segments": pipeline.segments_to_json(segments),
    }

    json_str = json.dumps(output_payload, indent=2)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json_str)
        logger.info("Segments written to: %s", out_path)
    else:
        print(json_str)

    # Summary to stderr
    print(
        f"\n{'─' * 50}\n"
        f"  File     : {audio_path.name}\n"
        f"  Duration : {total_dur:.2f} s\n"
        f"  Speech   : {speech_dur:.2f} s ({output_payload['speech_ratio'] * 100:.1f}%)\n"
        f"  Segments : {len(segments)}\n"
        f"  Latency  : {elapsed_ms:.0f} ms\n"
        f"{'─' * 50}",
        file=sys.stderr,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
