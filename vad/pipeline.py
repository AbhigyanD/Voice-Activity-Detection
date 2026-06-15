"""End-to-end VAD pipeline: load → denoise → detect → segments.

The :class:`VADPipeline` is the single public entry-point for callers.
Everything is dependency-injected through :class:`VADConfig` so there is
no global state.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import yaml

from vad.denoiser import Denoiser, DenoiserConfig
from vad.features import FeatureConfig
from vad.utils import load_audio, segments_to_dict, total_speech_duration
from vad.vad_engine import VADEngine, VADEngineConfig

logger = logging.getLogger(__name__)

Segment = Tuple[float, float]


@dataclass
class VADConfig:
    """Top-level pipeline configuration.

    Can be instantiated directly or loaded from a YAML file via
    :meth:`VADConfig.from_yaml`.

    Attributes:
        sample_rate: Target sample rate; audio is resampled if necessary.
        denoiser: Configuration for the noise-suppression stage.
        vad_engine: Configuration for the VAD stage.
        feature: Feature extraction parameters (used by GMM backend).
    """

    sample_rate: int = 16_000
    denoiser: DenoiserConfig = field(default_factory=DenoiserConfig)
    vad_engine: VADEngineConfig = field(default_factory=VADEngineConfig)
    feature: FeatureConfig = field(default_factory=FeatureConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "VADConfig":
        """Load configuration from a YAML file.

        The YAML structure mirrors the attribute hierarchy:

        .. code-block:: yaml

            sample_rate: 16000
            denoiser:
              backend: noisereduce
              prop_decrease: 0.8
            vad_engine:
              engine: auto
              aggressiveness: 2

        Unknown keys are silently ignored.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            A populated :class:`VADConfig` instance.
        """
        with open(path) as fh:
            raw = yaml.safe_load(fh)

        cfg = cls(sample_rate=raw.get("audio", {}).get("sample_rate", 16_000))

        if "denoiser" in raw:
            d = raw["denoiser"]
            cfg.denoiser = DenoiserConfig(
                backend=d.get("backend", "noisereduce"),
                prop_decrease=d.get("prop_decrease", 0.8),
                stationary=d.get("stationary", False),
                log_snr=d.get("log_snr", True),
            )

        if "vad" in raw:
            v = raw["vad"]
            seg = raw.get("segmentation", {})
            cfg.vad_engine = VADEngineConfig(
                engine=v.get("engine", "auto"),
                aggressiveness=v.get("aggressiveness", 2),
                frame_duration_ms=raw.get("audio", {}).get("frame_duration_ms", 30),
                gmm_model_path=v.get("gmm_model_path", "models/gmm_vad.pkl"),
                min_speech_duration_ms=seg.get("min_speech_duration_ms", 250),
                min_silence_duration_ms=seg.get("min_silence_duration_ms", 300),
                padding_ms=seg.get("padding_ms", 50),
            )

        if "features" in raw:
            f = raw["features"]
            cfg.feature = FeatureConfig(
                sample_rate=cfg.sample_rate,
                n_mfcc=f.get("n_mfcc", 13),
                hop_length=f.get("hop_length", 160),
                win_length=f.get("win_length", 400),
                include_delta=f.get("include_delta", True),
                include_delta2=f.get("include_delta2", True),
                normalize=f.get("normalize", True),
            )

        return cfg


class VADPipeline:
    """Two-stage Voice Activity Detection pipeline.

    Stage 1 — Denoising: suppress background noise via noisereduce or
    spectral subtraction.

    Stage 2 — VAD: classify each audio frame as speech/silence using WebRTC
    VAD (primary) or a GMM (fallback), then merge adjacent frames into
    contiguous speech segments.

    Args:
        config: Pipeline configuration.  Defaults are applied if not provided.

    Example::

        pipeline = VADPipeline(VADConfig.from_yaml("config.yaml"))
        segments = pipeline.process("interview.wav")
        # → [(0.3, 2.1), (3.0, 5.7), ...]

    All public methods are thread-safe (no mutable instance state is mutated
    after ``__init__``).
    """

    def __init__(self, config: Optional[VADConfig] = None) -> None:
        self.config = config or VADConfig()
        self._denoiser = Denoiser(self.config.denoiser)
        self._engine = VADEngine(self.config.vad_engine)
        logger.info(
            "VADPipeline ready (denoiser=%s, engine=%s, sr=%d)",
            self.config.denoiser.backend,
            self.config.vad_engine.engine,
            self.config.sample_rate,
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def process(self, audio_path: str | Path) -> List[Segment]:
        """Load an audio file and return its speech segments.

        The full pipeline is timed; p95 latency can be aggregated across
        many calls by the evaluation script.

        Args:
            audio_path: Path to the input audio file.

        Returns:
            List of ``(start_sec, end_sec)`` speech segments.
        """
        t0 = time.perf_counter()
        audio, sr = load_audio(audio_path, target_sr=self.config.sample_rate)
        t_load = time.perf_counter()

        denoised = self._denoiser.denoise(audio, sr)
        t_denoise = time.perf_counter()

        segments = self._engine.detect(denoised, sr)
        t_vad = time.perf_counter()

        duration = len(audio) / sr
        wall_ms = (t_vad - t0) * 1_000
        rtf = (t_vad - t0) / max(duration, 1e-9)

        logger.info(
            "Processed '%s' | audio=%.2fs | load=%.0fms | denoise=%.0fms | "
            "vad=%.0fms | total=%.0fms | RTF=%.3f | segments=%d",
            Path(audio_path).name,
            duration,
            (t_load - t0) * 1_000,
            (t_denoise - t_load) * 1_000,
            (t_vad - t_denoise) * 1_000,
            wall_ms,
            rtf,
            len(segments),
        )
        return segments

    def process_array(self, audio: np.ndarray, sr: int) -> List[Segment]:
        """Run the pipeline on an in-memory audio array.

        Useful for streaming and unit tests where no file is involved.

        Args:
            audio: 1-D float32 audio signal at sample rate *sr*.
            sr: Sample rate in Hz.

        Returns:
            List of ``(start_sec, end_sec)`` speech segments.
        """
        t0 = time.perf_counter()

        if sr != self.config.sample_rate:
            from vad.utils import _resample
            audio = _resample(audio, sr, self.config.sample_rate)
            sr = self.config.sample_rate

        denoised = self._denoiser.denoise(audio, sr)
        segments = self._engine.detect(denoised, sr)

        logger.debug(
            "process_array: %.2f s audio → %d segments in %.0f ms",
            len(audio) / sr,
            len(segments),
            (time.perf_counter() - t0) * 1_000,
        )
        return segments

    def process_batch(self, audio_paths: List[str | Path]) -> List[List[Segment]]:
        """Run the pipeline on a list of audio files sequentially.

        Returns a list of segment lists in the same order as *audio_paths*.

        Args:
            audio_paths: Ordered list of audio file paths.

        Returns:
            List of per-file segment lists.
        """
        results = []
        latencies: List[float] = []
        for path in audio_paths:
            t0 = time.perf_counter()
            segs = self.process(path)
            latencies.append((time.perf_counter() - t0) * 1_000)
            results.append(segs)

        if latencies:
            p95 = float(np.percentile(latencies, 95))
            logger.info(
                "Batch of %d files — mean latency: %.0f ms, p95: %.0f ms",
                len(audio_paths),
                float(np.mean(latencies)),
                p95,
            )
        return results

    # ------------------------------------------------------------------
    # Convenience serialisation
    # ------------------------------------------------------------------

    @staticmethod
    def segments_to_json(segments: List[Segment]) -> List[dict]:
        """Convert segment tuples to a JSON-serialisable list of dicts."""
        return segments_to_dict(segments)

    @staticmethod
    def speech_ratio(segments: List[Segment], total_duration: float) -> float:
        """Return the fraction of *total_duration* classified as speech."""
        return total_speech_duration(segments) / max(total_duration, 1e-9)
