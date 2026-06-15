"""Stage 2 — VAD Engine.

Two backends:

* **WebRTC** (primary) — thin wrapper around Google's ``webrtcvad`` C extension.
  Operates at 8 / 16 / 32 / 48 kHz; we always resample to 16 kHz first.
* **GMM** (fallback) — a pre-trained two-component GMM (sklearn) that classifies
  each feature frame as speech or non-speech.  Trained offline by
  ``train/train_gmm.py``.

Both backends return a list of boolean per-frame decisions.
``merge_segments()`` in ``utils.py`` converts those into ``(start, end)`` tuples.
"""

from __future__ import annotations

import logging
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Optional

import numpy as np

from vad.features import FeatureConfig, extract_features
from vad.utils import chunk_audio, frames_to_pcm16, merge_segments

logger = logging.getLogger(__name__)

VADBackend = Literal["webrtc", "gmm", "auto"]

# Sample rates supported by webrtcvad
_WEBRTC_VALID_SR = {8_000, 16_000, 32_000, 48_000}


@dataclass
class VADEngineConfig:
    """Configuration for the VAD engine."""

    engine: VADBackend = "auto"
    aggressiveness: int = 2                  # WebRTC aggressiveness 0–3
    frame_duration_ms: int = 30              # 10 | 20 | 30
    gmm_model_path: str = "models/gmm_vad.pkl"
    min_speech_duration_ms: int = 250
    min_silence_duration_ms: int = 300
    padding_ms: int = 50
    feature_config: FeatureConfig = field(default_factory=FeatureConfig)


class VADEngine:
    """VAD engine that wraps WebRTC VAD with a GMM fallback.

    Args:
        config: Engine configuration.

    Usage::

        engine = VADEngine(VADEngineConfig(aggressiveness=2))
        segments = engine.detect(audio, sr=16_000)
    """

    def __init__(self, config: VADEngineConfig | None = None) -> None:
        self.config = config or VADEngineConfig()
        self._webrtc_vad: Optional[object] = None
        self._gmm: Optional[object] = None
        self._gmm_loaded = False

        if self.config.engine in ("webrtc", "auto"):
            self._init_webrtc()
        if self.config.engine == "gmm":
            self._load_gmm()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def detect(self, audio: np.ndarray, sr: int) -> List[tuple[float, float]]:
        """Run VAD on *audio* and return speech segments.

        Args:
            audio: 1-D float32 audio signal at sample rate *sr*.
            sr: Sample rate in Hz.  Must be in {8000, 16000, 32000, 48000}.

        Returns:
            List of ``(start_sec, end_sec)`` speech segments.

        Raises:
            ValueError: If *sr* is not supported by WebRTC VAD.
        """
        self._validate_sr(sr)

        engine = self.config.engine
        if engine == "auto":
            engine = "webrtc" if self._webrtc_vad is not None else "gmm"

        if engine == "webrtc":
            frame_labels = self._webrtc_detect(audio, sr)
        else:
            frame_labels = self._gmm_detect(audio, sr)

        segments = merge_segments(
            frame_labels,
            frame_duration_ms=self.config.frame_duration_ms,
            min_speech_ms=self.config.min_speech_duration_ms,
            min_silence_ms=self.config.min_silence_duration_ms,
            padding_ms=self.config.padding_ms,
        )

        logger.info(
            "VAD [%s] detected %d speech segment(s) (total %.2f s)",
            engine,
            len(segments),
            sum(e - s for s, e in segments),
        )
        return segments

    def frame_probabilities(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Return per-frame speech probability using the GMM backend.

        Useful for plotting and threshold-sweeping in evaluation scripts.

        Args:
            audio: 1-D float32 audio signal.
            sr: Sample rate in Hz.

        Returns:
            1-D array of probabilities in [0, 1], length = number of frames.
        """
        self._load_gmm()
        feats = extract_features(audio, sr, self.config.feature_config)
        log_probs = self._gmm.predict_proba(feats.matrix)  # type: ignore[union-attr]
        speech_class = self._gmm_speech_class  # type: ignore[attr-defined]
        return log_probs[:, speech_class].astype(np.float32)

    # ------------------------------------------------------------------
    # WebRTC backend
    # ------------------------------------------------------------------

    def _init_webrtc(self) -> None:
        try:
            import webrtcvad
            vad = webrtcvad.Vad(self.config.aggressiveness)
            self._webrtc_vad = vad
            logger.debug("WebRTC VAD initialised (aggressiveness=%d)", self.config.aggressiveness)
        except ImportError:
            logger.warning(
                "webrtcvad not installed; falling back to GMM engine. "
                "Install with: pip install webrtcvad"
            )

    def _webrtc_detect(self, audio: np.ndarray, sr: int) -> List[bool]:
        """Classify each frame with the WebRTC VAD and return a bool list."""
        frames = list(chunk_audio(audio, sr, self.config.frame_duration_ms))
        pcm_frames = frames_to_pcm16(frames)
        labels: List[bool] = []
        for pcm in pcm_frames:
            try:
                is_speech = self._webrtc_vad.is_speech(pcm, sr)  # type: ignore[union-attr]
            except Exception as exc:
                logger.warning("WebRTC VAD frame error: %s — marking as silence", exc)
                is_speech = False
            labels.append(bool(is_speech))

        speech_ratio = sum(labels) / max(len(labels), 1)
        logger.debug("WebRTC frame labels: %d frames, %.1f%% speech", len(labels), speech_ratio * 100)
        return labels

    # ------------------------------------------------------------------
    # GMM backend
    # ------------------------------------------------------------------

    def _load_gmm(self) -> None:
        if self._gmm_loaded:
            return
        import joblib

        model_path = Path(self.config.gmm_model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"GMM model not found at '{model_path}'. "
                "Run 'python train/train_gmm.py' to train it first."
            )
        payload = joblib.load(model_path)
        self._gmm = payload["model"]
        self._gmm_speech_class = payload.get("speech_class", 1)
        self._gmm_threshold = payload.get("threshold", 0.5)
        self._gmm_loaded = True
        logger.info("GMM model loaded from '%s'", model_path)

    def _gmm_detect(self, audio: np.ndarray, sr: int) -> List[bool]:
        """Classify each MFCC frame with the GMM and return a bool list."""
        self._load_gmm()
        feats = extract_features(audio, sr, self.config.feature_config)
        proba = self._gmm.predict_proba(feats.matrix)  # type: ignore[union-attr]
        speech_proba = proba[:, self._gmm_speech_class]
        labels = (speech_proba >= self._gmm_threshold).tolist()

        speech_ratio = sum(labels) / max(len(labels), 1)
        logger.debug("GMM frame labels: %d frames, %.1f%% speech", len(labels), speech_ratio * 100)
        return [bool(x) for x in labels]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _validate_sr(self, sr: int) -> None:
        if self.config.engine in ("webrtc", "auto") and sr not in _WEBRTC_VALID_SR:
            raise ValueError(
                f"Sample rate {sr} Hz is not supported by WebRTC VAD. "
                f"Resample to one of {sorted(_WEBRTC_VALID_SR)} first."
            )
