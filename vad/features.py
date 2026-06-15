"""Frame-level acoustic feature extraction for VAD.

Extracts MFCC (+ delta/delta-delta), RMS energy, and ZCR from raw audio,
normalises per utterance, and returns a 2-D feature matrix ready for the GMM.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import librosa
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class FeatureConfig:
    """Parameters for feature extraction."""

    sample_rate: int = 16_000
    n_mfcc: int = 13
    n_fft: int = 512
    hop_length: int = 160      # 10 ms at 16 kHz
    win_length: int = 400      # 25 ms window
    include_delta: bool = True
    include_delta2: bool = True
    normalize: bool = True     # Per-utterance z-score normalisation
    fmin: float = 80.0
    fmax: float = 7_600.0


@dataclass
class FrameFeatures:
    """Container returned by :func:`extract_features`."""

    matrix: np.ndarray          # shape (n_frames, n_features)
    times: np.ndarray           # centre time of each frame in seconds
    feature_names: list[str] = field(default_factory=list)

    @property
    def n_frames(self) -> int:
        return self.matrix.shape[0]

    @property
    def n_features(self) -> int:
        return self.matrix.shape[1]


def extract_features(
    audio: np.ndarray,
    sr: int,
    config: Optional[FeatureConfig] = None,
) -> FrameFeatures:
    """Extract MFCC, energy, and ZCR features from a mono audio array.

    Args:
        audio: 1-D float32 audio signal, already at target sample rate.
        sr: Sample rate of *audio*.
        config: Feature extraction parameters; defaults applied if None.

    Returns:
        :class:`FrameFeatures` with ``matrix`` of shape ``(n_frames, n_features)``.

    Raises:
        ValueError: If *audio* is not 1-D or is empty.
    """
    if config is None:
        config = FeatureConfig(sample_rate=sr)

    if audio.ndim != 1:
        raise ValueError(f"audio must be 1-D, got shape {audio.shape}")
    if audio.size == 0:
        raise ValueError("audio array is empty")

    audio = audio.astype(np.float32)

    # --- MFCC -----------------------------------------------------------
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=config.n_mfcc,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
        fmin=config.fmin,
        fmax=config.fmax,
    )  # (n_mfcc, n_frames)

    feature_blocks: list[np.ndarray] = [mfcc]
    feature_names: list[str] = [f"mfcc_{i}" for i in range(config.n_mfcc)]

    if config.include_delta:
        delta = librosa.feature.delta(mfcc, order=1)
        feature_blocks.append(delta)
        feature_names += [f"dmfcc_{i}" for i in range(config.n_mfcc)]

    if config.include_delta2:
        delta2 = librosa.feature.delta(mfcc, order=2)
        feature_blocks.append(delta2)
        feature_names += [f"d2mfcc_{i}" for i in range(config.n_mfcc)]

    # --- RMS energy -----------------------------------------------------
    rms = librosa.feature.rms(
        y=audio,
        frame_length=config.win_length,
        hop_length=config.hop_length,
    )  # (1, n_frames)
    feature_blocks.append(rms)
    feature_names.append("rms_energy")

    # --- Zero-crossing rate ---------------------------------------------
    zcr = librosa.feature.zero_crossing_rate(
        y=audio,
        frame_length=config.win_length,
        hop_length=config.hop_length,
    )  # (1, n_frames)
    feature_blocks.append(zcr)
    feature_names.append("zcr")

    # --- Assemble -------------------------------------------------------
    # Stack → (n_features, n_frames), then transpose → (n_frames, n_features)
    matrix = np.vstack(feature_blocks).T  # (n_frames, n_features)
    n_frames = matrix.shape[0]

    times = librosa.frames_to_time(
        np.arange(n_frames),
        sr=sr,
        hop_length=config.hop_length,
    )

    if config.normalize:
        matrix = _per_utterance_normalize(matrix)

    logger.debug(
        "Extracted %d frames × %d features (sr=%d, hop=%d ms)",
        n_frames,
        matrix.shape[1],
        sr,
        int(config.hop_length / sr * 1000),
    )
    return FrameFeatures(matrix=matrix, times=times, feature_names=feature_names)


def _per_utterance_normalize(matrix: np.ndarray) -> np.ndarray:
    """Z-score normalise each feature column across all frames.

    Columns with zero std are left as-is (avoids NaN propagation).
    """
    mean = matrix.mean(axis=0, keepdims=True)
    std = matrix.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (matrix - mean) / std


def compute_snr(clean: np.ndarray, noisy: np.ndarray) -> float:
    """Estimate signal-to-noise ratio improvement (dB) between two signals.

    Args:
        clean: Signal after denoising.
        noisy: Signal before denoising.

    Returns:
        SNR in dB (higher is better).
    """
    noise = noisy - clean
    signal_power = np.mean(clean ** 2)
    noise_power = np.mean(noise ** 2) + 1e-12
    return float(10.0 * np.log10(signal_power / noise_power))
