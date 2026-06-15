"""Stage 1 — Noise suppression.

Two backends are supported:
* **noisereduce** (default) — uses a stationary/non-stationary noise estimate
  and spectral gating via the ``noisereduce`` library.
* **spectral_subtraction** — a pure-NumPy implementation for CPU-constrained
  or offline environments; no extra dependency beyond NumPy/SciPy.

Both expose the same ``denoise(audio, sr)`` interface and log the SNR change.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.signal as ss

logger = logging.getLogger(__name__)

DenoiserBackend = Literal["noisereduce", "spectral_subtraction"]


@dataclass
class DenoiserConfig:
    """Configuration for the denoiser stage."""

    backend: DenoiserBackend = "noisereduce"
    prop_decrease: float = 0.8          # noisereduce: fraction of noise removed
    stationary: bool = False            # noisereduce: stationary noise assumption
    n_std_thresh_stationary: float = 1.5
    # Spectral subtraction knobs
    ss_alpha: float = 2.0               # over-subtraction factor
    ss_beta: float = 0.002              # spectral floor (prevents musical noise)
    ss_noise_frames: int = 6            # number of initial frames used as noise ref
    log_snr: bool = True


class Denoiser:
    """Noise suppressor wrapping noisereduce or a NumPy spectral-subtraction fallback.

    Args:
        config: Denoiser configuration; uses sensible defaults if not provided.

    Example::

        denoiser = Denoiser()
        clean = denoiser.denoise(noisy_audio, sr=16_000)
    """

    def __init__(self, config: DenoiserConfig | None = None) -> None:
        self.config = config or DenoiserConfig()
        self._validate_config()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def denoise(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Remove background noise from a mono audio signal.

        Args:
            audio: 1-D float32 audio array at sample rate *sr*.
            sr: Sample rate in Hz.

        Returns:
            Denoised audio array of the same shape and dtype as *audio*.

        Raises:
            ValueError: If *audio* is not 1-D or is shorter than one analysis frame.
        """
        self._check_input(audio)

        snr_before = _estimate_snr(audio)

        if self.config.backend == "noisereduce":
            cleaned = self._noisereduce_denoise(audio, sr)
        else:
            cleaned = self._spectral_subtraction(audio, sr)

        snr_after = _estimate_snr(cleaned)

        if self.config.log_snr:
            logger.info(
                "Denoising [%s] — SNR before: %.1f dB, after: %.1f dB (Δ %.1f dB)",
                self.config.backend,
                snr_before,
                snr_after,
                snr_after - snr_before,
            )

        return cleaned.astype(audio.dtype)

    # ------------------------------------------------------------------
    # Backend implementations
    # ------------------------------------------------------------------

    def _noisereduce_denoise(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Denoise using the noisereduce spectral-gating library."""
        try:
            import noisereduce as nr
        except ImportError as exc:
            raise ImportError(
                "noisereduce is required for the 'noisereduce' backend. "
                "Install it with: pip install noisereduce"
            ) from exc

        return nr.reduce_noise(
            y=audio,
            sr=sr,
            prop_decrease=self.config.prop_decrease,
            stationary=self.config.stationary,
            n_std_thresh_stationary=self.config.n_std_thresh_stationary,
        )

    def _spectral_subtraction(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Classic magnitude-spectrum subtraction (Boll, 1979).

        Uses the first ``ss_noise_frames`` STFT frames as the noise reference.
        Applies over-subtraction factor ``alpha`` and spectral floor ``beta``
        to suppress musical-noise artefacts.
        """
        alpha = self.config.ss_alpha
        beta = self.config.ss_beta
        n_noise_frames = self.config.ss_noise_frames

        n_fft = 512
        hop = n_fft // 4
        window = ss.get_window("hann", n_fft)

        # STFT (one-sided)
        _, _, stft = ss.stft(audio, fs=sr, window=window, nperseg=n_fft, noverlap=n_fft - hop)
        magnitude = np.abs(stft)
        phase = np.angle(stft)

        # Noise estimate: mean magnitude of the first N frames
        noise_est = magnitude[:, :n_noise_frames].mean(axis=1, keepdims=True)

        # Spectral subtraction with floor
        cleaned_mag = magnitude - alpha * noise_est
        cleaned_mag = np.maximum(cleaned_mag, beta * magnitude)

        # Reconstruct with original phase
        cleaned_stft = cleaned_mag * np.exp(1j * phase)
        _, cleaned = ss.istft(cleaned_stft, fs=sr, window=window, nperseg=n_fft, noverlap=n_fft - hop)

        # Match original length (ISTFT may be off by a few samples)
        n = len(audio)
        if len(cleaned) >= n:
            return cleaned[:n]
        return np.pad(cleaned, (0, n - len(cleaned)))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _validate_config(self) -> None:
        if self.config.backend not in ("noisereduce", "spectral_subtraction"):
            raise ValueError(
                f"Unknown denoiser backend: '{self.config.backend}'. "
                "Choose 'noisereduce' or 'spectral_subtraction'."
            )
        if not 0.0 <= self.config.prop_decrease <= 1.0:
            raise ValueError("prop_decrease must be in [0, 1]")

    @staticmethod
    def _check_input(audio: np.ndarray) -> None:
        if audio.ndim != 1:
            raise ValueError(f"audio must be 1-D, got shape {audio.shape}")
        if audio.size < 128:
            raise ValueError("audio is too short to denoise (< 128 samples)")


def _estimate_snr(audio: np.ndarray) -> float:
    """Quick heuristic SNR: ratio of RMS of the top quartile vs bottom quartile frames.

    Frames are non-overlapping 20 ms windows.  Top quartile ≈ signal;
    bottom quartile ≈ noise floor.  Returns dB.
    """
    frame_size = max(1, len(audio) // 50)
    frames = np.array_split(audio, max(1, len(audio) // frame_size))
    energies = np.array([np.sqrt(np.mean(f ** 2) + 1e-12) for f in frames])
    energies.sort()
    n = max(1, len(energies) // 4)
    signal_rms = energies[-n:].mean()
    noise_rms = energies[:n].mean() + 1e-12
    return float(20.0 * np.log10(signal_rms / noise_rms))
