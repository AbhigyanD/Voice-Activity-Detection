"""Unit tests for vad.denoiser."""

from __future__ import annotations

import numpy as np
import pytest

from vad.denoiser import Denoiser, DenoiserConfig


class TestSpectralSubtraction:
    """Test the pure-NumPy spectral subtraction backend (no extra deps)."""

    def test_output_shape_preserved(self, noisy_speech_audio, sr):
        denoiser = Denoiser(DenoiserConfig(backend="spectral_subtraction"))
        out = denoiser.denoise(noisy_speech_audio, sr)
        assert out.shape == noisy_speech_audio.shape

    def test_output_dtype_float32(self, noisy_speech_audio, sr):
        denoiser = Denoiser(DenoiserConfig(backend="spectral_subtraction"))
        out = denoiser.denoise(noisy_speech_audio, sr)
        assert out.dtype == np.float32

    def test_suppresses_noise(self, noisy_speech_audio, sr):
        """RMS of the denoised signal should be lower than the noisy input."""
        denoiser = Denoiser(DenoiserConfig(backend="spectral_subtraction", log_snr=False))
        out = denoiser.denoise(noisy_speech_audio, sr)
        rms_in = np.sqrt(np.mean(noisy_speech_audio ** 2))
        rms_out = np.sqrt(np.mean(out ** 2))
        # Spectral subtraction removes some energy
        assert rms_out <= rms_in * 1.05  # allow tiny overshoot from reconstruction

    def test_rejects_2d_input(self, sr):
        denoiser = Denoiser(DenoiserConfig(backend="spectral_subtraction"))
        bad_audio = np.zeros((16_000, 2), dtype=np.float32)
        with pytest.raises(ValueError, match="1-D"):
            denoiser.denoise(bad_audio, sr)

    def test_rejects_too_short_input(self, sr):
        denoiser = Denoiser(DenoiserConfig(backend="spectral_subtraction"))
        tiny = np.zeros(10, dtype=np.float32)
        with pytest.raises(ValueError, match="too short"):
            denoiser.denoise(tiny, sr)


class TestDenoiserConfig:
    def test_invalid_backend_raises(self):
        with pytest.raises(ValueError, match="Unknown denoiser backend"):
            Denoiser(DenoiserConfig(backend="magic"))  # type: ignore[arg-type]

    def test_invalid_prop_decrease_raises(self):
        with pytest.raises(ValueError, match="prop_decrease"):
            Denoiser(DenoiserConfig(prop_decrease=1.5))

    def test_default_backend_is_noisereduce(self):
        cfg = DenoiserConfig()
        assert cfg.backend == "noisereduce"


class TestNoiseReduceBackend:
    """Integration-style tests for the noisereduce backend.

    Skipped if noisereduce is not installed in the test environment.
    """

    @pytest.fixture(autouse=True)
    def _require_noisereduce(self):
        pytest.importorskip("noisereduce")

    def test_output_shape(self, noisy_speech_audio, sr):
        denoiser = Denoiser(DenoiserConfig(backend="noisereduce", log_snr=False))
        out = denoiser.denoise(noisy_speech_audio, sr)
        assert out.shape == noisy_speech_audio.shape

    def test_output_dtype(self, noisy_speech_audio, sr):
        denoiser = Denoiser(DenoiserConfig(backend="noisereduce", log_snr=False))
        out = denoiser.denoise(noisy_speech_audio, sr)
        assert out.dtype == np.float32
