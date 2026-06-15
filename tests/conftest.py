"""Shared pytest fixtures: synthetic audio arrays, no disk I/O."""

from __future__ import annotations

import numpy as np
import pytest

SR = 16_000


def _sine(freq: float, duration: float, sr: int = SR, amplitude: float = 0.5) -> np.ndarray:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _white_noise(duration: float, sr: int = SR, amplitude: float = 0.02) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (amplitude * rng.standard_normal(int(sr * duration))).astype(np.float32)


@pytest.fixture()
def sr() -> int:
    return SR


@pytest.fixture()
def speech_audio() -> np.ndarray:
    """2-second 300 Hz sine tone simulating voiced speech."""
    return _sine(freq=300.0, duration=2.0)


@pytest.fixture()
def noise_audio() -> np.ndarray:
    """2-second low-amplitude white noise (silence/background)."""
    return _white_noise(duration=2.0)


@pytest.fixture()
def noisy_speech_audio() -> np.ndarray:
    """Speech-like tone mixed with white noise."""
    speech = _sine(freq=300.0, duration=2.0)
    noise = _white_noise(duration=2.0, amplitude=0.05)
    return (speech + noise).astype(np.float32)


@pytest.fixture()
def mixed_audio() -> np.ndarray:
    """1 s silence + 1 s speech + 0.5 s silence — useful for segment merging."""
    silence = _white_noise(duration=1.0, amplitude=0.005)
    speech = _sine(freq=440.0, duration=1.0)
    outro_silence = _white_noise(duration=0.5, amplitude=0.005)
    return np.concatenate([silence, speech, outro_silence]).astype(np.float32)
