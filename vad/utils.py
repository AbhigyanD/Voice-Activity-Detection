"""Audio I/O, resampling, and chunking utilities.

All public functions accept and return ``np.ndarray`` (float32, mono) so the
rest of the pipeline stays independent of file formats.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Generator, List, Tuple

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

# Supported audio file extensions (soundfile covers most of these natively).
SUPPORTED_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".aiff", ".aif"}


def load_audio(
    path: str | Path,
    target_sr: int = 16_000,
    mono: bool = True,
) -> Tuple[np.ndarray, int]:
    """Load an audio file and return a float32 mono array.

    Resampling is done with librosa when the file sample rate differs from
    *target_sr*.  Stereo tracks are averaged to mono when *mono* is True.

    Args:
        path: Path to the audio file.
        target_sr: Desired output sample rate in Hz.
        mono: If True, mix down to mono.

    Returns:
        Tuple of ``(audio, sample_rate)`` where *audio* is float32 and
        *sample_rate* equals *target_sr*.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file extension is not supported.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{path.suffix}'. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)

    if mono and audio.shape[1] > 1:
        audio = audio.mean(axis=1)
    else:
        audio = audio[:, 0] if audio.ndim > 1 else audio

    if sr != target_sr:
        audio = _resample(audio, sr, target_sr)
        logger.debug("Resampled %s: %d Hz → %d Hz", path.name, sr, target_sr)

    audio = audio.astype(np.float32)
    logger.debug("Loaded '%s': %.2f s @ %d Hz", path.name, len(audio) / target_sr, target_sr)
    return audio, target_sr


def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample *audio* using librosa (high-quality Resampy/Kaiser)."""
    import librosa  # lazy import to keep utils lightweight
    return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)


def save_audio(audio: np.ndarray, path: str | Path, sr: int = 16_000) -> None:
    """Write a float32 mono array to a WAV file.

    Args:
        audio: 1-D float32 audio signal.
        path: Output file path (parent dirs created automatically).
        sr: Sample rate in Hz.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio.astype(np.float32), sr)
    logger.debug("Saved audio to '%s' (%d samples @ %d Hz)", path, len(audio), sr)


def chunk_audio(
    audio: np.ndarray,
    sr: int,
    frame_duration_ms: int = 30,
) -> Generator[np.ndarray, None, None]:
    """Yield fixed-length, non-overlapping frames from *audio*.

    WebRTC VAD requires exact 10/20/30 ms frames at 8/16/32/48 kHz.
    Trailing audio shorter than one frame is discarded.

    Args:
        audio: 1-D float32 audio signal.
        sr: Sample rate in Hz.
        frame_duration_ms: Frame length in milliseconds (10 | 20 | 30).

    Yields:
        Float32 NumPy arrays of length ``sr * frame_duration_ms // 1000``.

    Raises:
        ValueError: If *frame_duration_ms* is not one of 10, 20, or 30.
    """
    if frame_duration_ms not in (10, 20, 30):
        raise ValueError(f"frame_duration_ms must be 10, 20 or 30; got {frame_duration_ms}")

    frame_length = int(sr * frame_duration_ms / 1000)
    n_frames = len(audio) // frame_length

    for i in range(n_frames):
        yield audio[i * frame_length : (i + 1) * frame_length]


def frames_to_pcm16(frames: List[np.ndarray]) -> List[bytes]:
    """Convert a list of float32 frames to 16-bit PCM bytes (for webrtcvad).

    Args:
        frames: List of 1-D float32 arrays.

    Returns:
        List of raw PCM byte strings (int16, little-endian).
    """
    return [
        (np.clip(f, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
        for f in frames
    ]


def merge_segments(
    frame_labels: List[bool],
    frame_duration_ms: int,
    min_speech_ms: int = 250,
    min_silence_ms: int = 300,
    padding_ms: int = 50,
) -> List[Tuple[float, float]]:
    """Convert per-frame binary labels to (start_sec, end_sec) speech segments.

    Implements hysteresis: short silences inside speech are filled in, and
    very short speech bursts are dropped.  A *padding_ms* buffer is added
    symmetrically around each final segment.

    Args:
        frame_labels: List of booleans, True = speech frame.
        frame_duration_ms: Duration of each frame in milliseconds.
        min_speech_ms: Minimum run of speech frames to keep (ms).
        min_silence_ms: Maximum silence gap to bridge (ms).
        padding_ms: Symmetric padding added to each accepted segment (ms).

    Returns:
        List of ``(start_sec, end_sec)`` tuples in ascending order.
    """
    if not frame_labels:
        return []

    dt = frame_duration_ms / 1000.0  # seconds per frame

    # --- Pass 1: merge short silence gaps inside speech -----------------
    min_sil_frames = max(1, min_silence_ms // frame_duration_ms)
    smoothed = _fill_gaps(frame_labels, min_sil_frames)

    # --- Pass 2: collect contiguous speech runs -------------------------
    min_speech_frames = max(1, min_speech_ms // frame_duration_ms)
    segments: List[Tuple[float, float]] = []
    pad = padding_ms / 1000.0

    i = 0
    n = len(smoothed)
    while i < n:
        if smoothed[i]:
            start = i
            while i < n and smoothed[i]:
                i += 1
            end = i
            if (end - start) >= min_speech_frames:
                seg_start = max(0.0, start * dt - pad)
                seg_end = min(n * dt, end * dt + pad)
                # Merge with previous segment if they overlap
                if segments and seg_start <= segments[-1][1]:
                    segments[-1] = (segments[-1][0], max(segments[-1][1], seg_end))
                else:
                    segments.append((seg_start, seg_end))
        else:
            i += 1

    return segments


def _fill_gaps(labels: List[bool], max_gap: int) -> List[bool]:
    """Fill silence gaps shorter than *max_gap* frames between speech runs."""
    result = list(labels)
    n = len(result)
    i = 0
    while i < n:
        if not result[i]:
            gap_start = i
            while i < n and not result[i]:
                i += 1
            gap_end = i
            gap_len = gap_end - gap_start
            if gap_len <= max_gap and gap_start > 0 and gap_end < n:
                for j in range(gap_start, gap_end):
                    result[j] = True
        else:
            i += 1
    return result


def total_speech_duration(segments: List[Tuple[float, float]]) -> float:
    """Return the sum of all segment durations in seconds."""
    return sum(end - start for start, end in segments)


def segments_to_dict(segments: List[Tuple[float, float]]) -> List[dict]:
    """Serialise speech segments to a JSON-friendly list of dicts."""
    return [
        {"start": round(s, 4), "end": round(e, 4), "duration": round(e - s, 4)}
        for s, e in segments
    ]
