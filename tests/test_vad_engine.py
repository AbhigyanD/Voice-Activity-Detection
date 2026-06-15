"""Unit tests for vad.vad_engine and vad.utils (segmentation helpers)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from vad.utils import (
    _fill_gaps,
    chunk_audio,
    frames_to_pcm16,
    merge_segments,
    segments_to_dict,
    total_speech_duration,
)
from vad.vad_engine import VADEngine, VADEngineConfig


# ---------------------------------------------------------------------------
# utils — chunk_audio
# ---------------------------------------------------------------------------

class TestChunkAudio:
    def test_yields_correct_frame_size(self, speech_audio, sr):
        frames = list(chunk_audio(speech_audio, sr, frame_duration_ms=30))
        expected_len = int(sr * 30 / 1000)
        assert all(len(f) == expected_len for f in frames)

    def test_number_of_frames(self, speech_audio, sr):
        frame_len = int(sr * 30 / 1000)
        expected_n = len(speech_audio) // frame_len
        frames = list(chunk_audio(speech_audio, sr, frame_duration_ms=30))
        assert len(frames) == expected_n

    def test_invalid_frame_duration_raises(self, speech_audio, sr):
        with pytest.raises(ValueError, match="frame_duration_ms"):
            list(chunk_audio(speech_audio, sr, frame_duration_ms=15))


# ---------------------------------------------------------------------------
# utils — frames_to_pcm16
# ---------------------------------------------------------------------------

class TestFramesToPcm16:
    def test_output_is_bytes(self, speech_audio, sr):
        frames = list(chunk_audio(speech_audio, sr, 30))
        pcm = frames_to_pcm16(frames)
        assert all(isinstance(b, bytes) for b in pcm)

    def test_length_matches_int16(self, speech_audio, sr):
        frames = list(chunk_audio(speech_audio, sr, 30))
        pcm = frames_to_pcm16(frames)
        frame_len = len(frames[0])
        assert all(len(b) == frame_len * 2 for b in pcm)  # int16 = 2 bytes


# ---------------------------------------------------------------------------
# utils — merge_segments + fill_gaps
# ---------------------------------------------------------------------------

class TestFillGaps:
    def test_fills_short_gap(self):
        labels = [True, True, False, False, True, True]
        result = _fill_gaps(labels, max_gap=2)
        assert all(result)

    def test_does_not_fill_long_gap(self):
        labels = [True, True, False, False, False, True, True]
        result = _fill_gaps(labels, max_gap=2)
        assert result[2] is False  # gap is 3 frames, exceeds max_gap=2

    def test_does_not_fill_leading_silence(self):
        labels = [False, False, True, True, False, False, True]
        result = _fill_gaps(labels, max_gap=3)
        assert result[0] is False
        assert result[1] is False


class TestMergeSegments:
    def test_empty_labels_returns_empty(self):
        assert merge_segments([], frame_duration_ms=30) == []

    def test_all_silence_returns_empty(self):
        labels = [False] * 50
        segs = merge_segments(labels, 30, min_speech_ms=0)
        assert segs == []

    def test_single_speech_run(self):
        labels = [False] * 5 + [True] * 15 + [False] * 5
        segs = merge_segments(labels, 30, min_speech_ms=0, min_silence_ms=0, padding_ms=0)
        assert len(segs) == 1
        start, end = segs[0]
        assert start >= 0.0
        assert end > start

    def test_min_speech_filter(self):
        # 3 frames of speech @ 30 ms = 90 ms < 250 ms threshold → filtered
        labels = [False] * 5 + [True] * 3 + [False] * 5
        segs = merge_segments(labels, 30, min_speech_ms=250, min_silence_ms=0, padding_ms=0)
        assert segs == []

    def test_padding_applied(self):
        labels = [False] * 10 + [True] * 20 + [False] * 10
        segs_no_pad = merge_segments(labels, 30, min_speech_ms=0, min_silence_ms=0, padding_ms=0)
        segs_pad = merge_segments(labels, 30, min_speech_ms=0, min_silence_ms=0, padding_ms=50)
        assert segs_pad[0][0] <= segs_no_pad[0][0]
        assert segs_pad[0][1] >= segs_no_pad[0][1]

    def test_output_sorted_ascending(self):
        labels = [False, True, True, False, False, True, True, False]
        segs = merge_segments(labels, 30, min_speech_ms=0, min_silence_ms=0, padding_ms=0)
        starts = [s for s, _ in segs]
        assert starts == sorted(starts)


class TestTotalSpeechDuration:
    def test_sum_correct(self):
        segs = [(0.0, 1.5), (2.0, 3.0), (4.5, 5.0)]
        assert abs(total_speech_duration(segs) - 3.0) < 1e-9

    def test_empty(self):
        assert total_speech_duration([]) == 0.0


class TestSegmentsToDict:
    def test_structure(self):
        segs = [(0.0, 1.234)]
        out = segments_to_dict(segs)
        assert out[0]["start"] == 0.0
        assert out[0]["end"] == 1.234
        assert abs(out[0]["duration"] - 1.234) < 1e-3


# ---------------------------------------------------------------------------
# vad_engine — WebRTC VAD (mocked)
# ---------------------------------------------------------------------------

class TestWebRTCVADEngine:
    """Tests that exercise VADEngine without requiring webrtcvad at import time."""

    def _make_engine(self, aggressiveness: int = 2) -> VADEngine:
        cfg = VADEngineConfig(engine="webrtc", aggressiveness=aggressiveness)
        engine = VADEngine.__new__(VADEngine)
        engine.config = cfg
        engine._gmm = None
        engine._gmm_loaded = False
        return engine

    def test_webrtc_detect_returns_segments(self, speech_audio, sr):
        engine = self._make_engine()
        mock_vad = MagicMock()
        mock_vad.is_speech.return_value = True
        engine._webrtc_vad = mock_vad

        segments = engine._webrtc_detect(speech_audio, sr)
        assert isinstance(segments, list)
        assert all(isinstance(x, bool) for x in segments)

    def test_detect_validates_sample_rate(self, speech_audio):
        cfg = VADEngineConfig(engine="webrtc")
        engine = VADEngine.__new__(VADEngine)
        engine.config = cfg
        engine._webrtc_vad = MagicMock()
        engine._gmm = None
        engine._gmm_loaded = False

        with pytest.raises(ValueError, match="Sample rate"):
            engine.detect(speech_audio, sr=22_050)  # not a valid WebRTC SR

    def test_detect_returns_list_of_tuples(self, speech_audio, sr):
        engine = self._make_engine()
        mock_vad = MagicMock()
        mock_vad.is_speech.return_value = True
        engine._webrtc_vad = mock_vad

        with patch.object(engine, "_webrtc_detect", return_value=[True] * 30):
            segs = engine.detect(speech_audio, sr)
        assert isinstance(segs, list)
        for seg in segs:
            assert len(seg) == 2
            assert seg[0] < seg[1]
