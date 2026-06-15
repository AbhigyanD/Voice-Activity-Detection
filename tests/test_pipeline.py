"""Unit tests for vad.pipeline and vad.features."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from vad.features import FeatureConfig, FrameFeatures, _per_utterance_normalize, extract_features
from vad.pipeline import VADConfig, VADPipeline


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------

class TestExtractFeatures:
    def test_output_shape(self, speech_audio, sr):
        cfg = FeatureConfig(sample_rate=sr, include_delta=False, include_delta2=False)
        feats = extract_features(speech_audio, sr, cfg)
        # n_mfcc=13 + rms(1) + zcr(1) = 15 features
        assert feats.matrix.shape[1] == 15
        assert feats.matrix.shape[0] > 0

    def test_output_shape_with_deltas(self, speech_audio, sr):
        cfg = FeatureConfig(sample_rate=sr, n_mfcc=13, include_delta=True, include_delta2=True)
        feats = extract_features(speech_audio, sr, cfg)
        # 13 mfcc + 13 delta + 13 delta2 + 1 rms + 1 zcr = 41
        assert feats.matrix.shape[1] == 41

    def test_times_length_matches_frames(self, speech_audio, sr):
        feats = extract_features(speech_audio, sr)
        assert len(feats.times) == feats.n_frames

    def test_times_monotonic_increasing(self, speech_audio, sr):
        feats = extract_features(speech_audio, sr)
        assert np.all(np.diff(feats.times) > 0)

    def test_normalize_zero_mean_unit_std(self, speech_audio, sr):
        cfg = FeatureConfig(sample_rate=sr, normalize=True)
        feats = extract_features(speech_audio, sr, cfg)
        col_means = feats.matrix.mean(axis=0)
        col_stds = feats.matrix.std(axis=0)
        # After z-score: mean ≈ 0, std ≈ 1 (allow numerical tolerance)
        assert np.allclose(col_means, 0.0, atol=1e-5)
        assert np.allclose(col_stds, 1.0, atol=0.1)

    def test_rejects_2d_audio(self, sr):
        bad = np.zeros((1000, 2), dtype=np.float32)
        with pytest.raises(ValueError, match="1-D"):
            extract_features(bad, sr)

    def test_rejects_empty_audio(self, sr):
        with pytest.raises(ValueError, match="empty"):
            extract_features(np.array([], dtype=np.float32), sr)


class TestPerUtteranceNormalize:
    def test_zero_std_column_not_nan(self):
        m = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        out = _per_utterance_normalize(m)
        assert not np.any(np.isnan(out))

    def test_output_shape_unchanged(self):
        m = np.random.randn(100, 15).astype(np.float32)
        out = _per_utterance_normalize(m)
        assert out.shape == m.shape


# ---------------------------------------------------------------------------
# pipeline
# ---------------------------------------------------------------------------

class TestVADConfig:
    def test_defaults_are_sane(self):
        cfg = VADConfig()
        assert cfg.sample_rate == 16_000
        assert cfg.denoiser.backend == "noisereduce"
        assert cfg.vad_engine.engine == "auto"

    def test_from_yaml(self, tmp_path):
        yaml_content = """\
audio:
  sample_rate: 16000
  frame_duration_ms: 30
denoiser:
  backend: spectral_subtraction
  prop_decrease: 0.7
vad:
  engine: webrtc
  aggressiveness: 3
segmentation:
  min_speech_duration_ms: 200
  min_silence_duration_ms: 250
  padding_ms: 30
"""
        cfg_file = tmp_path / "test_config.yaml"
        cfg_file.write_text(yaml_content)
        cfg = VADConfig.from_yaml(cfg_file)
        assert cfg.sample_rate == 16_000
        assert cfg.denoiser.backend == "spectral_subtraction"
        assert cfg.denoiser.prop_decrease == 0.7
        assert cfg.vad_engine.aggressiveness == 3
        assert cfg.vad_engine.min_speech_duration_ms == 200


class TestVADPipeline:
    def _make_pipeline_with_mock_engine(self) -> VADPipeline:
        cfg = VADConfig()
        cfg.denoiser.backend = "spectral_subtraction"
        pipeline = VADPipeline(cfg)
        # Replace engine with a mock that always returns a fixed segment list
        pipeline._engine = MagicMock()
        pipeline._engine.detect.return_value = [(0.3, 1.8)]
        return pipeline

    def test_process_array_returns_segments(self, speech_audio, sr):
        pipeline = self._make_pipeline_with_mock_engine()
        segs = pipeline.process_array(speech_audio, sr)
        assert isinstance(segs, list)
        assert len(segs) == 1
        assert segs[0] == (0.3, 1.8)

    def test_process_array_resamples_if_needed(self, speech_audio):
        pipeline = self._make_pipeline_with_mock_engine()
        # Pass 8 kHz audio; pipeline should resample to 16 kHz
        audio_8k = speech_audio[::2]  # crude downsample
        segs = pipeline.process_array(audio_8k, sr=8_000)
        assert isinstance(segs, list)

    def test_segments_to_json(self):
        segs = [(0.0, 1.5), (2.1, 3.3)]
        out = VADPipeline.segments_to_json(segs)
        assert len(out) == 2
        assert out[0]["start"] == 0.0
        assert out[1]["end"] == 3.3

    def test_speech_ratio(self):
        segs = [(0.0, 1.0), (2.0, 3.0)]
        ratio = VADPipeline.speech_ratio(segs, total_duration=10.0)
        assert abs(ratio - 0.2) < 1e-9

    def test_speech_ratio_empty(self):
        assert VADPipeline.speech_ratio([], total_duration=5.0) == 0.0

    def test_process_file_not_found(self):
        pipeline = self._make_pipeline_with_mock_engine()
        with pytest.raises(FileNotFoundError):
            pipeline.process("/nonexistent/path/audio.wav")
