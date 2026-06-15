"""Voice Activity Detection pipeline: denoising + WebRTC/GMM-based VAD."""

from vad.pipeline import VADConfig, VADPipeline

__all__ = ["VADPipeline", "VADConfig"]
__version__ = "0.1.0"
