"""Task-neutral built-in observation plugins for ``multivac_rsi``."""
from __future__ import annotations

from multivac_rsi_observation_builtin.deliveries import OpusAudioSniffer, QuickTimeVideoSniffer
from multivac_rsi_observation_builtin.sources import ArtifactFilesSource
from multivac_rsi_observation_builtin.transforms import TextExcerptTransform, VideoKeyframesTransform

__all__ = [
    "ArtifactFilesSource",
    "OpusAudioSniffer",
    "QuickTimeVideoSniffer",
    "TextExcerptTransform",
    "VideoKeyframesTransform",
]
