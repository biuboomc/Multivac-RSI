"""Built-in task-neutral observation media sniffer plugins."""
from __future__ import annotations


class OpusAudioSniffer:
    """Ogg-encapsulated Opus audio header sniffer (bounded prefix check)."""

    name = "audio_opus"
    modality = "audio"
    media_types = ("audio/opus",)
    extensions = {"audio/opus": (".opus",)}
    stream_only_media_types = frozenset()

    def sniff_bytes(self, data: bytes) -> dict | None:
        head = bytes(data[:256])
        if head[:4] == b"OggS" and b"OpusHead" in head:
            return {"media_type": "audio/opus"}
        return None


class QuickTimeVideoSniffer:
    """QuickTime (.mov) ISO base media ftyp header sniffer."""

    name = "video_quicktime"
    modality = "video"
    media_types = ("video/quicktime",)
    extensions = {"video/quicktime": (".mov",)}
    stream_only_media_types = frozenset()

    def sniff_bytes(self, data: bytes) -> dict | None:
        head = bytes(data[:256])
        if len(head) >= 12 and head[4:8] == b"ftyp" and head[8:12] == b"qt  ":
            return {"media_type": "video/quicktime"}
        return None
