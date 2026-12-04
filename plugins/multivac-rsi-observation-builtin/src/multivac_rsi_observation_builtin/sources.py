"""Built-in task-neutral observation source plugins."""
from __future__ import annotations


class ArtifactFilesSource:
    """Path-scoped workspace or artifact files across any observation modality."""

    origin = "artifact_files"
    modalities = ("text", "image", "audio", "video")
    requires_paths = True
