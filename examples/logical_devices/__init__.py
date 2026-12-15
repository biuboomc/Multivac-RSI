"""Reference Logical Device plugin examples (camera sensor and standalone data source)."""
from .camera_device import SimulatedCameraDevice, SimulatedCameraProvider
from .datasource_device import CatalogDataSourceDevice, CatalogDataSourceProvider

__all__ = [
    "SimulatedCameraDevice",
    "SimulatedCameraProvider",
    "CatalogDataSourceDevice",
    "CatalogDataSourceProvider",
]
