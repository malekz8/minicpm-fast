"""MiniCPM5-15B-A2.5B fast standalone MLX + Metal 4 inference engine."""
from __future__ import annotations

from .config import DSparkConfig, MiniCPM5MoEConfig

__all__ = ["MiniCPM5MoEConfig", "DSparkConfig"]
__version__ = "0.1.0"
