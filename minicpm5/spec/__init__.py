"""Speculative decoding (DSpark block-parallel drafter + exact / KKT KL-optimal walk)."""
from __future__ import annotations

from .dspark import DSparkDraftModel, DSparkStats, generate_dspark, load_dspark
from .kl_walk import kl_rows, target_opt, walk

__all__ = [
    "DSparkDraftModel",
    "DSparkStats",
    "generate_dspark",
    "load_dspark",
    "walk",
    "target_opt",
    "kl_rows",
]
