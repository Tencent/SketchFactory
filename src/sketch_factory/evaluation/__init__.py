"""Sketch-to-HTML generation and visual-judge evaluation utilities."""

from .judge import (
    CATEGORIES,
    DIMENSIONS,
    JudgeClient,
    aggregate_scores,
    parse_scores,
)

__all__ = [
    "CATEGORIES",
    "DIMENSIONS",
    "JudgeClient",
    "aggregate_scores",
    "parse_scores",
]
