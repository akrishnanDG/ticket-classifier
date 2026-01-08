"""Comparison module for analyzing classification results over time."""

from .comparator import ComparisonEngine, ComparisonResult, CategoryTrend
from .insights import InsightGenerator, Insight, InsightType

__all__ = [
    "ComparisonEngine",
    "ComparisonResult", 
    "CategoryTrend",
    "InsightGenerator",
    "Insight",
    "InsightType",
]

