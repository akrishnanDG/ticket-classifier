"""Comparison engine for analyzing multiple classification runs."""

import json
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from pathlib import Path
from datetime import datetime
from enum import Enum

from loguru import logger

from ..agent.classifier import ClassificationResult, Theme


class TrendDirection(str, Enum):
    """Trend direction indicators."""
    INCREASING = "increasing"
    DECREASING = "decreasing"
    STABLE = "stable"
    NEW = "new"
    REMOVED = "removed"


@dataclass
class CategoryTrend:
    """Trend data for a single category across runs."""
    
    name: str
    volumes: List[Optional[int]]  # None if category didn't exist in that run
    percentages: List[Optional[float]]
    first_seen_index: int
    last_seen_index: int
    trend: TrendDirection
    change_percent: Optional[float]  # Overall change from first to last appearance
    avg_confidence: List[Optional[float]]  # Average confidence per run
    
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "volumes": self.volumes,
            "percentages": [round(p, 1) if p else None for p in self.percentages],
            "first_seen": self.first_seen_index,
            "last_seen": self.last_seen_index,
            "trend": self.trend.value,
            "change_percent": round(self.change_percent, 1) if self.change_percent else None,
            "avg_confidence": [round(c, 2) if c else None for c in self.avg_confidence],
        }


@dataclass
class ComparisonResult:
    """Complete comparison results across multiple runs."""
    
    run_files: List[str]
    run_timestamps: List[str]
    run_count: int
    category_trends: Dict[str, CategoryTrend]
    
    # Summary statistics
    total_tickets_per_run: List[int]
    total_categories_per_run: List[int]
    new_categories_discovered: List[str]  # Categories that appeared after first run
    removed_categories: List[str]  # Categories that disappeared
    
    # Computed at comparison time
    comparison_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> dict:
        return {
            "comparison": {
                "timestamp": self.comparison_timestamp,
                "runs": self.run_files,
                "run_timestamps": self.run_timestamps,
                "run_count": self.run_count,
            },
            "summary": {
                "total_tickets_per_run": self.total_tickets_per_run,
                "total_categories_per_run": self.total_categories_per_run,
                "new_categories_discovered": self.new_categories_discovered,
                "removed_categories": self.removed_categories,
            },
            "category_trends": {
                name: trend.to_dict() 
                for name, trend in self.category_trends.items()
            },
        }
    
    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


class ComparisonEngine:
    """Engine for comparing multiple classification runs."""
    
    # Thresholds for trend detection
    STABLE_THRESHOLD = 0.15  # ±15% change is considered stable
    SIGNIFICANT_CHANGE_THRESHOLD = 0.50  # 50%+ change is significant
    
    def __init__(self):
        self.results: List[ClassificationResult] = []
        self.file_paths: List[str] = []
    
    def load_results(self, file_paths: List[str]) -> None:
        """
        Load classification results from JSON files.
        
        Args:
            file_paths: List of paths to classification result JSON files
        """
        self.results = []
        self.file_paths = file_paths
        
        for path in file_paths:
            logger.debug(f"Loading results from {path}")
            result = ClassificationResult.from_json_file(path)
            self.results.append(result)
        
        logger.info(f"Loaded {len(self.results)} classification runs for comparison")
    
    def compare(self) -> ComparisonResult:
        """
        Compare all loaded classification results.
        
        Returns:
            ComparisonResult with trend analysis
        """
        if len(self.results) < 2:
            raise ValueError("Need at least 2 runs to compare")
        
        # Collect all unique category names across all runs
        all_categories = set()
        for result in self.results:
            for theme in result.themes:
                all_categories.add(theme.name)
        
        # Build trend data for each category
        category_trends = {}
        for cat_name in all_categories:
            trend = self._analyze_category_trend(cat_name)
            category_trends[cat_name] = trend
        
        # Identify new and removed categories
        first_run_cats = {t.name for t in self.results[0].themes}
        last_run_cats = {t.name for t in self.results[-1].themes}
        
        new_categories = []
        removed_categories = []
        
        for cat_name, trend in category_trends.items():
            if trend.first_seen_index > 0:
                new_categories.append(cat_name)
            if trend.last_seen_index < len(self.results) - 1:
                removed_categories.append(cat_name)
        
        return ComparisonResult(
            run_files=self.file_paths,
            run_timestamps=[r.timestamp for r in self.results],
            run_count=len(self.results),
            category_trends=category_trends,
            total_tickets_per_run=[r.total_tickets for r in self.results],
            total_categories_per_run=[len(r.themes) for r in self.results],
            new_categories_discovered=new_categories,
            removed_categories=removed_categories,
        )
    
    def _analyze_category_trend(self, category_name: str) -> CategoryTrend:
        """Analyze trend for a single category across runs."""
        volumes = []
        percentages = []
        avg_confidences = []
        first_seen = None
        last_seen = None
        
        for i, result in enumerate(self.results):
            # Find this category in the run
            theme = next((t for t in result.themes if t.name == category_name), None)
            
            if theme:
                volumes.append(theme.ticket_count)
                pct = (theme.ticket_count / result.total_tickets * 100) if result.total_tickets > 0 else 0
                percentages.append(pct)
                avg_confidences.append(theme.avg_confidence if theme.confidence_scores else None)
                
                if first_seen is None:
                    first_seen = i
                last_seen = i
            else:
                volumes.append(None)
                percentages.append(None)
                avg_confidences.append(None)
        
        # Determine trend direction
        trend = self._determine_trend(volumes, first_seen, last_seen)
        
        # Calculate overall change
        change_percent = None
        if first_seen is not None and last_seen is not None and first_seen != last_seen:
            first_vol = volumes[first_seen]
            last_vol = volumes[last_seen]
            if first_vol and first_vol > 0:
                change_percent = ((last_vol - first_vol) / first_vol) * 100
        
        return CategoryTrend(
            name=category_name,
            volumes=volumes,
            percentages=percentages,
            first_seen_index=first_seen if first_seen is not None else 0,
            last_seen_index=last_seen if last_seen is not None else len(self.results) - 1,
            trend=trend,
            change_percent=change_percent,
            avg_confidence=avg_confidences,
        )
    
    def _determine_trend(
        self, 
        volumes: List[Optional[int]], 
        first_seen: Optional[int],
        last_seen: Optional[int],
    ) -> TrendDirection:
        """Determine the trend direction from volume data."""
        # Filter out None values
        valid_volumes = [(i, v) for i, v in enumerate(volumes) if v is not None]
        
        if not valid_volumes:
            return TrendDirection.REMOVED
        
        if first_seen == len(volumes) - 1:
            # Only appears in last run
            return TrendDirection.NEW
        
        if last_seen is not None and last_seen < len(volumes) - 1:
            # Doesn't appear in recent runs
            return TrendDirection.REMOVED
        
        if len(valid_volumes) < 2:
            return TrendDirection.STABLE
        
        # Compare first and last valid values
        first_vol = valid_volumes[0][1]
        last_vol = valid_volumes[-1][1]
        
        if first_vol == 0:
            return TrendDirection.INCREASING if last_vol > 0 else TrendDirection.STABLE
        
        change_ratio = (last_vol - first_vol) / first_vol
        
        if change_ratio > self.STABLE_THRESHOLD:
            return TrendDirection.INCREASING
        elif change_ratio < -self.STABLE_THRESHOLD:
            return TrendDirection.DECREASING
        else:
            return TrendDirection.STABLE
    
    @staticmethod
    def merge_categories(results: List[ClassificationResult]) -> ClassificationResult:
        """
        Merge categories from multiple runs into a single consolidated result.
        
        Useful for creating a master category file from multiple runs.
        
        Args:
            results: List of classification results to merge
            
        Returns:
            Merged ClassificationResult with all unique categories
        """
        merged_themes: Dict[str, Theme] = {}
        
        for result in results:
            for theme in result.themes:
                if theme.name not in merged_themes:
                    # Create new merged theme (no ticket IDs, just category definition)
                    merged_themes[theme.name] = Theme(
                        name=theme.name,
                        description=theme.description,
                        ticket_ids=[],
                        ticket_count=0,
                        confidence_scores={},
                        is_new=False,
                        source="merged",
                    )
        
        return ClassificationResult(
            themes=list(merged_themes.values()),
            total_tickets=0,
            analysis_notes=f"Merged {len(merged_themes)} unique categories from {len(results)} runs",
            run_mode="merged",
            categories_predefined=len(merged_themes),
            categories_new=0,
        )

