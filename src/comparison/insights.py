"""Insight generation from comparison results."""

from dataclasses import dataclass
from typing import List, Optional
from enum import Enum

from .comparator import ComparisonResult, TrendDirection


class InsightType(str, Enum):
    """Types of insights generated."""
    ALERT = "alert"
    TREND = "trend"
    INFO = "info"
    SUCCESS = "success"


@dataclass
class Insight:
    """A single insight from comparison analysis."""
    
    type: InsightType
    category: Optional[str]
    message: str
    severity: int  # 1-5, 5 being most severe
    
    def to_dict(self) -> dict:
        return {
            "type": self.type.value,
            "category": self.category,
            "message": self.message,
            "severity": self.severity,
        }


class InsightGenerator:
    """Generate insights from comparison results."""
    
    # Thresholds
    SIGNIFICANT_INCREASE_THRESHOLD = 50  # 50% increase triggers alert
    SIGNIFICANT_DECREASE_THRESHOLD = 30  # 30% decrease triggers alert
    DOMINANT_CATEGORY_THRESHOLD = 40  # 40% of tickets in one category
    
    def generate(self, comparison: ComparisonResult) -> List[Insight]:
        """
        Generate insights from comparison results.
        
        Args:
            comparison: ComparisonResult to analyze
            
        Returns:
            List of Insight objects
        """
        insights = []
        
        # Check for significant volume increases (potential issues)
        insights.extend(self._check_volume_increases(comparison))
        
        # Check for significant decreases (potential improvements)
        insights.extend(self._check_volume_decreases(comparison))
        
        # Check for new emerging categories
        insights.extend(self._check_new_categories(comparison))
        
        # Check for removed categories
        insights.extend(self._check_removed_categories(comparison))
        
        # Check for dominant categories
        insights.extend(self._check_dominant_categories(comparison))
        
        # Check overall ticket volume trends
        insights.extend(self._check_overall_volume(comparison))
        
        # Add positive insights if things look good
        if not any(i.type == InsightType.ALERT for i in insights):
            insights.append(Insight(
                type=InsightType.SUCCESS,
                category=None,
                message="No significant issues detected in category distribution",
                severity=1,
            ))
        
        # Sort by severity (highest first)
        insights.sort(key=lambda x: x.severity, reverse=True)
        
        return insights
    
    def _check_volume_increases(self, comparison: ComparisonResult) -> List[Insight]:
        """Check for categories with significant volume increases."""
        insights = []
        
        for name, trend in comparison.category_trends.items():
            if trend.trend == TrendDirection.INCREASING and trend.change_percent:
                if trend.change_percent >= self.SIGNIFICANT_INCREASE_THRESHOLD:
                    severity = 5 if trend.change_percent >= 100 else 4
                    insights.append(Insight(
                        type=InsightType.ALERT,
                        category=name,
                        message=f"'{name}' increased {trend.change_percent:.0f}% over {comparison.run_count} runs - investigate root cause",
                        severity=severity,
                    ))
        
        return insights
    
    def _check_volume_decreases(self, comparison: ComparisonResult) -> List[Insight]:
        """Check for categories with significant volume decreases."""
        insights = []
        
        for name, trend in comparison.category_trends.items():
            if trend.trend == TrendDirection.DECREASING and trend.change_percent:
                if abs(trend.change_percent) >= self.SIGNIFICANT_DECREASE_THRESHOLD:
                    insights.append(Insight(
                        type=InsightType.SUCCESS,
                        category=name,
                        message=f"'{name}' decreased {abs(trend.change_percent):.0f}% - positive trend",
                        severity=2,
                    ))
        
        return insights
    
    def _check_new_categories(self, comparison: ComparisonResult) -> List[Insight]:
        """Check for newly emerging categories."""
        insights = []
        
        for cat_name in comparison.new_categories_discovered:
            trend = comparison.category_trends.get(cat_name)
            if trend:
                # Check if it's growing
                recent_volumes = [v for v in trend.volumes if v is not None]
                if len(recent_volumes) >= 2 and recent_volumes[-1] > recent_volumes[0]:
                    insights.append(Insight(
                        type=InsightType.TREND,
                        category=cat_name,
                        message=f"New category '{cat_name}' emerged and is growing - monitor closely",
                        severity=3,
                    ))
                else:
                    insights.append(Insight(
                        type=InsightType.INFO,
                        category=cat_name,
                        message=f"New category '{cat_name}' was discovered",
                        severity=2,
                    ))
        
        return insights
    
    def _check_removed_categories(self, comparison: ComparisonResult) -> List[Insight]:
        """Check for categories that have disappeared."""
        insights = []
        
        for cat_name in comparison.removed_categories:
            insights.append(Insight(
                type=InsightType.INFO,
                category=cat_name,
                message=f"Category '{cat_name}' no longer has tickets - may be resolved",
                severity=1,
            ))
        
        return insights
    
    def _check_dominant_categories(self, comparison: ComparisonResult) -> List[Insight]:
        """Check for categories that dominate ticket distribution."""
        insights = []
        
        # Check the latest run
        for name, trend in comparison.category_trends.items():
            if trend.percentages and trend.percentages[-1]:
                latest_pct = trend.percentages[-1]
                if latest_pct >= self.DOMINANT_CATEGORY_THRESHOLD:
                    insights.append(Insight(
                        type=InsightType.TREND,
                        category=name,
                        message=f"'{name}' contains {latest_pct:.0f}% of all tickets - consider subdividing",
                        severity=3,
                    ))
        
        return insights
    
    def _check_overall_volume(self, comparison: ComparisonResult) -> List[Insight]:
        """Check overall ticket volume trends."""
        insights = []
        
        volumes = comparison.total_tickets_per_run
        if len(volumes) >= 2:
            first = volumes[0]
            last = volumes[-1]
            
            if first > 0:
                change = ((last - first) / first) * 100
                
                if change >= 50:
                    insights.append(Insight(
                        type=InsightType.ALERT,
                        category=None,
                        message=f"Total ticket volume increased {change:.0f}% across runs",
                        severity=4,
                    ))
                elif change <= -30:
                    insights.append(Insight(
                        type=InsightType.SUCCESS,
                        category=None,
                        message=f"Total ticket volume decreased {abs(change):.0f}% - good progress",
                        severity=2,
                    ))
        
        return insights

