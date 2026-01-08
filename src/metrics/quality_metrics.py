"""Quality metrics for evaluating ticket classification results."""

import math
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from enum import Enum


class QualityLevel(str, Enum):
    """Quality level indicators."""
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"


@dataclass
class ClassificationQualityReport:
    """Comprehensive quality report for classification results."""
    
    # Core metrics
    coverage_score: float  # % of tickets assigned (should be 100%)
    balance_score: float  # How evenly distributed (0-1, higher is better)
    granularity_score: float  # Theme count appropriateness (0-1)
    consistency_score: float  # No duplicates across themes (0-1)
    
    # Derived metrics
    overall_score: float  # Weighted average of all scores
    quality_level: QualityLevel
    
    # Detailed statistics
    total_tickets: int
    total_themes: int
    tickets_assigned: int
    duplicate_assignments: int
    unassigned_tickets: List[str]
    
    # Theme distribution stats
    avg_theme_size: float
    min_theme_size: int
    max_theme_size: int
    theme_size_std: float
    singleton_themes: int  # Themes with only 1 ticket
    dominant_theme_ratio: float  # Largest theme's share
    
    # Recommendations
    recommendations: List[str] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        return {
            "scores": {
                "overall": round(self.overall_score, 3),
                "coverage": round(self.coverage_score, 3),
                "balance": round(self.balance_score, 3),
                "granularity": round(self.granularity_score, 3),
                "consistency": round(self.consistency_score, 3),
            },
            "quality_level": self.quality_level.value,
            "statistics": {
                "total_tickets": self.total_tickets,
                "total_themes": self.total_themes,
                "tickets_assigned": self.tickets_assigned,
                "duplicate_assignments": self.duplicate_assignments,
                "avg_theme_size": round(self.avg_theme_size, 2),
                "min_theme_size": self.min_theme_size,
                "max_theme_size": self.max_theme_size,
                "theme_size_std": round(self.theme_size_std, 2),
                "singleton_themes": self.singleton_themes,
                "dominant_theme_ratio": round(self.dominant_theme_ratio, 3),
            },
            "issues": {
                "unassigned_tickets": self.unassigned_tickets,
                "has_duplicates": self.duplicate_assignments > 0,
            },
            "recommendations": self.recommendations,
        }


class QualityMetrics:
    """
    Calculate quality metrics for ticket classification results.
    
    Metrics evaluate:
    1. Coverage: Are all tickets assigned?
    2. Granularity: Is the number of themes appropriate?
    3. Consistency: No duplicate assignments?
    
    Note: Balance is tracked but NOT used in scoring, as real-world tickets
    naturally cluster around specific issues (e.g., a major bug could cause
    80% of tickets to be in one category - this is valid, not a quality issue).
    """
    
    # Ideal theme count range based on dataset size
    MIN_THEMES_RATIO = 0.1  # At least 10% of tickets as themes (min 3)
    MAX_THEMES_RATIO = 0.4  # At most 40% of tickets as themes (max 20)
    
    def __init__(self, input_ticket_ids: Optional[List[str]] = None):
        """
        Initialize metrics calculator.
        
        Args:
            input_ticket_ids: Original list of ticket IDs for coverage check
        """
        self.input_ticket_ids = set(input_ticket_ids) if input_ticket_ids else None
    
    def calculate(
        self,
        themes: List[Dict],
        total_input_tickets: int,
    ) -> ClassificationQualityReport:
        """
        Calculate comprehensive quality metrics.
        
        Args:
            themes: List of theme dictionaries with 'ticket_ids' and 'name'
            total_input_tickets: Total number of input tickets
            
        Returns:
            ClassificationQualityReport with all metrics
        """
        # Extract all assigned ticket IDs
        all_assigned = []
        theme_sizes = []
        
        for theme in themes:
            ticket_ids = theme.get("ticket_ids", [])
            all_assigned.extend(ticket_ids)
            theme_sizes.append(len(ticket_ids))
        
        # Calculate basic stats
        unique_assigned = set(all_assigned)
        total_themes = len(themes)
        tickets_assigned = len(unique_assigned)
        duplicate_count = len(all_assigned) - len(unique_assigned)
        
        # Find unassigned tickets
        unassigned = []
        if self.input_ticket_ids:
            unassigned = list(self.input_ticket_ids - unique_assigned)
        
        # Calculate scores
        coverage = self._calculate_coverage(tickets_assigned, total_input_tickets)
        balance = self._calculate_balance(theme_sizes, total_input_tickets)
        granularity = self._calculate_granularity(total_themes, total_input_tickets)
        consistency = self._calculate_consistency(duplicate_count, len(all_assigned))
        
        # Theme size statistics
        avg_size = sum(theme_sizes) / len(theme_sizes) if theme_sizes else 0
        min_size = min(theme_sizes) if theme_sizes else 0
        max_size = max(theme_sizes) if theme_sizes else 0
        size_std = self._std_dev(theme_sizes)
        singletons = sum(1 for s in theme_sizes if s == 1)
        dominant_ratio = max_size / total_input_tickets if total_input_tickets > 0 else 0
        
        # Calculate overall score (weighted average)
        # Note: Balance is NOT included - real tickets naturally cluster
        overall = (
            coverage * 0.45 +      # Coverage is critical - all tickets assigned
            granularity * 0.30 +   # Right number of themes (not too many/few)
            consistency * 0.25     # No duplicate assignments
        )
        
        # Determine quality level
        quality_level = self._determine_quality_level(overall)
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            coverage, balance, granularity, consistency,
            singletons, dominant_ratio, total_themes, theme_sizes
        )
        
        return ClassificationQualityReport(
            coverage_score=coverage,
            balance_score=balance,
            granularity_score=granularity,
            consistency_score=consistency,
            overall_score=overall,
            quality_level=quality_level,
            total_tickets=total_input_tickets,
            total_themes=total_themes,
            tickets_assigned=tickets_assigned,
            duplicate_assignments=duplicate_count,
            unassigned_tickets=unassigned,
            avg_theme_size=avg_size,
            min_theme_size=min_size,
            max_theme_size=max_size,
            theme_size_std=size_std,
            singleton_themes=singletons,
            dominant_theme_ratio=dominant_ratio,
            recommendations=recommendations,
        )
    
    def _calculate_coverage(self, assigned: int, total: int) -> float:
        """Calculate coverage score (% of tickets assigned)."""
        if total == 0:
            return 0.0
        return min(assigned / total, 1.0)
    
    def _calculate_balance(self, sizes: List[int], total: int) -> float:
        """
        Calculate balance score using normalized entropy.
        
        Higher entropy = more balanced distribution = better score.
        """
        if not sizes or total == 0:
            return 0.0
        
        n_themes = len(sizes)
        if n_themes == 1:
            return 0.5  # Single theme is neither good nor bad
        
        # Calculate entropy
        entropy = 0.0
        for size in sizes:
            if size > 0:
                p = size / total
                entropy -= p * math.log2(p)
        
        # Normalize by max entropy (uniform distribution)
        max_entropy = math.log2(n_themes)
        if max_entropy == 0:
            return 1.0
        
        normalized_entropy = entropy / max_entropy
        
        # Penalize extreme imbalance
        cv = self._coefficient_of_variation(sizes)
        cv_penalty = max(0, 1 - cv / 2)  # CV > 2 gets heavy penalty
        
        return normalized_entropy * 0.7 + cv_penalty * 0.3
    
    def _calculate_granularity(self, n_themes: int, n_tickets: int) -> float:
        """
        Calculate granularity score based on theme count appropriateness.
        
        Optimal: 5-15 themes for most datasets, scaled by size.
        """
        if n_tickets == 0:
            return 0.0
        
        # Calculate ideal range
        ideal_min = max(3, int(n_tickets * self.MIN_THEMES_RATIO))
        ideal_max = min(20, max(5, int(n_tickets * self.MAX_THEMES_RATIO)))
        
        # Perfect score if within ideal range
        if ideal_min <= n_themes <= ideal_max:
            return 1.0
        
        # Penalize for being outside range
        if n_themes < ideal_min:
            # Too few themes
            return max(0.3, n_themes / ideal_min)
        else:
            # Too many themes
            excess = n_themes - ideal_max
            penalty = excess / ideal_max
            return max(0.3, 1 - penalty)
    
    def _calculate_consistency(self, duplicates: int, total_assignments: int) -> float:
        """Calculate consistency score (1 = no duplicates)."""
        if total_assignments == 0:
            return 1.0
        duplicate_ratio = duplicates / total_assignments
        return max(0, 1 - duplicate_ratio * 2)  # Penalize duplicates heavily
    
    def _determine_quality_level(self, score: float) -> QualityLevel:
        """Determine quality level from overall score."""
        if score >= 0.85:
            return QualityLevel.EXCELLENT
        elif score >= 0.70:
            return QualityLevel.GOOD
        elif score >= 0.50:
            return QualityLevel.FAIR
        else:
            return QualityLevel.POOR
    
    def _generate_recommendations(
        self,
        coverage: float,
        balance: float,
        granularity: float,
        consistency: float,
        singletons: int,
        dominant_ratio: float,
        n_themes: int,
        sizes: List[int],
    ) -> List[str]:
        """Generate actionable recommendations based on metrics."""
        recommendations = []
        
        if coverage < 1.0:
            recommendations.append(
                f"⚠️ Not all tickets classified. {int((1-coverage)*100)}% unassigned. "
                "Consider re-running classification or manually reviewing unassigned tickets."
            )
        
        if consistency < 1.0:
            recommendations.append(
                "⚠️ Some tickets assigned to multiple themes. Review for proper mutual exclusivity."
            )
        
        # Note: We don't flag uneven balance - tickets naturally cluster around issues
        
        if dominant_ratio > 0.7:
            recommendations.append(
                f"📊 Largest theme contains {int(dominant_ratio*100)}% of tickets. "
                "This theme may be too broad - consider subdividing."
            )
        
        if singletons > 0 and singletons > n_themes * 0.3:
            recommendations.append(
                f"📊 {singletons} themes have only 1 ticket. Consider merging these into related themes."
            )
        
        if granularity < 0.5:
            if n_themes < 3:
                recommendations.append(
                    "📊 Too few themes identified. Results may be too broad for actionable insights."
                )
            elif n_themes > 20:
                recommendations.append(
                    "📊 Many themes identified. Consider consolidating similar themes for clarity."
                )
        
        if not recommendations:
            recommendations.append("✅ Classification quality looks good!")
        
        return recommendations
    
    def _std_dev(self, values: List[int]) -> float:
        """Calculate standard deviation."""
        if not values or len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return math.sqrt(variance)
    
    def _coefficient_of_variation(self, values: List[int]) -> float:
        """Calculate coefficient of variation (std/mean)."""
        if not values:
            return 0.0
        mean = sum(values) / len(values)
        if mean == 0:
            return 0.0
        return self._std_dev(values) / mean

