"""
Fast Two-Step Classifier - Uses essence extraction for faster, more reliable classification.

Step 1: Extract structured essence from each ticket (parallel, fast)
Step 2: Cluster essences into themes using LLM or keyword grouping
"""

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Optional, Any
from collections import defaultdict
from loguru import logger

from src.llm_providers.base import LLMProvider
from src.agent.essence_extractor import EssenceExtractor, TicketEssence
from src.agent.classifier import Theme, ClassificationResult
from src.utils.data_loader import Ticket
from src.metrics.quality_metrics import QualityMetrics


CLUSTERING_PROMPT = """You have {essence_count} ticket essences to categorize into themes.

## Ticket Essences:
{essences_text}

## Instructions:
1. Group related tickets into 5-15 meaningful themes
2. Use ALL signals: component, sub_component, issue_type, keywords, context, and affected_area
3. Each ticket should be in exactly ONE theme
4. Theme names should be specific and actionable (not generic like "Other Issues")
5. Consider the CONTEXT field - it contains important business/customer details

## Output Format (JSON):
{{
  "themes": [
    {{
      "name": "Theme Name (e.g., 'Authentication - Password Reset')",
      "description": "What this theme covers and why these tickets belong together",
      "ticket_ids": ["FF-123", "FF-456"]
    }}
  ]
}}

Respond with ONLY valid JSON."""


@dataclass
class FastClassificationResult(ClassificationResult):
    """Extended result with essence data."""
    essences: List[TicketEssence] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        result = super().to_dict()
        result["essences"] = [e.to_dict() for e in self.essences]
        return result


class FastClassifier:
    """
    Two-step classifier for faster, more reliable ticket classification.
    
    Step 1: Extract essence from each ticket (parallel)
    Step 2: Cluster essences into themes
    """
    
    def __init__(
        self,
        provider: LLMProvider,
        extraction_model: Optional[str] = None,
        max_workers: int = 4,
    ):
        """
        Initialize the fast classifier.
        
        Args:
            provider: LLM provider for classification
            extraction_model: Optional different model for extraction (faster)
            max_workers: Parallel workers for extraction
        """
        self.provider = provider
        self.extractor = EssenceExtractor(provider, max_workers=max_workers)
        logger.info("Initialized Fast Two-Step Classifier")
    
    def classify(
        self,
        tickets: List[Ticket],
        show_progress: bool = True,
    ) -> ClassificationResult:
        """
        Classify tickets using two-step approach.
        
        Args:
            tickets: List of tickets to classify
            show_progress: Show progress bars
            
        Returns:
            ClassificationResult with themes
        """
        logger.info(f"Fast classifying {len(tickets)} tickets")
        
        # Step 1: Extract essences
        logger.info("Step 1: Extracting ticket essences...")
        ticket_dicts = [
            {
                "id": t.ticket_id,
                "summary": t.summary,
                "description": t.description or "",
            }
            for t in tickets
        ]
        
        essences = self.extractor.extract_batch(ticket_dicts, show_progress)
        logger.info(f"Extracted {len(essences)} essences")
        
        # Step 2: Cluster into themes
        logger.info("Step 2: Clustering essences into themes...")
        
        # First, try component-based grouping
        component_groups = self._group_by_component(essences)
        
        # If we have reasonable component groups, use them as base
        if len(component_groups) >= 3 and len(component_groups) <= 20:
            themes = self._create_themes_from_components(component_groups)
        else:
            # Fall back to LLM clustering
            themes = self._cluster_with_llm(essences)
        
        # Build result
        input_ids = [t.ticket_id for t in tickets]
        result = ClassificationResult(
            themes=themes,
            total_tickets=len(tickets),
            analysis_notes=f"Fast two-step classification: {len(essences)} essences → {len(themes)} themes",
            provider=self.provider.provider_name,
            model=self.provider.config.model,
            input_ticket_ids=input_ids,
        )
        
        # Calculate quality metrics
        metrics = QualityMetrics(input_ticket_ids=input_ids)
        result.quality_report = metrics.calculate(
            [t.to_dict() for t in themes],
            len(tickets),
        )
        
        logger.info(f"Quality score: {result.quality_report.overall_score:.2f} ({result.quality_report.quality_level.value})")
        
        return result
    
    def _group_by_component(self, essences: List[TicketEssence]) -> Dict[str, List[TicketEssence]]:
        """Group essences by component and sub_component for better granularity."""
        groups = defaultdict(list)
        for essence in essences:
            component = essence.component.strip()
            component = self._normalize_component(component.lower())
            
            # Include sub_component for more specific grouping
            sub = essence.sub_component.strip() if essence.sub_component else ""
            if sub and sub.lower() != "unknown" and sub.lower() != component.lower():
                key = f"{component} - {sub.title()}"
            else:
                key = component
                
            groups[key].append(essence)
        return dict(groups)
    
    def _normalize_component(self, component: str) -> str:
        """Normalize component names to canonical forms."""
        # Generic mappings only - domain-specific mappings should be in config
        mappings = {
            # Generic mappings that work for any domain
            "ui": "User Interface",
            "user interface": "User Interface",
            "api": "API",
            "security": "Security",
            "auth": "Security",
            "authentication": "Security",
            "performance": "Performance",
            "database": "Database",
            "db": "Database",
            # Map unknowns
            "unknown": "Other",
            "other": "Other",
            "": "Other",
            # Clean up LLM artifacts
            "primary system area": "Other",  # LLM sometimes copies prompt
        }
        
        component_lower = component.lower().strip()
        
        # Check for partial matches if exact match fails
        if component_lower in mappings:
            return mappings[component_lower]
        
        # Check if component contains known patterns
        for key, value in mappings.items():
            if key in component_lower:
                return value
        
        return component.title() if component else "Other"
    
    def _create_themes_from_components(
        self,
        component_groups: Dict[str, List[TicketEssence]],
    ) -> List[Theme]:
        """Create themes from component groups, potentially splitting large groups."""
        themes = []
        
        for component, essences in component_groups.items():
            if len(essences) > 15:
                # Large group - try to split by issue_type or keywords
                sub_themes = self._split_large_group(component, essences)
                themes.extend(sub_themes)
            else:
                # Create single theme for component
                theme = Theme(
                    name=component,
                    description=self._generate_description(essences),
                    ticket_ids=[e.ticket_id for e in essences],
                    ticket_count=len(essences),
                )
                themes.append(theme)
        
        return themes
    
    def _split_large_group(
        self,
        component: str,
        essences: List[TicketEssence],
    ) -> List[Theme]:
        """Split a large component group into sub-themes."""
        # Group by issue type first
        by_type = defaultdict(list)
        for e in essences:
            by_type[e.issue_type].append(e)
        
        themes = []
        for issue_type, type_essences in by_type.items():
            if len(type_essences) > 10:
                # Still large - split by keywords
                keyword_groups = self._group_by_keywords(type_essences)
                for keyword, kw_essences in keyword_groups.items():
                    theme = Theme(
                        name=f"{component} - {keyword}",
                        description=self._generate_description(kw_essences),
                        ticket_ids=[e.ticket_id for e in kw_essences],
                        ticket_count=len(kw_essences),
                    )
                    themes.append(theme)
            else:
                theme = Theme(
                    name=f"{component} - {issue_type}",
                    description=self._generate_description(type_essences),
                    ticket_ids=[e.ticket_id for e in type_essences],
                    ticket_count=len(type_essences),
                )
                themes.append(theme)
        
        return themes
    
    def _group_by_keywords(
        self,
        essences: List[TicketEssence],
    ) -> Dict[str, List[TicketEssence]]:
        """Group essences by most common keyword."""
        # Count keyword frequencies
        keyword_counts = defaultdict(int)
        for e in essences:
            for kw in e.keywords:
                keyword_counts[kw.lower()] += 1
        
        # Get top keywords
        top_keywords = sorted(keyword_counts.items(), key=lambda x: -x[1])[:5]
        
        # Assign each essence to its most frequent keyword
        groups = defaultdict(list)
        assigned = set()
        
        for kw, _ in top_keywords:
            for e in essences:
                if e.ticket_id in assigned:
                    continue
                if any(k.lower() == kw for k in e.keywords):
                    groups[kw.title()].append(e)
                    assigned.add(e.ticket_id)
        
        # Add remaining to "Other"
        for e in essences:
            if e.ticket_id not in assigned:
                groups["Other"].append(e)
        
        return dict(groups)
    
    def _generate_description(self, essences: List[TicketEssence]) -> str:
        """Generate description from essences."""
        if not essences:
            return ""
        
        # Collect unique actions
        actions = list(set(e.action for e in essences[:5]))
        
        # Collect common keywords
        all_keywords = []
        for e in essences:
            all_keywords.extend(e.keywords)
        keyword_counts = defaultdict(int)
        for kw in all_keywords:
            keyword_counts[kw.lower()] += 1
        top_keywords = sorted(keyword_counts.items(), key=lambda x: -x[1])[:4]
        
        desc_parts = []
        if actions:
            desc_parts.append(f"Issues: {'; '.join(actions[:3])}")
        if top_keywords:
            desc_parts.append(f"Keywords: {', '.join(kw for kw, _ in top_keywords)}")
        
        return ". ".join(desc_parts) if desc_parts else "Various related tickets"
    
    def _cluster_with_llm(self, essences: List[TicketEssence]) -> List[Theme]:
        """Fall back to LLM-based clustering."""
        # Format essences for prompt
        essences_text = "\n".join(
            f"- [{e.ticket_id}] {e.component}/{e.sub_component} | "
            f"{e.issue_type} | {e.action} | {', '.join(e.keywords)}"
            for e in essences
        )
        
        prompt = CLUSTERING_PROMPT.format(
            essence_count=len(essences),
            essences_text=essences_text,
        )
        
        try:
            response = self.provider.generate_sync(prompt)
            data = self._parse_response(response)
            
            themes = []
            for t in data.get("themes", []):
                theme = Theme(
                    name=t.get("name", "Unknown"),
                    description=t.get("description", ""),
                    ticket_ids=t.get("ticket_ids", []),
                    ticket_count=len(t.get("ticket_ids", [])),
                )
                themes.append(theme)
            
            return themes
        except Exception as e:
            logger.error(f"LLM clustering failed: {e}")
            # Fallback: create single theme
            return [Theme(
                name="All Tickets",
                description="Failed to cluster - all tickets grouped together",
                ticket_ids=[e.ticket_id for e in essences],
                ticket_count=len(essences),
            )]
    
    def _parse_response(self, response: str) -> Dict[str, Any]:
        """Parse JSON from LLM response."""
        response = response.strip()
        
        # Try to find JSON object
        json_start = response.find('{')
        json_end = response.rfind('}') + 1
        
        if json_start != -1 and json_end > json_start:
            try:
                return json.loads(response[json_start:json_end])
            except json.JSONDecodeError:
                pass
        
        return {"themes": []}

