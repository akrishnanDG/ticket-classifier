"""
Essence Extractor - Extract structured classification signals from tickets.

This module extracts key classification-relevant information from tickets
without diluting important signals:
- Component/Area
- Issue Type  
- Technical Keywords
- Core Action/Request
"""

import json
import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from loguru import logger

from src.llm_providers.base import LLMProvider


@dataclass
class TicketEssence:
    """
    Essence of a ticket for classification - balances speed and context.
    """
    ticket_id: str
    component: str  # Primary system/area (e.g., "Authentication", "API", "UI")
    sub_component: str  # Specific feature (e.g., "Password Reset", "Rate Limiting")
    issue_type: str  # Bug, Feature Request, Question, Improvement
    keywords: List[str]  # 3-5 technical terms for clustering
    action: str  # Core request in 10-15 words
    context: str  # Why needed (1 sentence)
    
    def to_dict(self) -> dict:
        return {
            "ticket_id": self.ticket_id,
            "component": self.component,
            "sub_component": self.sub_component,
            "issue_type": self.issue_type,
            "keywords": self.keywords,
            "action": self.action,
            "context": self.context,
        }
    
    def to_cluster_text(self) -> str:
        """Generate text suitable for clustering."""
        parts = [
            f"[{self.component}]",
            f"[{self.sub_component}]" if self.sub_component else "",
            f"({self.issue_type})",
            self.action,
            f"Context: {self.context}" if self.context else "",
            f"Keywords: {', '.join(self.keywords)}",
        ]
        return " | ".join(p for p in parts if p)


ESSENCE_EXTRACTION_PROMPT = """Ticket: {ticket_id}
Summary: {summary}
Description: {description}

Extract as JSON:
{{
  "component": "primary system/area this ticket is about",
  "sub_component": "specific feature or empty",
  "issue_type": "Bug|Feature Request|Improvement|Question",
  "keywords": ["3-5 key terms"],
  "action": "what customer wants (10-15 words)",
  "context": "why needed (1 sentence)"
}}

JSON only:"""


class EssenceExtractor:
    """
    Extract structured essences from tickets for faster classification.
    
    This two-step approach:
    1. Extract essence from each ticket (fast, parallel)
    2. Cluster essences into themes
    """
    
    def __init__(self, provider: LLMProvider, max_workers: int = 4):
        """
        Initialize the essence extractor.
        
        Args:
            provider: LLM provider for extraction
            max_workers: Number of parallel extraction workers
        """
        self.provider = provider
        self.max_workers = max_workers
    
    def extract_essence(self, ticket_id: str, summary: str, description: str = "") -> TicketEssence:
        """
        Extract rich structured essence from a single ticket.
        
        Args:
            ticket_id: Ticket identifier
            summary: Ticket summary/title
            description: Optional description
            
        Returns:
            TicketEssence with extracted signals (preserving context)
        """
        # Keep more description for better context (was 300, now 600)
        desc = description[:600] + "..." if len(description) > 600 else description
        
        prompt = ESSENCE_EXTRACTION_PROMPT.format(
            ticket_id=ticket_id,
            summary=summary,
            description=desc or "(no description)"
        )
        
        try:
            response = self.provider.generate_sync(prompt)
            data = self._parse_response(response)
            
            return TicketEssence(
                ticket_id=ticket_id,
                component=data.get("component", "Other"),
                sub_component=data.get("sub_component", ""),
                issue_type=data.get("issue_type", "Unknown"),
                keywords=data.get("keywords", [])[:5],
                action=data.get("action", summary[:60]),
                context=data.get("context", ""),
            )
        except Exception as e:
            logger.warning(f"Extraction failed for {ticket_id}: {e}")
            # Fallback: preserve as much as possible without LLM
            return self._create_fallback_essence(ticket_id, summary, description)
    
    def extract_batch(
        self,
        tickets: List[Dict[str, str]],
        show_progress: bool = True,
    ) -> List[TicketEssence]:
        """
        Extract essences from multiple tickets sequentially.
        
        Args:
            tickets: List of dicts with 'id', 'summary', 'description'
            show_progress: Show progress bar
            
        Returns:
            List of TicketEssence objects
        """
        essences = []
        total = len(tickets)
        
        for i, t in enumerate(tickets):
            ticket_id = t.get("id", "unknown")
            
            if show_progress and (i + 1) % 10 == 0:
                print(f"  Extracting: {i + 1}/{total} tickets...", flush=True)
            
            try:
                essence = self.extract_essence(
                    ticket_id,
                    t.get("summary", ""),
                    t.get("description", ""),
                )
                essences.append(essence)
            except Exception as e:
                logger.warning(f"Failed to extract essence for {ticket_id}: {e}")
                # Create fallback essence using heuristics (no LLM)
                essences.append(self._create_fallback_essence(
                    ticket_id,
                    t.get("summary", ""),
                    t.get("description", ""),
                ))
        
        if show_progress:
            print(f"  Extracting: {total}/{total} tickets... done!", flush=True)
        
        return essences
    
    def _parse_response(self, response: str) -> Dict[str, Any]:
        """Parse JSON from LLM response."""
        response = response.strip()
        
        # Try to find JSON object
        json_match = re.search(r'\{[^{}]*\}', response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        
        # Try direct parse
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass
        
        # Return empty dict on failure
        return {}
    
    def _create_fallback_essence(self, ticket_id: str, summary: str, description: str) -> TicketEssence:
        """Create a rich essence using heuristics when LLM fails."""
        combined_text = f"{summary} {description}".lower()
        
        # Detect component using generic patterns (not domain-specific)
        component = "General"
        sub_component = ""
        
        # Generic component detection
        if any(p in combined_text for p in ["api", "endpoint", "rest", "graphql"]):
            component = "API"
        elif any(p in combined_text for p in ["ui", "interface", "dashboard", "page", "button"]):
            component = "User Interface"
        elif any(p in combined_text for p in ["auth", "login", "password", "permission", "access"]):
            component = "Authentication"
        elif any(p in combined_text for p in ["database", "db", "query", "sql"]):
            component = "Database"
        elif any(p in combined_text for p in ["performance", "slow", "latency", "timeout"]):
            component = "Performance"
        elif any(p in combined_text for p in ["integration", "connector", "sync"]):
            component = "Integration"
        
        # Detect issue type
        issue_type = "Unknown"
        if any(w in combined_text for w in ["bug", "error", "fail", "broken", "crash", "not working"]):
            issue_type = "Bug"
        elif any(w in combined_text for w in ["feature", "request", "add", "new", "implement", "would like"]):
            issue_type = "Feature Request"
        elif any(w in combined_text for w in ["improve", "enhance", "better", "optimize"]):
            issue_type = "Improvement"
        elif any(w in combined_text for w in ["how", "what", "why", "question", "?"]):
            issue_type = "Question"
        
        return TicketEssence(
            ticket_id=ticket_id,
            component=component,
            sub_component=sub_component,
            issue_type=issue_type,
            keywords=self._extract_keywords_fallback(combined_text),
            action=summary[:60],
            context=description[:100] if description else "",
        )
    
    def _extract_keywords_fallback(self, text: str) -> List[str]:
        """Fallback keyword extraction using simple heuristics."""
        # Remove common words and extract potential keywords
        stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                      'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
                      'would', 'could', 'should', 'may', 'might', 'must', 'shall',
                      'can', 'need', 'to', 'of', 'in', 'for', 'on', 'with', 'at',
                      'by', 'from', 'as', 'into', 'through', 'during', 'before',
                      'after', 'above', 'below', 'between', 'under', 'again',
                      'further', 'then', 'once', 'here', 'there', 'when', 'where',
                      'why', 'how', 'all', 'each', 'few', 'more', 'most', 'other',
                      'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same',
                      'so', 'than', 'too', 'very', 'just', 'and', 'but', 'or',
                      'because', 'until', 'while', 'this', 'that', 'these', 'those'}
        
        words = re.findall(r'\b[A-Za-z][A-Za-z0-9_-]*\b', text)
        keywords = [w for w in words if w.lower() not in stop_words and len(w) > 2]
        
        # Return top 8 unique keywords (increased from 5)
        seen = set()
        unique = []
        for k in keywords:
            if k.lower() not in seen:
                seen.add(k.lower())
                unique.append(k)
        
        return unique[:8]

