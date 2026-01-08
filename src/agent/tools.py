"""
Agent Tools - Actions the agent can take.

Each tool is a discrete capability the agent can choose to use.
"""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Callable
from loguru import logger


@dataclass
class ToolResult:
    """Result from a tool execution."""
    success: bool
    data: Any
    message: str
    
    def __str__(self):
        if self.success:
            return f"✓ {self.message}"
        return f"✗ {self.message}"


@dataclass
class Tool:
    """Base tool definition."""
    name: str
    description: str
    fn: Callable
    parameters: Dict[str, str] = field(default_factory=dict)
    
    def execute(self, **kwargs) -> ToolResult:
        """Execute the tool with given parameters."""
        try:
            result = self.fn(**kwargs)
            return ToolResult(
                success=True,
                data=result,
                message=f"{self.name} completed successfully",
            )
        except Exception as e:
            logger.error(f"Tool {self.name} failed: {e}")
            return ToolResult(
                success=False,
                data=None,
                message=f"{self.name} failed: {str(e)}",
            )
    
    def to_prompt_description(self) -> str:
        """Format tool for inclusion in prompt."""
        params = ", ".join(f"{k}: {v}" for k, v in self.parameters.items())
        return f"- {self.name}({params}): {self.description}"


class ToolRegistry:
    """Registry of available tools."""
    
    def __init__(self):
        self.tools: Dict[str, Tool] = {}
    
    def register(self, tool: Tool):
        """Register a tool."""
        self.tools[tool.name] = tool
        logger.debug(f"Registered tool: {tool.name}")
    
    def get(self, name: str) -> Optional[Tool]:
        """Get a tool by name."""
        return self.tools.get(name)
    
    def execute(self, name: str, **kwargs) -> ToolResult:
        """Execute a tool by name."""
        tool = self.get(name)
        if not tool:
            return ToolResult(
                success=False,
                data=None,
                message=f"Unknown tool: {name}",
            )
        return tool.execute(**kwargs)
    
    def list_tools(self) -> List[str]:
        """List all tool names."""
        return list(self.tools.keys())
    
    def get_tools_prompt(self) -> str:
        """Get formatted tools list for prompt."""
        return "\n".join(
            tool.to_prompt_description()
            for tool in self.tools.values()
        )


# =============================================================================
# BUILT-IN TOOLS
# =============================================================================

def create_classification_tools(classifier, memory) -> ToolRegistry:
    """Create the standard set of classification tools."""
    
    registry = ToolRegistry()
    
    # Tool: Classify tickets
    registry.register(Tool(
        name="classify",
        description="Classify a batch of tickets into themes",
        parameters={"tickets": "list of tickets", "use_existing_themes": "bool"},
        fn=lambda tickets, use_existing_themes=False: _classify_tickets(
            classifier, memory, tickets, use_existing_themes
        ),
    ))
    
    # Tool: Validate classification
    registry.register(Tool(
        name="validate",
        description="Check classification quality and identify issues",
        parameters={"classification": "current classification result"},
        fn=lambda classification: _validate_classification(classification),
    ))
    
    # Tool: Refine themes
    registry.register(Tool(
        name="refine",
        description="Improve classification by merging similar or splitting broad themes",
        parameters={"classification": "current classification", "issues": "list of issues"},
        fn=lambda classification, issues: _refine_classification(
            classifier, classification, issues
        ),
    ))
    
    # Tool: Search history
    registry.register(Tool(
        name="search_history",
        description="Find similar tickets or themes from past classification runs",
        parameters={"query": "search query or ticket text"},
        fn=lambda query: _search_history(memory, query),
    ))
    
    # Tool: Get stats
    registry.register(Tool(
        name="get_stats",
        description="Get statistics about current classification",
        parameters={"classification": "current classification"},
        fn=lambda classification: _get_classification_stats(classification),
    ))
    
    return registry


def _classify_tickets(classifier, memory, tickets, use_existing_themes=False):
    """Internal: Classify tickets."""
    existing_themes = None
    if use_existing_themes:
        past_runs = memory.get_recent_runs(limit=1)
        if past_runs:
            existing_themes = past_runs[0].get("themes", [])
    
    # Use fast classifier for speed
    from src.agent.fast_classifier import FastClassifier
    if isinstance(classifier, FastClassifier):
        result = classifier.classify(tickets, show_progress=False)
    else:
        result = classifier.classify(tickets, refine=False, show_progress=False)
    
    return {
        "themes": [t.to_dict() for t in result.themes],
        "total_tickets": result.total_tickets,
        "quality_score": result.quality_report.overall_score if result.quality_report else None,
    }


def _validate_classification(classification):
    """Internal: Validate classification quality."""
    issues = []
    themes = classification.get("themes", [])
    total = classification.get("total_tickets", 0)
    
    # Check for "Other" themes - these indicate poor classification
    other_tickets = 0
    other_themes = []
    for theme in themes:
        name = theme.get("name", "").lower()
        count = theme.get("ticket_count", len(theme.get("ticket_ids", [])))
        
        # Detect "Other" variants
        if "other" in name or name.endswith("- other") or name == "other":
            other_tickets += count
            other_themes.append({
                "name": theme.get("name"),
                "ticket_count": count,
            })
    
    # If >15% of tickets are in "Other" themes, that's a problem
    if total > 0 and other_tickets / total > 0.15:
        issues.append({
            "type": "too_many_in_other",
            "other_ticket_count": other_tickets,
            "percentage": round(other_tickets / total * 100),
            "other_themes": other_themes,
            "recommendation": "These tickets need better component detection. Consider re-classifying with more specific categories.",
        })
    
    # Check for broad themes (>30% of tickets)
    for theme in themes:
        count = theme.get("ticket_count", len(theme.get("ticket_ids", [])))
        if total > 0 and count / total > 0.3:
            issues.append({
                "type": "theme_too_broad",
                "theme": theme.get("name"),
                "ticket_count": count,
                "percentage": round(count / total * 100),
            })
    
    # Check for singleton themes (too granular)
    singletons = [t for t in themes if len(t.get("ticket_ids", [])) == 1]
    if len(singletons) > len(themes) * 0.4:
        issues.append({
            "type": "too_many_singletons",
            "count": len(singletons),
            "themes": [t.get("name") for t in singletons[:5]],
        })
    
    # Check quality score
    quality = classification.get("quality_score")
    if quality and quality < 0.7:
        issues.append({
            "type": "low_quality",
            "score": quality,
        })
    
    # Overall assessment
    needs_refinement = len(issues) > 0
    
    return {
        "valid": not needs_refinement,
        "needs_refinement": needs_refinement,
        "issues": issues,
        "quality_score": quality,
        "summary": f"Found {len(issues)} issues" if issues else "Classification looks good",
    }


def _refine_classification(classifier, classification, issues):
    """Internal: Refine classification based on issues."""
    themes = classification.get("themes", [])
    refined_themes = []
    tickets_to_reclassify = []
    
    for theme in themes:
        name = theme.get("name", "").lower()
        ticket_ids = theme.get("ticket_ids", [])
        
        # If this is an "Other" theme, extract tickets for re-classification
        if "other" in name or name.endswith("- other") or name == "other":
            tickets_to_reclassify.extend(ticket_ids)
            logger.info(f"Marking {len(ticket_ids)} tickets from '{theme.get('name')}' for re-classification")
        else:
            refined_themes.append(theme)
    
    refinement_notes = []
    
    # Handle specific issues
    for issue in issues:
        if issue.get("type") == "too_many_in_other":
            refinement_notes.append(f"Extracted {issue.get('other_ticket_count')} tickets from 'Other' themes for re-classification")
        elif issue.get("type") == "theme_too_broad":
            refinement_notes.append(f"Theme '{issue.get('theme')}' is too broad ({issue.get('percentage')}%) - consider splitting")
        elif issue.get("type") == "too_many_singletons":
            refinement_notes.append(f"Too many singleton themes ({issue.get('count')}) - consider merging similar ones")
    
    return {
        "themes": refined_themes,
        "tickets_needing_reclassification": tickets_to_reclassify,
        "refinement_notes": refinement_notes,
        "action_required": len(tickets_to_reclassify) > 0,
        "message": f"Removed 'Other' themes. {len(tickets_to_reclassify)} tickets need re-classification into specific themes.",
    }


def _search_history(memory, query):
    """Internal: Search memory for similar items."""
    past_runs = memory.get_recent_runs(limit=5)
    
    matching_themes = []
    for run in past_runs:
        for theme in run.get("themes", []):
            name = theme.get("name", "").lower()
            desc = theme.get("description", "").lower()
            if query.lower() in name or query.lower() in desc:
                matching_themes.append({
                    "name": theme.get("name"),
                    "description": theme.get("description"),
                    "from_run": run.get("timestamp"),
                })
    
    return {
        "matching_themes": matching_themes[:10],
        "total_past_runs": len(past_runs),
    }


def _get_classification_stats(classification):
    """Internal: Get stats about classification."""
    themes = classification.get("themes", [])
    ticket_counts = [len(t.get("ticket_ids", [])) for t in themes]
    
    return {
        "theme_count": len(themes),
        "total_tickets": sum(ticket_counts),
        "avg_tickets_per_theme": sum(ticket_counts) / len(themes) if themes else 0,
        "min_theme_size": min(ticket_counts) if ticket_counts else 0,
        "max_theme_size": max(ticket_counts) if ticket_counts else 0,
        "singleton_count": sum(1 for c in ticket_counts if c == 1),
    }

