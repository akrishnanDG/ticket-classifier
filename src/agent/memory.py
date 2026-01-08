"""
Agent Memory - Persistent state across runs.

The agent uses memory to:
1. Remember past classification runs
2. Learn from user feedback
3. Track effective themes over time
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field, asdict
from loguru import logger


@dataclass
class ClassificationRun:
    """Record of a single classification run."""
    timestamp: str
    total_tickets: int
    theme_count: int
    quality_score: float
    themes: List[Dict]
    model: str
    provider: str
    notes: str = ""
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class UserFeedback:
    """User correction or feedback on classification."""
    timestamp: str
    ticket_id: str
    original_theme: str
    corrected_theme: str
    reason: str = ""


class AgentMemory:
    """
    Persistent memory for the classification agent.
    
    Stores:
    - Past classification runs
    - User feedback/corrections
    - Learned theme patterns
    """
    
    def __init__(self, memory_path: str = ".agent_memory.json"):
        """
        Initialize agent memory.
        
        Args:
            memory_path: Path to memory file
        """
        self.memory_path = Path(memory_path)
        self.data = self._load()
    
    def _load(self) -> Dict:
        """Load memory from disk."""
        if self.memory_path.exists():
            try:
                with open(self.memory_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load memory: {e}")
        
        return {
            "runs": [],
            "feedback": [],
            "learned_themes": {},
            "stats": {
                "total_runs": 0,
                "total_tickets_classified": 0,
            }
        }
    
    def _save(self):
        """Save memory to disk."""
        try:
            with open(self.memory_path, 'w') as f:
                json.dump(self.data, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save memory: {e}")
    
    def store_run(self, run: ClassificationRun):
        """Store a classification run."""
        self.data["runs"].append(run.to_dict())
        self.data["stats"]["total_runs"] += 1
        self.data["stats"]["total_tickets_classified"] += run.total_tickets
        
        # Update learned themes
        for theme in run.themes:
            name = theme.get("name", "")
            if name:
                if name not in self.data["learned_themes"]:
                    self.data["learned_themes"][name] = {
                        "first_seen": run.timestamp,
                        "times_used": 0,
                        "total_tickets": 0,
                        "description": theme.get("description", ""),
                    }
                self.data["learned_themes"][name]["times_used"] += 1
                self.data["learned_themes"][name]["total_tickets"] += len(theme.get("ticket_ids", []))
                self.data["learned_themes"][name]["last_seen"] = run.timestamp
        
        self._save()
        logger.info(f"Stored run in memory (total runs: {self.data['stats']['total_runs']})")
    
    def get_recent_runs(self, limit: int = 5) -> List[Dict]:
        """Get most recent classification runs."""
        runs = self.data.get("runs", [])
        return runs[-limit:] if runs else []
    
    def get_effective_themes(self, min_usage: int = 2) -> List[Dict]:
        """Get themes that have been used multiple times (proven effective)."""
        themes = []
        for name, data in self.data.get("learned_themes", {}).items():
            if data.get("times_used", 0) >= min_usage:
                themes.append({
                    "name": name,
                    "description": data.get("description", ""),
                    "times_used": data["times_used"],
                    "total_tickets": data["total_tickets"],
                })
        return sorted(themes, key=lambda t: t["times_used"], reverse=True)
    
    def store_feedback(self, feedback: UserFeedback):
        """Store user feedback for learning."""
        self.data["feedback"].append({
            "timestamp": feedback.timestamp,
            "ticket_id": feedback.ticket_id,
            "original_theme": feedback.original_theme,
            "corrected_theme": feedback.corrected_theme,
            "reason": feedback.reason,
        })
        self._save()
    
    def get_feedback_for_theme(self, theme_name: str) -> List[Dict]:
        """Get all feedback related to a theme."""
        return [
            f for f in self.data.get("feedback", [])
            if f.get("original_theme") == theme_name or f.get("corrected_theme") == theme_name
        ]
    
    def get_stats(self) -> Dict:
        """Get memory statistics."""
        return {
            **self.data.get("stats", {}),
            "learned_themes_count": len(self.data.get("learned_themes", {})),
            "feedback_count": len(self.data.get("feedback", [])),
        }
    
    def search_themes(self, query: str) -> List[Dict]:
        """Search learned themes by name or description."""
        results = []
        query_lower = query.lower()
        
        for name, data in self.data.get("learned_themes", {}).items():
            if query_lower in name.lower() or query_lower in data.get("description", "").lower():
                results.append({
                    "name": name,
                    "description": data.get("description", ""),
                    "times_used": data.get("times_used", 0),
                })
        
        return results
    
    def clear(self):
        """Clear all memory (use with caution)."""
        self.data = {
            "runs": [],
            "feedback": [],
            "learned_themes": {},
            "stats": {
                "total_runs": 0,
                "total_tickets_classified": 0,
            }
        }
        self._save()
        logger.info("Agent memory cleared")
    
    def export(self, path: str):
        """Export memory to a file."""
        with open(path, 'w') as f:
            json.dump(self.data, f, indent=2)
        logger.info(f"Memory exported to {path}")
    
    def import_from(self, path: str):
        """Import memory from a file."""
        with open(path, 'r') as f:
            imported = json.load(f)
        
        # Merge with existing
        self.data["runs"].extend(imported.get("runs", []))
        self.data["feedback"].extend(imported.get("feedback", []))
        
        for name, data in imported.get("learned_themes", {}).items():
            if name not in self.data["learned_themes"]:
                self.data["learned_themes"][name] = data
            else:
                self.data["learned_themes"][name]["times_used"] += data.get("times_used", 0)
                self.data["learned_themes"][name]["total_tickets"] += data.get("total_tickets", 0)
        
        self._save()
        logger.info(f"Memory imported from {path}")

