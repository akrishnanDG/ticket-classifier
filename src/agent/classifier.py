"""Core ticket classification agent."""

import json
import re
from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass, field
from datetime import datetime

from loguru import logger
from tqdm import tqdm

from ..llm_providers import LLMProvider, create_provider, ProviderType, LLMConfig
from ..utils import TextProcessor, TicketDataLoader, Ticket
from ..metrics import QualityMetrics, ClassificationQualityReport
from .prompts import (
    SYSTEM_PROMPT,
    CLASSIFICATION_PROMPT_TEMPLATE,
    REFINEMENT_PROMPT_TEMPLATE,
    BATCH_CLASSIFICATION_PROMPT,
)


@dataclass
class Theme:
    """Represents a classification theme."""
    
    name: str
    description: str
    ticket_ids: List[str]
    ticket_count: int
    confidence_scores: Dict[str, float] = field(default_factory=dict)
    is_new: bool = False
    source: str = "discovered"  # "discovered" or "predefined"
    
    def to_dict(self) -> dict:
        result = {
            "name": self.name,
            "description": self.description,
            "ticket_ids": self.ticket_ids,
            "ticket_count": self.ticket_count,
        }
        if self.confidence_scores:
            result["confidence_scores"] = self.confidence_scores
        if self.is_new:
            result["is_new"] = self.is_new
        if self.source != "discovered":
            result["source"] = self.source
        return result
    
    @property
    def avg_confidence(self) -> float:
        """Calculate average confidence score for this theme."""
        if not self.confidence_scores:
            return 0.0
        return sum(self.confidence_scores.values()) / len(self.confidence_scores)


@dataclass
class ClassificationResult:
    """Complete classification results."""
    
    themes: List[Theme]
    total_tickets: int
    analysis_notes: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    provider: str = ""
    model: str = ""
    quality_report: Optional[ClassificationQualityReport] = None
    input_ticket_ids: List[str] = field(default_factory=list)
    
    # Metadata for guided mode
    run_mode: str = "discovery"  # "discovery" or "guided"
    categories_input: Optional[str] = None  # Path to input categories file
    categories_predefined: int = 0  # Number of predefined categories used
    categories_new: int = 0  # Number of new categories discovered
    
    def to_dict(self) -> dict:
        result = {
            "themes": [t.to_dict() for t in self.themes],
            "total_tickets": self.total_tickets,
            "analysis_notes": self.analysis_notes,
            "timestamp": self.timestamp,
            "provider": self.provider,
            "model": self.model,
            "summary": {
                "theme_count": len(self.themes),
                "tickets_classified": sum(t.ticket_count for t in self.themes),
            }
        }
        
        # Add metadata
        result["metadata"] = {
            "run_mode": self.run_mode,
            "categories_predefined": self.categories_predefined,
            "categories_new": self.categories_new,
        }
        if self.categories_input:
            result["metadata"]["categories_input"] = self.categories_input
        
        # Add confidence statistics
        all_confidences = []
        for theme in self.themes:
            all_confidences.extend(theme.confidence_scores.values())
        
        if all_confidences:
            result["confidence_stats"] = {
                "mean": sum(all_confidences) / len(all_confidences),
                "min": min(all_confidences),
                "max": max(all_confidences),
                "count": len(all_confidences),
            }
        
        if self.quality_report:
            result["quality_metrics"] = self.quality_report.to_dict()
        
        return result
    
    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)
    
    @classmethod
    def from_json_file(cls, file_path: str) -> "ClassificationResult":
        """Load a ClassificationResult from a JSON file."""
        import json
        from pathlib import Path
        
        data = json.loads(Path(file_path).read_text())
        
        themes = []
        for t in data.get("themes", []):
            theme = Theme(
                name=t["name"],
                description=t.get("description", ""),
                ticket_ids=t.get("ticket_ids", []),
                ticket_count=t.get("ticket_count", len(t.get("ticket_ids", []))),
                confidence_scores=t.get("confidence_scores", {}),
                is_new=t.get("is_new", False),
                source=t.get("source", "discovered"),
            )
            themes.append(theme)
        
        metadata = data.get("metadata", {})
        
        return cls(
            themes=themes,
            total_tickets=data.get("total_tickets", 0),
            analysis_notes=data.get("analysis_notes", ""),
            timestamp=data.get("timestamp", ""),
            provider=data.get("provider", ""),
            model=data.get("model", ""),
            run_mode=metadata.get("run_mode", "discovery"),
            categories_input=metadata.get("categories_input"),
            categories_predefined=metadata.get("categories_predefined", 0),
            categories_new=metadata.get("categories_new", 0),
        )


class TicketClassificationAgent:
    """
    LLM-powered agent for classifying tickets into themes.
    
    Supports Ollama, OpenAI, and Claude backends.
    """
    
    # Batch size for processing large ticket sets
    BATCH_SIZE = 50
    
    def __init__(
        self,
        provider_type: ProviderType = ProviderType.OLLAMA,
        config: Optional[LLMConfig] = None,
        batch_size: int = BATCH_SIZE,
    ):
        """
        Initialize the classification agent.
        
        Args:
            provider_type: LLM provider to use (ollama, openai, claude)
            config: Optional LLM configuration
            batch_size: Number of tickets to process per batch
        """
        self.provider = create_provider(provider_type, config)
        self.text_processor = TextProcessor()
        self.batch_size = batch_size
        
        logger.info(f"Initialized {self.provider.provider_name} classification agent")
    
    def _prepare_tickets_text(self, tickets: List[Ticket]) -> str:
        """Format tickets for LLM prompt."""
        formatted = []
        for ticket in tickets:
            text = self.text_processor.combine_ticket_fields(
                ticket.ticket_id,
                ticket.summary,
                ticket.description,
            )
            formatted.append(text)
        return "\n\n---\n\n".join(formatted)
    
    def _parse_llm_response(self, response: str) -> Dict[str, Any]:
        """Parse JSON from LLM response, handling various formats."""
        # Try to extract JSON from response
        response = response.strip()
        
        # Handle markdown code blocks
        json_match = re.search(r'```(?:json)?\s*\n?([\s\S]*?)\n?```', response)
        if json_match:
            response = json_match.group(1).strip()
        
        # Try parsing directly
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass
        
        # Try to find JSON object in response
        json_start = response.find('{')
        json_end = response.rfind('}') + 1
        
        if json_start != -1 and json_end > json_start:
            json_str = response[json_start:json_end]
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                # Try to fix common JSON issues
                json_str = self._fix_json(json_str)
                try:
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    pass
        
        # Last resort: try to fix entire response
        response = self._fix_json(response)
        
        try:
            return json.loads(response)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM response as JSON: {e}")
            logger.debug(f"Response was: {response[:500]}...")
            # Return empty themes instead of failing
            logger.warning("Returning empty themes due to JSON parse failure")
            return {"themes": [], "analysis_notes": "JSON parse failed"}
    
    def _fix_json(self, json_str: str) -> str:
        """Attempt to fix common JSON formatting issues."""
        # Replace single quotes with double quotes
        json_str = json_str.replace("'", '"')
        # Remove trailing commas
        json_str = re.sub(r',\s*}', '}', json_str)
        json_str = re.sub(r',\s*]', ']', json_str)
        # Fix unquoted keys
        json_str = re.sub(r'(\w+)(?=\s*:)', r'"\1"', json_str)
        # Remove control characters
        json_str = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', json_str)
        # Try to close unclosed brackets
        open_braces = json_str.count('{') - json_str.count('}')
        open_brackets = json_str.count('[') - json_str.count(']')
        json_str += '}' * max(0, open_braces)
        json_str += ']' * max(0, open_brackets)
        return json_str
    
    def _create_themes_from_response(self, data: Any) -> List[Theme]:
        """Convert parsed JSON to Theme objects."""
        themes = []
        
        # Handle different response formats
        theme_list = []
        if isinstance(data, list):
            # LLM returned a list directly
            theme_list = data
        elif isinstance(data, dict):
            # Normal format: {"themes": [...]}
            theme_list = data.get("themes", [])
            # Also check for alternate keys
            if not theme_list and "categories" in data:
                theme_list = data.get("categories", [])
        
        for theme_data in theme_list:
            if not isinstance(theme_data, dict):
                logger.warning(f"Skipping non-dict theme data: {type(theme_data)}")
                continue
            
            theme = Theme(
                name=theme_data.get("name", "Unknown"),
                description=theme_data.get("description", ""),
                ticket_ids=theme_data.get("ticket_ids", []),
                ticket_count=theme_data.get("ticket_count", len(theme_data.get("ticket_ids", []))),
                confidence_scores=theme_data.get("confidence_scores", {}),
                is_new=theme_data.get("is_new", False),
                source=theme_data.get("source", "discovered"),
            )
            themes.append(theme)
        
        return themes
    
    def classify(
        self,
        tickets: List[Ticket],
        refine: bool = True,
        show_progress: bool = True,
        compute_metrics: bool = True,
    ) -> ClassificationResult:
        """
        Classify tickets into themes.
        
        Args:
            tickets: List of tickets to classify
            refine: Whether to run a refinement pass
            show_progress: Whether to show progress bar
            compute_metrics: Whether to compute quality metrics
            
        Returns:
            ClassificationResult with themes, metadata, and quality metrics
        """
        if not tickets:
            raise ValueError("No tickets provided for classification")
        
        logger.info(f"Classifying {len(tickets)} tickets using {self.provider.provider_name}")
        
        # Store input ticket IDs for metrics
        input_ticket_ids = [t.ticket_id for t in tickets]
        
        # For small datasets, classify all at once
        if len(tickets) <= self.batch_size:
            result = self._classify_batch(tickets, refine=refine)
        else:
            result = self._classify_large_dataset(tickets, refine=refine, show_progress=show_progress)
        
        result.provider = self.provider.provider_name
        result.model = self.provider.config.model
        result.input_ticket_ids = input_ticket_ids
        
        # Compute quality metrics
        if compute_metrics:
            logger.debug("Computing quality metrics")
            metrics_calculator = QualityMetrics(input_ticket_ids=input_ticket_ids)
            result.quality_report = metrics_calculator.calculate(
                themes=[t.to_dict() for t in result.themes],
                total_input_tickets=len(tickets),
            )
            logger.info(f"Quality score: {result.quality_report.overall_score:.2f} ({result.quality_report.quality_level.value})")
        
        return result
    
    def _classify_batch(
        self,
        tickets: List[Ticket],
        existing_themes: Optional[List[Theme]] = None,
        refine: bool = True,
    ) -> ClassificationResult:
        """Classify a single batch of tickets."""
        tickets_text = self._prepare_tickets_text(tickets)
        
        # Initial classification
        if existing_themes:
            themes_json = json.dumps([t.to_dict() for t in existing_themes], indent=2)
            prompt = BATCH_CLASSIFICATION_PROMPT.format(
                existing_themes=themes_json,
                tickets_text=tickets_text,
            )
        else:
            prompt = CLASSIFICATION_PROMPT_TEMPLATE.format(
                ticket_count=len(tickets),
                tickets_text=tickets_text,
            )
        
        logger.debug("Sending classification request to LLM")
        response = self.provider.generate_sync(prompt, SYSTEM_PROMPT)
        
        data = self._parse_llm_response(response)
        themes = self._create_themes_from_response(data)
        
        # Refinement pass
        if refine and not existing_themes:
            logger.debug("Running refinement pass")
            refined_prompt = REFINEMENT_PROMPT_TEMPLATE.format(
                current_classification=json.dumps(data, indent=2),
                tickets_text=tickets_text,
            )
            refined_response = self.provider.generate_sync(refined_prompt, SYSTEM_PROMPT)
            
            try:
                refined_data = self._parse_llm_response(refined_response)
                themes = self._create_themes_from_response(refined_data)
                data = refined_data
            except ValueError:
                logger.warning("Refinement failed, using initial classification")
        
        # Handle case where data might be a list
        analysis_notes = ""
        if isinstance(data, dict):
            analysis_notes = data.get("analysis_notes", "")
        
        return ClassificationResult(
            themes=themes,
            total_tickets=len(tickets),
            analysis_notes=analysis_notes,
        )
    
    def _classify_large_dataset(
        self,
        tickets: List[Ticket],
        refine: bool = True,
        show_progress: bool = True,
    ) -> ClassificationResult:
        """Classify a large dataset in batches."""
        all_themes: Dict[str, Theme] = {}
        
        # Split into batches
        batches = [
            tickets[i:i + self.batch_size]
            for i in range(0, len(tickets), self.batch_size)
        ]
        
        logger.info(f"Processing {len(batches)} batches")
        
        iterator = tqdm(batches, desc="Classifying batches") if show_progress else batches
        
        for i, batch in enumerate(iterator):
            existing = list(all_themes.values()) if all_themes else None
            
            # Only refine on first batch
            result = self._classify_batch(
                batch,
                existing_themes=existing,
                refine=refine and i == 0,
            )
            
            # Merge themes
            for theme in result.themes:
                if theme.name in all_themes:
                    existing_theme = all_themes[theme.name]
                    existing_theme.ticket_ids.extend(theme.ticket_ids)
                    existing_theme.ticket_count = len(existing_theme.ticket_ids)
                else:
                    all_themes[theme.name] = theme
        
        # Collect analysis notes
        notes = f"Processed {len(tickets)} tickets in {len(batches)} batches. "
        notes += f"Identified {len(all_themes)} themes."
        
        return ClassificationResult(
            themes=list(all_themes.values()),
            total_tickets=len(tickets),
            analysis_notes=notes,
        )
    
    def classify_from_csv(
        self,
        csv_path: str,
        refine: bool = True,
        show_progress: bool = True,
        compute_metrics: bool = True,
    ) -> ClassificationResult:
        """
        Load tickets from CSV and classify them.
        
        Args:
            csv_path: Path to the CSV file
            refine: Whether to run refinement pass
            show_progress: Whether to show progress
            compute_metrics: Whether to compute quality metrics
            
        Returns:
            ClassificationResult with quality metrics
        """
        loader = TicketDataLoader()
        tickets = loader.load_csv(csv_path)
        return self.classify(
            tickets,
            refine=refine,
            show_progress=show_progress,
            compute_metrics=compute_metrics,
        )

