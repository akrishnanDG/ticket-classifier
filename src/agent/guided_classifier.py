"""Guided ticket classification with predefined categories and evolution."""

import json
from typing import List, Optional, Dict, Any
from pathlib import Path

from loguru import logger
from tqdm import tqdm

from ..llm_providers import LLMProvider, create_provider, ProviderType, LLMConfig
from ..utils import TextProcessor, TicketDataLoader, Ticket
from ..metrics import QualityMetrics
from .classifier import Theme, ClassificationResult
from .prompts import (
    GUIDED_SYSTEM_PROMPT,
    GUIDED_CLASSIFICATION_PROMPT,
    DISCOVER_NEW_CATEGORIES_PROMPT,
    GUIDED_REFINEMENT_PROMPT,
)


class GuidedClassificationAgent:
    """
    LLM-powered agent for classifying tickets into predefined categories.
    
    Features:
    - Classifies tickets into existing categories from a previous run
    - Discovers new categories for unmatched tickets
    - Provides confidence scores for all assignments
    - Output format matches input format for chaining runs
    """
    
    BATCH_SIZE = 50
    DEFAULT_CONFIDENCE_THRESHOLD = 0.5
    
    def __init__(
        self,
        provider_type: ProviderType = ProviderType.OLLAMA,
        config: Optional[LLMConfig] = None,
        batch_size: int = BATCH_SIZE,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        allow_new_categories: bool = True,
    ):
        """
        Initialize the guided classification agent.
        
        Args:
            provider_type: LLM provider to use
            config: Optional LLM configuration
            batch_size: Number of tickets per batch
            confidence_threshold: Minimum confidence to assign to existing category
            allow_new_categories: Whether to create new categories for unmatched tickets
        """
        self.provider = create_provider(provider_type, config)
        self.text_processor = TextProcessor()
        self.batch_size = batch_size
        self.confidence_threshold = confidence_threshold
        self.allow_new_categories = allow_new_categories
        
        logger.info(f"Initialized guided classifier with {self.provider.provider_name}")
    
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
        """Parse JSON from LLM response."""
        import re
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
        
        # Try to find JSON object
        json_start = response.find('{')
        json_end = response.rfind('}') + 1
        
        if json_start != -1 and json_end > json_start:
            try:
                return json.loads(response[json_start:json_end])
            except json.JSONDecodeError:
                pass
        
        # Fix common issues
        response = response.replace("'", '"')
        response = re.sub(r',\s*}', '}', response)
        response = re.sub(r',\s*]', ']', response)
        
        try:
            return json.loads(response)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM response: {e}")
            raise ValueError(f"Could not parse LLM response as JSON: {e}")
    
    def load_categories(self, categories_path: str) -> List[Theme]:
        """
        Load predefined categories from a previous classification result.
        
        Args:
            categories_path: Path to JSON file from previous run
            
        Returns:
            List of Theme objects to use as predefined categories
        """
        result = ClassificationResult.from_json_file(categories_path)
        logger.info(f"Loaded {len(result.themes)} predefined categories from {categories_path}")
        return result.themes
    
    def classify(
        self,
        tickets: List[Ticket],
        predefined_categories: List[Theme],
        categories_path: Optional[str] = None,
        refine: bool = True,
        show_progress: bool = True,
        compute_metrics: bool = True,
    ) -> ClassificationResult:
        """
        Classify tickets using predefined categories with optional new category discovery.
        
        Args:
            tickets: List of tickets to classify
            predefined_categories: Categories to classify into
            categories_path: Optional path to categories file (for metadata)
            refine: Whether to run refinement pass
            show_progress: Whether to show progress
            compute_metrics: Whether to compute quality metrics
            
        Returns:
            ClassificationResult with classifications and new categories
        """
        if not tickets:
            raise ValueError("No tickets provided for classification")
        
        if not predefined_categories:
            raise ValueError("No predefined categories provided")
        
        logger.info(
            f"Classifying {len(tickets)} tickets into {len(predefined_categories)} "
            f"predefined categories using {self.provider.provider_name}"
        )
        
        input_ticket_ids = [t.ticket_id for t in tickets]
        
        # Process in batches if needed
        if len(tickets) <= self.batch_size:
            classifications, unmatched = self._classify_batch(
                tickets, predefined_categories
            )
        else:
            classifications, unmatched = self._classify_large_dataset(
                tickets, predefined_categories, show_progress
            )
        
        # Build theme results from classifications
        theme_map: Dict[str, Theme] = {}
        
        # Initialize with predefined categories
        for cat in predefined_categories:
            theme_map[cat.name] = Theme(
                name=cat.name,
                description=cat.description,
                ticket_ids=[],
                ticket_count=0,
                confidence_scores={},
                is_new=False,
                source="predefined",
            )
        
        # Assign classified tickets
        for classification in classifications:
            cat_name = classification["assigned_category"]
            if cat_name and cat_name in theme_map:
                theme = theme_map[cat_name]
                theme.ticket_ids.append(classification["ticket_id"])
                theme.confidence_scores[classification["ticket_id"]] = classification["confidence"]
                theme.ticket_count = len(theme.ticket_ids)
        
        # Discover new categories for unmatched tickets
        new_categories = []
        if unmatched and self.allow_new_categories:
            logger.info(f"Discovering new categories for {len(unmatched)} unmatched tickets")
            unmatched_tickets = [t for t in tickets if t.ticket_id in unmatched]
            new_categories = self._discover_new_categories(
                unmatched_tickets, predefined_categories
            )
            
            for new_cat in new_categories:
                theme_map[new_cat.name] = new_cat
        
        # Filter out empty predefined categories and collect results
        final_themes = [t for t in theme_map.values() if t.ticket_count > 0]
        
        # Count predefined vs new
        predefined_count = sum(1 for t in final_themes if not t.is_new)
        new_count = sum(1 for t in final_themes if t.is_new)
        
        # Build notes
        notes = f"Classified {len(tickets)} tickets. "
        notes += f"Used {predefined_count} predefined categories. "
        if new_count > 0:
            notes += f"Discovered {new_count} new categories. "
        if unmatched and not self.allow_new_categories:
            notes += f"{len(unmatched)} tickets could not be classified."
        
        result = ClassificationResult(
            themes=final_themes,
            total_tickets=len(tickets),
            analysis_notes=notes,
            run_mode="guided",
            categories_input=categories_path,
            categories_predefined=predefined_count,
            categories_new=new_count,
            input_ticket_ids=input_ticket_ids,
        )
        
        result.provider = self.provider.provider_name
        result.model = self.provider.config.model
        
        # Compute quality metrics
        if compute_metrics:
            logger.debug("Computing quality metrics")
            metrics_calculator = QualityMetrics(input_ticket_ids=input_ticket_ids)
            result.quality_report = metrics_calculator.calculate(
                themes=[t.to_dict() for t in result.themes],
                total_input_tickets=len(tickets),
            )
        
        return result
    
    def _classify_batch(
        self,
        tickets: List[Ticket],
        predefined_categories: List[Theme],
    ) -> tuple[List[Dict], List[str]]:
        """
        Classify a batch of tickets into predefined categories.
        
        Returns:
            Tuple of (classifications list, unmatched ticket IDs)
        """
        tickets_text = self._prepare_tickets_text(tickets)
        
        # Format categories for prompt
        categories_json = json.dumps([
            {"name": c.name, "description": c.description}
            for c in predefined_categories
        ], indent=2)
        
        prompt = GUIDED_CLASSIFICATION_PROMPT.format(
            categories_json=categories_json,
            tickets_text=tickets_text,
        )
        
        logger.debug("Sending guided classification request to LLM")
        response = self.provider.generate_sync(prompt, GUIDED_SYSTEM_PROMPT)
        
        data = self._parse_llm_response(response)
        
        classifications = data.get("classifications", [])
        unmatched = data.get("unmatched_tickets", [])
        
        # Also check for low confidence assignments
        for c in classifications:
            if c.get("confidence", 0) < self.confidence_threshold:
                if c["ticket_id"] not in unmatched:
                    unmatched.append(c["ticket_id"])
                c["assigned_category"] = None
        
        return classifications, unmatched
    
    def _classify_large_dataset(
        self,
        tickets: List[Ticket],
        predefined_categories: List[Theme],
        show_progress: bool = True,
    ) -> tuple[List[Dict], List[str]]:
        """Classify large dataset in batches."""
        all_classifications = []
        all_unmatched = []
        
        batches = [
            tickets[i:i + self.batch_size]
            for i in range(0, len(tickets), self.batch_size)
        ]
        
        logger.info(f"Processing {len(batches)} batches")
        iterator = tqdm(batches, desc="Classifying batches") if show_progress else batches
        
        for batch in iterator:
            classifications, unmatched = self._classify_batch(batch, predefined_categories)
            all_classifications.extend(classifications)
            all_unmatched.extend(unmatched)
        
        return all_classifications, all_unmatched
    
    def _discover_new_categories(
        self,
        unmatched_tickets: List[Ticket],
        existing_categories: List[Theme],
    ) -> List[Theme]:
        """
        Discover new categories for unmatched tickets.
        
        Args:
            unmatched_tickets: Tickets that didn't fit existing categories
            existing_categories: Current predefined categories
            
        Returns:
            List of newly discovered Theme objects
        """
        if not unmatched_tickets:
            return []
        
        tickets_text = self._prepare_tickets_text(unmatched_tickets)
        existing_cats = ", ".join([c.name for c in existing_categories])
        
        prompt = DISCOVER_NEW_CATEGORIES_PROMPT.format(
            existing_categories=existing_cats,
            unmatched_tickets_text=tickets_text,
        )
        
        logger.debug("Sending new category discovery request to LLM")
        response = self.provider.generate_sync(prompt, GUIDED_SYSTEM_PROMPT)
        
        data = self._parse_llm_response(response)
        
        new_themes = []
        for theme_data in data.get("new_themes", []):
            theme = Theme(
                name=theme_data.get("name", "Unknown"),
                description=theme_data.get("description", ""),
                ticket_ids=theme_data.get("ticket_ids", []),
                ticket_count=theme_data.get("ticket_count", len(theme_data.get("ticket_ids", []))),
                confidence_scores=theme_data.get("confidence_scores", {}),
                is_new=True,
                source="discovered",
            )
            new_themes.append(theme)
        
        return new_themes
    
    def classify_from_csv(
        self,
        csv_path: str,
        categories_path: str,
        refine: bool = True,
        show_progress: bool = True,
        compute_metrics: bool = True,
    ) -> ClassificationResult:
        """
        Load tickets from CSV and classify using predefined categories.
        
        Args:
            csv_path: Path to CSV file with tickets
            categories_path: Path to JSON file with predefined categories
            refine: Whether to run refinement
            show_progress: Whether to show progress
            compute_metrics: Whether to compute quality metrics
            
        Returns:
            ClassificationResult
        """
        # Load tickets
        loader = TicketDataLoader()
        tickets = loader.load_csv(csv_path)
        
        # Load predefined categories
        predefined = self.load_categories(categories_path)
        
        return self.classify(
            tickets=tickets,
            predefined_categories=predefined,
            categories_path=categories_path,
            refine=refine,
            show_progress=show_progress,
            compute_metrics=compute_metrics,
        )

