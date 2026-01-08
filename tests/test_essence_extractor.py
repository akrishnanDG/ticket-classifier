"""Tests for the essence extractor module."""

import pytest
from unittest.mock import Mock, patch

from src.agent.essence_extractor import (
    TicketEssence,
    EssenceExtractor,
    ESSENCE_EXTRACTION_PROMPT,
)


class TestTicketEssence:
    """Tests for TicketEssence dataclass."""
    
    def test_essence_creation(self):
        """Test basic essence creation."""
        essence = TicketEssence(
            ticket_id="TEST-123",
            component="Authentication",
            sub_component="Login",
            issue_type="Bug",
            keywords=["login", "password", "error"],
            action="Fix login validation",
            context="Users cannot log in",
        )
        
        assert essence.ticket_id == "TEST-123"
        assert essence.component == "Authentication"
        assert essence.sub_component == "Login"
        assert essence.issue_type == "Bug"
        assert len(essence.keywords) == 3
        assert essence.action == "Fix login validation"
    
    def test_essence_to_dict(self):
        """Test essence serialization."""
        essence = TicketEssence(
            ticket_id="TEST-123",
            component="Authentication",
            sub_component="",
            issue_type="Bug",
            keywords=["login"],
            action="Fix bug",
            context="",
        )
        
        d = essence.to_dict()
        assert d["ticket_id"] == "TEST-123"
        assert d["component"] == "Authentication"
        assert d["issue_type"] == "Bug"
        assert d["keywords"] == ["login"]
        assert d["action"] == "Fix bug"
    
    def test_to_cluster_text(self):
        """Test cluster text generation."""
        essence = TicketEssence(
            ticket_id="TEST-123",
            component="Authentication",
            sub_component="",
            issue_type="Bug",
            keywords=["login", "validation"],
            action="Fix validation",
            context="",
        )
        
        text = essence.to_cluster_text()
        assert "Authentication" in text
        assert "Bug" in text
        assert "login" in text
        assert "validation" in text
        assert "Fix validation" in text


class TestEssenceExtractor:
    """Tests for EssenceExtractor class."""
    
    @pytest.fixture
    def mock_provider(self):
        """Create a mock LLM provider."""
        provider = Mock()
        provider.generate_sync = Mock(return_value='{"component": "Test", "issue_type": "Bug", "keywords": ["test"], "action": "Fix test"}')
        return provider
    
    def test_extractor_initialization(self, mock_provider):
        """Test extractor initialization."""
        extractor = EssenceExtractor(mock_provider)
        assert extractor.provider == mock_provider
        assert extractor.max_workers == 4
    
    def test_extract_essence_success(self, mock_provider):
        """Test successful essence extraction."""
        extractor = EssenceExtractor(mock_provider)
        
        essence = extractor.extract_essence(
            ticket_id="TEST-123",
            summary="Test ticket summary",
            description="Test description",
        )
        
        assert essence.ticket_id == "TEST-123"
        assert essence.component == "Test"
        assert essence.issue_type == "Bug"
        assert "test" in essence.keywords
    
    def test_extract_essence_llm_failure(self, mock_provider):
        """Test essence extraction when LLM fails."""
        mock_provider.generate_sync.side_effect = Exception("LLM error")
        extractor = EssenceExtractor(mock_provider)
        
        essence = extractor.extract_essence(
            ticket_id="TEST-123",
            summary="Test ticket summary with important keywords",
        )
        
        # Should return fallback essence
        assert essence.ticket_id == "TEST-123"
        assert essence.component == "General"
        assert essence.issue_type == "Unknown"
        # Should have extracted keywords from summary
        assert len(essence.keywords) > 0
    
    def test_extract_essence_malformed_json(self, mock_provider):
        """Test essence extraction with malformed JSON response."""
        mock_provider.generate_sync.return_value = "not valid json"
        extractor = EssenceExtractor(mock_provider)
        
        essence = extractor.extract_essence(
            ticket_id="TEST-123",
            summary="Test summary",
        )
        
        # Should return essence with defaults (empty dict parsed)
        assert essence.ticket_id == "TEST-123"
        assert essence.component == "Other"  # Default from data.get()
    
    def test_extract_batch(self, mock_provider):
        """Test batch extraction."""
        extractor = EssenceExtractor(mock_provider)
        
        tickets = [
            {"id": "TEST-1", "summary": "First ticket", "description": "Desc 1"},
            {"id": "TEST-2", "summary": "Second ticket", "description": "Desc 2"},
            {"id": "TEST-3", "summary": "Third ticket", "description": "Desc 3"},
        ]
        
        essences = extractor.extract_batch(tickets, show_progress=False)
        
        assert len(essences) == 3
        assert all(isinstance(e, TicketEssence) for e in essences)
    
    def test_description_truncation(self, mock_provider):
        """Test that long descriptions are truncated."""
        extractor = EssenceExtractor(mock_provider)
        
        long_description = "x" * 1000
        
        essence = extractor.extract_essence(
            ticket_id="TEST-123",
            summary="Test summary",
            description=long_description,
        )
        
        # Should have called provider
        mock_provider.generate_sync.assert_called_once()
        call_args = mock_provider.generate_sync.call_args[0][0]
        
        # Description should be truncated in the prompt
        assert "..." in call_args
        assert len(call_args) < len(long_description) + 500
    
    def test_fallback_keyword_extraction(self, mock_provider):
        """Test fallback keyword extraction."""
        mock_provider.generate_sync.side_effect = Exception("LLM error")
        extractor = EssenceExtractor(mock_provider)
        
        essence = extractor.extract_essence(
            ticket_id="TEST-123",
            summary="Authentication validation error with OAuth format",
        )
        
        # Should extract meaningful keywords
        keywords_lower = [k.lower() for k in essence.keywords]
        assert any(kw in keywords_lower for kw in ["authentication", "validation", "oauth", "error", "format"])


class TestPromptTemplate:
    """Tests for the prompt template."""
    
    def test_prompt_has_required_fields(self):
        """Test that prompt template has all required placeholders."""
        assert "{ticket_id}" in ESSENCE_EXTRACTION_PROMPT
        assert "{summary}" in ESSENCE_EXTRACTION_PROMPT
        assert "{description}" in ESSENCE_EXTRACTION_PROMPT
    
    def test_prompt_requests_json(self):
        """Test that prompt requests JSON output."""
        assert "JSON" in ESSENCE_EXTRACTION_PROMPT or "json" in ESSENCE_EXTRACTION_PROMPT
    
    def test_prompt_format_substitution(self):
        """Test that prompt can be formatted without errors."""
        formatted = ESSENCE_EXTRACTION_PROMPT.format(
            ticket_id="TEST-123",
            summary="Test summary",
            description="Test description",
        )
        
        assert "TEST-123" in formatted
        assert "Test summary" in formatted
        assert "Test description" in formatted

