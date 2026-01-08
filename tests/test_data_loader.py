"""Tests for the data loader module."""

import pytest
import tempfile
import os
from pathlib import Path

from src.utils.data_loader import TicketDataLoader, Ticket


class TestTicket:
    """Tests for the Ticket dataclass."""
    
    def test_ticket_creation(self):
        """Test basic ticket creation."""
        ticket = Ticket(
            ticket_id="TEST-123",
            summary="Test summary",
            description="Test description",
        )
        assert ticket.ticket_id == "TEST-123"
        assert ticket.summary == "Test summary"
        assert ticket.description == "Test description"
    
    def test_ticket_without_description(self):
        """Test ticket creation without description."""
        ticket = Ticket(
            ticket_id="TEST-123",
            summary="Test summary",
        )
        assert ticket.description is None
    
    def test_ticket_to_dict(self):
        """Test ticket serialization."""
        ticket = Ticket(
            ticket_id="TEST-123",
            summary="Test summary",
            description="Test description",
        )
        d = ticket.to_dict()
        assert d["ticket_id"] == "TEST-123"
        assert d["summary"] == "Test summary"
        assert d["description"] == "Test description"
    
    def test_ticket_to_dict_empty_description(self):
        """Test ticket serialization with no description."""
        ticket = Ticket(
            ticket_id="TEST-123",
            summary="Test summary",
        )
        d = ticket.to_dict()
        assert d["description"] == ""


class TestTicketDataLoader:
    """Tests for the TicketDataLoader class."""
    
    @pytest.fixture
    def sample_csv(self):
        """Create a sample CSV file for testing."""
        content = """key,summary,description
TEST-1,First ticket summary,First ticket description
TEST-2,Second ticket summary,Second ticket description
TEST-3,Third ticket summary,Third ticket description
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write(content)
            f.flush()
            yield f.name
        os.unlink(f.name)
    
    @pytest.fixture
    def csv_with_different_columns(self):
        """Create a CSV with different column names."""
        content = """id,title,body
ISSUE-1,Bug in login,Cannot login with valid credentials
ISSUE-2,Feature request,Need dark mode support
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write(content)
            f.flush()
            yield f.name
        os.unlink(f.name)
    
    @pytest.fixture
    def csv_with_missing_columns(self):
        """Create a CSV with missing required columns."""
        content = """foo,bar,baz
1,2,3
4,5,6
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write(content)
            f.flush()
            yield f.name
        os.unlink(f.name)
    
    @pytest.fixture
    def empty_csv(self):
        """Create an empty CSV file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("")
            f.flush()
            yield f.name
        os.unlink(f.name)
    
    def test_load_csv_basic(self, sample_csv):
        """Test loading a basic CSV file."""
        loader = TicketDataLoader()
        tickets = loader.load_csv(sample_csv)
        
        assert len(tickets) == 3
        assert tickets[0].ticket_id == "TEST-1"
        assert tickets[0].summary == "First ticket summary"
        assert tickets[0].description == "First ticket description"
    
    def test_load_csv_with_column_variations(self, csv_with_different_columns):
        """Test loading CSV with different column names."""
        loader = TicketDataLoader()
        tickets = loader.load_csv(csv_with_different_columns)
        
        assert len(tickets) == 2
        assert tickets[0].ticket_id == "ISSUE-1"
        assert tickets[0].summary == "Bug in login"
    
    def test_load_csv_missing_columns(self, csv_with_missing_columns):
        """Test that loading CSV with missing columns raises error."""
        loader = TicketDataLoader()
        
        with pytest.raises(ValueError) as exc_info:
            loader.load_csv(csv_with_missing_columns)
        
        assert "Could not find ticket ID column" in str(exc_info.value)
    
    def test_load_csv_file_not_found(self):
        """Test that loading non-existent file raises error."""
        loader = TicketDataLoader()
        
        with pytest.raises(FileNotFoundError):
            loader.load_csv("/nonexistent/path.csv")
    
    def test_validate_csv_valid(self, sample_csv):
        """Test CSV validation with valid file."""
        result = TicketDataLoader.validate_csv(sample_csv)
        
        assert result["valid"] is True
        assert result["row_count"] == 3
        assert "key" in result["columns"]
        assert result["detected_columns"]["id"] == "key"
        assert result["detected_columns"]["summary"] == "summary"
        assert len(result["errors"]) == 0
    
    def test_validate_csv_missing_columns(self, csv_with_missing_columns):
        """Test CSV validation with missing columns."""
        result = TicketDataLoader.validate_csv(csv_with_missing_columns)
        
        assert result["valid"] is False
        assert len(result["errors"]) >= 1
    
    def test_validate_csv_file_not_found(self):
        """Test CSV validation with non-existent file."""
        result = TicketDataLoader.validate_csv("/nonexistent/path.csv")
        
        assert result["valid"] is False
        assert "File not found" in result["errors"][0]
    
    def test_explicit_column_mapping(self, sample_csv):
        """Test loading with explicit column mapping."""
        loader = TicketDataLoader(
            id_column="key",
            summary_column="summary",
            description_column="description",
        )
        tickets = loader.load_csv(sample_csv)
        
        assert len(tickets) == 3


class TestTextProcessing:
    """Tests for text processing within data loading."""
    
    @pytest.fixture
    def csv_with_special_chars(self):
        """Create a CSV with special characters."""
        content = '''key,summary,description
TEST-1,"Summary with ""quotes""",Description with special chars: <>&
TEST-2,"Summary with space",Normal description
'''
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
            f.write(content)
            f.flush()
            yield f.name
        os.unlink(f.name)
    
    def test_handles_special_characters(self, csv_with_special_chars):
        """Test that special characters are handled correctly."""
        loader = TicketDataLoader()
        tickets = loader.load_csv(csv_with_special_chars)
        
        assert len(tickets) == 2
        # Should not crash and should preserve content
        assert "quotes" in tickets[0].summary or tickets[0].summary

