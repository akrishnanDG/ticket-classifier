"""Text preprocessing utilities for ticket data."""

import re
import html
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class ProcessedText:
    """Container for processed text with metadata."""
    
    original: str
    cleaned: str
    tokens: List[str]
    key_phrases: List[str]


class TextProcessor:
    """
    Text preprocessing utility for cleaning and normalizing ticket text.
    
    Implements best practices for text processing:
    - HTML entity decoding
    - URL removal/normalization
    - Email masking
    - Code block handling
    - Whitespace normalization
    - Stop word removal (optional)
    """
    
    # Common patterns
    URL_PATTERN = re.compile(
        r'https?://\S+|www\.\S+',
        re.IGNORECASE
    )
    EMAIL_PATTERN = re.compile(
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    )
    CODE_BLOCK_PATTERN = re.compile(
        r'```[\s\S]*?```|`[^`]+`',
        re.MULTILINE
    )
    JIRA_TICKET_PATTERN = re.compile(
        r'\b[A-Z]{2,10}-\d+\b'
    )
    FILE_PATH_PATTERN = re.compile(
        r'(?:/[\w.-]+)+/?|\b[\w.-]+\.[a-z]{2,4}\b',
        re.IGNORECASE
    )
    SPECIAL_CHARS_PATTERN = re.compile(
        r'[^\w\s.,!?;:\'"()-]'
    )
    MULTIPLE_SPACES_PATTERN = re.compile(r'\s+')
    MULTIPLE_NEWLINES_PATTERN = re.compile(r'\n{3,}')
    
    def __init__(
        self,
        remove_urls: bool = True,
        mask_emails: bool = True,
        remove_code_blocks: bool = False,
        preserve_ticket_ids: bool = True,
        lowercase: bool = False,
        remove_special_chars: bool = False,
    ):
        """
        Initialize the text processor.
        
        Args:
            remove_urls: Whether to remove URLs from text
            mask_emails: Whether to mask email addresses
            remove_code_blocks: Whether to remove code blocks
            preserve_ticket_ids: Whether to preserve JIRA-style ticket IDs
            lowercase: Whether to convert text to lowercase
            remove_special_chars: Whether to remove special characters
        """
        self.remove_urls = remove_urls
        self.mask_emails = mask_emails
        self.remove_code_blocks = remove_code_blocks
        self.preserve_ticket_ids = preserve_ticket_ids
        self.lowercase = lowercase
        self.remove_special_chars = remove_special_chars
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text using configured options.
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned and normalized text
        """
        if not text or not isinstance(text, str):
            return ""
        
        # Decode HTML entities
        text = html.unescape(text)
        
        # Preserve ticket IDs before other processing
        ticket_ids = []
        if self.preserve_ticket_ids:
            ticket_ids = self.JIRA_TICKET_PATTERN.findall(text)
        
        # Remove code blocks if configured
        if self.remove_code_blocks:
            text = self.CODE_BLOCK_PATTERN.sub(' [CODE] ', text)
        
        # Handle URLs
        if self.remove_urls:
            text = self.URL_PATTERN.sub(' [URL] ', text)
        
        # Handle emails
        if self.mask_emails:
            text = self.EMAIL_PATTERN.sub(' [EMAIL] ', text)
        
        # Remove special characters if configured
        if self.remove_special_chars:
            text = self.SPECIAL_CHARS_PATTERN.sub(' ', text)
        
        # Normalize whitespace
        text = self.MULTIPLE_SPACES_PATTERN.sub(' ', text)
        text = self.MULTIPLE_NEWLINES_PATTERN.sub('\n\n', text)
        
        # Convert to lowercase if configured
        if self.lowercase:
            text = text.lower()
        
        return text.strip()
    
    def extract_key_phrases(self, text: str) -> List[str]:
        """
        Extract key phrases from text using simple heuristics.
        
        Args:
            text: Text to extract phrases from
            
        Returns:
            List of key phrases
        """
        phrases = []
        
        # Extract quoted phrases
        quoted = re.findall(r'"([^"]+)"', text)
        phrases.extend(quoted)
        
        # Extract capitalized phrases (potential proper nouns/entities)
        capitalized = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', text)
        phrases.extend(capitalized)
        
        # Extract ticket IDs
        ticket_ids = self.JIRA_TICKET_PATTERN.findall(text)
        phrases.extend(ticket_ids)
        
        return list(set(phrases))
    
    def tokenize(self, text: str) -> List[str]:
        """
        Simple tokenization of text.
        
        Args:
            text: Text to tokenize
            
        Returns:
            List of tokens
        """
        # Simple word tokenization
        tokens = re.findall(r'\b\w+\b', text.lower())
        return tokens
    
    def process(self, text: str) -> ProcessedText:
        """
        Full text processing pipeline.
        
        Args:
            text: Raw text to process
            
        Returns:
            ProcessedText object with cleaned text and metadata
        """
        cleaned = self.clean_text(text)
        tokens = self.tokenize(cleaned)
        key_phrases = self.extract_key_phrases(text)  # Use original for phrase extraction
        
        return ProcessedText(
            original=text,
            cleaned=cleaned,
            tokens=tokens,
            key_phrases=key_phrases,
        )
    
    def combine_ticket_fields(
        self,
        ticket_id: str,
        summary: str,
        description: Optional[str] = None,
    ) -> str:
        """
        Combine ticket fields into a single coherent text for analysis.
        
        Args:
            ticket_id: The ticket identifier
            summary: The ticket summary/title
            description: Optional detailed description
            
        Returns:
            Combined and formatted text
        """
        parts = [f"[{ticket_id}]", f"Summary: {self.clean_text(summary)}"]
        
        if description:
            cleaned_desc = self.clean_text(description)
            # Truncate to first 500 chars for faster processing
            if len(cleaned_desc) > 500:
                cleaned_desc = cleaned_desc[:500] + "..."
            parts.append(f"Description: {cleaned_desc}")
        
        return "\n".join(parts)

