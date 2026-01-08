"""Data loading utilities for ticket CSV files."""

import csv
from pathlib import Path
from typing import List, Optional, Iterator, Union
from dataclasses import dataclass

import pandas as pd
from loguru import logger


@dataclass
class Ticket:
    """Represents a single ticket."""
    
    ticket_id: str
    summary: str
    description: Optional[str] = None
    
    def to_dict(self) -> dict:
        """Convert ticket to dictionary."""
        return {
            "ticket_id": self.ticket_id,
            "summary": self.summary,
            "description": self.description or "",
        }
    
    def __repr__(self) -> str:
        return f"Ticket(id={self.ticket_id}, summary={self.summary[:50]}...)"


class TicketDataLoader:
    """
    Loader for ticket data from CSV files.
    
    Supports flexible column mapping and handles various CSV formats.
    """
    
    # Common column name variations
    ID_COLUMNS = ["ticket_id", "id", "key", "issue_key", "ticket_key", "issue_id"]
    SUMMARY_COLUMNS = ["summary", "title", "subject", "name", "issue_summary"]
    DESCRIPTION_COLUMNS = ["description", "desc", "body", "content", "details", "issue_description"]
    
    def __init__(
        self,
        id_column: Optional[str] = None,
        summary_column: Optional[str] = None,
        description_column: Optional[str] = None,
    ):
        """
        Initialize the data loader.
        
        Args:
            id_column: Explicit column name for ticket ID
            summary_column: Explicit column name for summary
            description_column: Explicit column name for description
        """
        self.id_column = id_column
        self.summary_column = summary_column
        self.description_column = description_column
    
    def _find_column(self, df: pd.DataFrame, candidates: List[str], explicit: Optional[str] = None) -> Optional[str]:
        """Find matching column from candidates."""
        if explicit and explicit in df.columns:
            return explicit
        
        # Case-insensitive search
        df_columns_lower = {col.lower(): col for col in df.columns}
        
        for candidate in candidates:
            if candidate.lower() in df_columns_lower:
                return df_columns_lower[candidate.lower()]
        
        return None
    
    def load_csv(self, file_path: Union[str, Path]) -> List[Ticket]:
        """
        Load tickets from a CSV file.
        
        Args:
            file_path: Path to the CSV file
            
        Returns:
            List of Ticket objects
            
        Raises:
            FileNotFoundError: If the file doesn't exist
            ValueError: If required columns cannot be found
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"CSV file not found: {file_path}")
        
        logger.info(f"Loading tickets from {file_path}")
        
        # Read CSV with pandas for robust handling
        df = pd.read_csv(file_path, encoding='utf-8', dtype=str)
        df = df.fillna("")
        
        logger.debug(f"Found columns: {list(df.columns)}")
        
        # Find column mappings
        id_col = self._find_column(df, self.ID_COLUMNS, self.id_column)
        summary_col = self._find_column(df, self.SUMMARY_COLUMNS, self.summary_column)
        desc_col = self._find_column(df, self.DESCRIPTION_COLUMNS, self.description_column)
        
        if not id_col:
            raise ValueError(
                f"Could not find ticket ID column. "
                f"Available columns: {list(df.columns)}. "
                f"Expected one of: {self.ID_COLUMNS}"
            )
        
        if not summary_col:
            raise ValueError(
                f"Could not find summary column. "
                f"Available columns: {list(df.columns)}. "
                f"Expected one of: {self.SUMMARY_COLUMNS}"
            )
        
        logger.info(f"Using columns - ID: {id_col}, Summary: {summary_col}, Description: {desc_col or 'None'}")
        
        tickets = []
        for _, row in df.iterrows():
            ticket = Ticket(
                ticket_id=str(row[id_col]).strip(),
                summary=str(row[summary_col]).strip(),
                description=str(row[desc_col]).strip() if desc_col else None,
            )
            tickets.append(ticket)
        
        logger.info(f"Loaded {len(tickets)} tickets")
        return tickets
    
    def load_csv_streaming(self, file_path: Union[str, Path], chunk_size: int = 100) -> Iterator[List[Ticket]]:
        """
        Load tickets from a large CSV file in chunks.
        
        Args:
            file_path: Path to the CSV file
            chunk_size: Number of tickets per chunk
            
        Yields:
            Lists of Ticket objects
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"CSV file not found: {file_path}")
        
        logger.info(f"Streaming tickets from {file_path} in chunks of {chunk_size}")
        
        # First pass to determine columns
        df_sample = pd.read_csv(file_path, nrows=1, encoding='utf-8', dtype=str)
        
        id_col = self._find_column(df_sample, self.ID_COLUMNS, self.id_column)
        summary_col = self._find_column(df_sample, self.SUMMARY_COLUMNS, self.summary_column)
        desc_col = self._find_column(df_sample, self.DESCRIPTION_COLUMNS, self.description_column)
        
        if not id_col or not summary_col:
            raise ValueError("Could not find required columns (ticket_id and summary)")
        
        # Stream in chunks
        for chunk in pd.read_csv(file_path, chunksize=chunk_size, encoding='utf-8', dtype=str):
            chunk = chunk.fillna("")
            tickets = []
            
            for _, row in chunk.iterrows():
                ticket = Ticket(
                    ticket_id=str(row[id_col]).strip(),
                    summary=str(row[summary_col]).strip(),
                    description=str(row[desc_col]).strip() if desc_col else None,
                )
                tickets.append(ticket)
            
            yield tickets
    
    @classmethod
    def validate_csv(cls, file_path: Union[str, Path]) -> dict:
        """
        Validate a CSV file and return detailed information about it.
        
        Args:
            file_path: Path to the CSV file
            
        Returns:
            Dictionary with validation results including:
            - valid: bool
            - row_count: int
            - columns: list
            - detected_columns: dict with id, summary, description mappings
            - warnings: list of non-fatal issues
            - errors: list of fatal issues
        """
        file_path = Path(file_path)
        
        result = {
            "valid": False,
            "row_count": 0,
            "columns": [],
            "detected_columns": {},
            "warnings": [],
            "errors": [],
            "sample_rows": [],
        }
        
        # Check file exists
        if not file_path.exists():
            result["errors"].append(f"File not found: {file_path}")
            return result
        
        # Check file extension
        if file_path.suffix.lower() not in ['.csv', '.tsv', '.txt']:
            result["warnings"].append(f"Unusual file extension: {file_path.suffix}")
        
        # Check file size
        file_size = file_path.stat().st_size
        if file_size == 0:
            result["errors"].append("File is empty")
            return result
        if file_size > 100 * 1024 * 1024:  # 100MB
            result["warnings"].append(f"Large file ({file_size / 1024 / 1024:.1f}MB) - consider streaming")
        
        try:
            # Try to read with different encodings
            encodings = ['utf-8', 'latin-1', 'cp1252']
            df = None
            
            for encoding in encodings:
                try:
                    df = pd.read_csv(file_path, encoding=encoding, dtype=str)
                    break
                except UnicodeDecodeError:
                    continue
            
            if df is None:
                result["errors"].append("Could not decode file with common encodings (utf-8, latin-1, cp1252)")
                return result
            
            result["columns"] = list(df.columns)
            result["row_count"] = len(df)
            
            # Check for required columns
            loader = cls()
            df_columns_lower = {col.lower(): col for col in df.columns}
            
            id_col = None
            for candidate in cls.ID_COLUMNS:
                if candidate.lower() in df_columns_lower:
                    id_col = df_columns_lower[candidate.lower()]
                    break
            
            summary_col = None
            for candidate in cls.SUMMARY_COLUMNS:
                if candidate.lower() in df_columns_lower:
                    summary_col = df_columns_lower[candidate.lower()]
                    break
            
            desc_col = None
            for candidate in cls.DESCRIPTION_COLUMNS:
                if candidate.lower() in df_columns_lower:
                    desc_col = df_columns_lower[candidate.lower()]
                    break
            
            result["detected_columns"] = {
                "id": id_col,
                "summary": summary_col,
                "description": desc_col,
            }
            
            if not id_col:
                result["errors"].append(
                    f"No ticket ID column found. Expected one of: {cls.ID_COLUMNS}"
                )
            
            if not summary_col:
                result["errors"].append(
                    f"No summary column found. Expected one of: {cls.SUMMARY_COLUMNS}"
                )
            
            if not desc_col:
                result["warnings"].append(
                    "No description column found - classification will use summary only"
                )
            
            # Check for empty values
            if id_col and df[id_col].isna().sum() > 0:
                result["warnings"].append(
                    f"{df[id_col].isna().sum()} rows have empty ticket IDs"
                )
            
            if summary_col and df[summary_col].isna().sum() > 0:
                result["warnings"].append(
                    f"{df[summary_col].isna().sum()} rows have empty summaries"
                )
            
            # Check for duplicates
            if id_col:
                duplicates = df[id_col].duplicated().sum()
                if duplicates > 0:
                    result["warnings"].append(f"{duplicates} duplicate ticket IDs found")
            
            # Get sample rows
            if len(df) > 0:
                sample_df = df.head(3).fillna("")
                for _, row in sample_df.iterrows():
                    sample = {}
                    if id_col:
                        sample["id"] = str(row[id_col])[:50]
                    if summary_col:
                        sample["summary"] = str(row[summary_col])[:100]
                    if desc_col:
                        sample["description"] = str(row[desc_col])[:100] + "..." if len(str(row[desc_col])) > 100 else str(row[desc_col])
                    result["sample_rows"].append(sample)
            
            # Mark as valid if no errors
            result["valid"] = len(result["errors"]) == 0
            
        except pd.errors.EmptyDataError:
            result["errors"].append("File contains no data")
        except pd.errors.ParserError as e:
            result["errors"].append(f"CSV parsing error: {e}")
        except Exception as e:
            result["errors"].append(f"Unexpected error: {e}")
        
        return result

