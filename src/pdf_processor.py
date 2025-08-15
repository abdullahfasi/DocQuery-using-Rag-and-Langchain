"""
PDF Processing Module
Handles PDF loading, text extraction, and chunking with improved error handling.
"""

import fitz  # PyMuPDF
import logging
from typing import List, Optional, Tuple
from pathlib import Path
import re

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PDFProcessor:
    """Handles PDF processing operations with error handling and text cleaning."""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        Initialize PDF processor.
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def load_pdf(self, pdf_path: str) -> Optional[str]:
        """
        Load and extract text from PDF with error handling.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text or None if error occurs
        """
        try:
            if not Path(pdf_path).exists():
                logger.error(f"PDF file not found: {pdf_path}")
                return None
            
            doc = fitz.open(pdf_path)
            text = ""
            
            for page_num, page in enumerate(doc):
                try:
                    page_text = page.get_text()
                    if page_text.strip():
                        text += page_text + "\n"
                    logger.info(f"Processed page {page_num + 1}")
                except Exception as e:
                    logger.warning(f"Error processing page {page_num + 1}: {e}")
                    continue
            
            doc.close()
            
            if not text.strip():
                logger.warning("No text extracted from PDF")
                return None
            
            # Clean the text
            cleaned_text = self._clean_text(text)
            logger.info(f"Successfully extracted {len(cleaned_text)} characters from PDF")
            return cleaned_text
            
        except Exception as e:
            logger.error(f"Error loading PDF {pdf_path}: {e}")
            return None
    
    def _clean_text(self, text: str) -> str:
        """
        Clean extracted text by removing extra whitespace and normalizing.
        
        Args:
            text: Raw extracted text
            
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page numbers and headers/footers
        text = re.sub(r'\b\d+\s*$', '', text, flags=re.MULTILINE)
        
        # Normalize line breaks
        text = text.replace('\n', ' ').strip()
        
        return text
    
    def split_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks with improved logic.
        
        Args:
            text: Text to split
            
        Returns:
            List of text chunks
        """
        if not text:
            return []
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # If this is not the last chunk, try to break at a sentence boundary
            if end < len(text):
                # Look for sentence endings within the last 100 characters
                search_start = max(start, end - 100)
                sentence_end = text.rfind('.', search_start, end)
                if sentence_end > start:
                    end = sentence_end + 1
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position with overlap
            start = end - self.chunk_overlap
            if start >= len(text):
                break
        
        logger.info(f"Split text into {len(chunks)} chunks")
        return chunks
    
    def process_pdf(self, pdf_path: str) -> Tuple[Optional[str], List[str]]:
        """
        Complete PDF processing pipeline.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Tuple of (raw_text, chunks)
        """
        raw_text = self.load_pdf(pdf_path)
        if raw_text is None:
            return None, []
        
        chunks = self.split_text(raw_text)
        return raw_text, chunks


def load_pdf_simple(pdf_path: str) -> Optional[str]:
    """
    Simple PDF loading function for backward compatibility.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        Extracted text or None
    """
    processor = PDFProcessor()
    return processor.load_pdf(pdf_path)


def split_text_simple(text: str, chunk_size: int = 500) -> List[str]:
    """
    Simple text splitting function for backward compatibility.
    
    Args:
        text: Text to split
        chunk_size: Size of chunks
        
    Returns:
        List of text chunks
    """
    processor = PDFProcessor(chunk_size=chunk_size)
    return processor.split_text(text) 