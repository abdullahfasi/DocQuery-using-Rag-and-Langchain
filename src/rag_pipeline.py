"""
RAG Pipeline Module
Orchestrates the entire RAG process from PDF processing to answer generation.
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
import hashlib

from .pdf_processor import PDFProcessor
from .embedding_manager import EmbeddingManager
from .qa_engine import QAEngine

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGPipeline:
    """Complete RAG pipeline for PDF question answering."""
    
    def __init__(self, 
                 embedding_model: str = 'all-MiniLM-L6-v2',
                 qa_model: str = "distilbert-base-cased-distilled-squad",
                 chunk_size: int = 500,
                 chunk_overlap: int = 50,
                 cache_dir: str = "cache",
                 device: str = "auto"):
        """
        Initialize RAG pipeline.
        
        Args:
            embedding_model: Name of the embedding model
            qa_model: Name of the QA model
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            cache_dir: Directory for caching
            device: Device to run models on
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        # Initialize components
        self.pdf_processor = PDFProcessor(chunk_size, chunk_overlap)
        self.embedding_manager = EmbeddingManager(embedding_model, str(cache_dir))
        self.qa_engine = QAEngine(qa_model, device)
        
        # Pipeline state
        self.current_pdf_hash = None
        self.current_index = None
        self.current_texts = []
        self.current_embeddings = None
        
        logger.info("RAG Pipeline initialized successfully")
    
    def process_pdf(self, pdf_path: str, force_reprocess: bool = False) -> bool:
        """
        Process a PDF file and create embeddings.
        
        Args:
            pdf_path: Path to the PDF file
            force_reprocess: Whether to reprocess even if cached
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Generate hash for caching
            pdf_hash = self._generate_pdf_hash(pdf_path)
            
            # Check if we can load from cache
            if not force_reprocess and self._load_from_cache(pdf_hash):
                logger.info("Loaded PDF from cache")
                return True
            
            # Process PDF
            logger.info(f"Processing PDF: {pdf_path}")
            raw_text, chunks = self.pdf_processor.process_pdf(pdf_path)
            
            if not chunks:
                logger.error("No text chunks extracted from PDF")
                return False
            
            # Create embeddings
            logger.info("Creating embeddings")
            embeddings = self.embedding_manager.embed_texts(chunks)
            
            # Create FAISS index
            logger.info("Creating FAISS index")
            index = self.embedding_manager.create_faiss_index(embeddings)
            
            if index is None:
                logger.error("Failed to create FAISS index")
                return False
            
            # Save to cache
            self.embedding_manager.save_index_and_metadata(index, chunks, embeddings, pdf_hash)
            
            # Update pipeline state
            self.current_pdf_hash = pdf_hash
            self.current_index = index
            self.current_texts = chunks
            self.current_embeddings = embeddings
            
            logger.info(f"Successfully processed PDF with {len(chunks)} chunks")
            return True
            
        except Exception as e:
            logger.error(f"Error processing PDF: {e}")
            return False
    
    def ask_question(self, question: str, top_k: int = 3) -> Dict[str, Any]:
        """
        Ask a question about the processed PDF.
        
        Args:
            question: The question to ask
            top_k: Number of top similar chunks to retrieve
            
        Returns:
            Dictionary with answer and metadata
        """
        if not self.current_index or not self.current_texts:
            return {
                'answer': '',
                'confidence': 0.0,
                'error': 'No PDF processed. Please process a PDF first.',
                'context': '',
                'sources': []
            }
        
        try:
            # Search for relevant chunks
            search_results = self.embedding_manager.search(
                question, self.current_index, self.current_texts, top_k
            )
            
            if not search_results:
                return {
                    'answer': '',
                    'confidence': 0.0,
                    'error': 'No relevant context found for the question.',
                    'context': '',
                    'sources': []
                }
            
            # Combine context from top results
            context = " ".join([text for text, _ in search_results])
            sources = [text[:200] + "..." if len(text) > 200 else text 
                      for text, _ in search_results]
            
            # Get answer from QA engine
            qa_result = self.qa_engine.ask_question(question, context)
            
            # Combine results
            result = {
                'answer': qa_result.get('answer', ''),
                'confidence': qa_result.get('confidence', 0.0),
                'context': context,
                'sources': sources,
                'search_scores': [score for _, score in search_results],
                'model_confidence': qa_result.get('model_confidence', 0.0),
                'context_length': len(context),
                'num_sources': len(sources)
            }
            
            # Add error if any
            if 'error' in qa_result:
                result['error'] = qa_result['error']
            
            return result
            
        except Exception as e:
            logger.error(f"Error asking question: {e}")
            return {
                'answer': '',
                'confidence': 0.0,
                'error': str(e),
                'context': '',
                'sources': []
            }
    
    def get_pipeline_info(self) -> Dict[str, Any]:
        """
        Get information about the current pipeline state.
        
        Returns:
            Dictionary with pipeline information
        """
        info = {
            'pdf_processed': self.current_pdf_hash is not None,
            'pdf_hash': self.current_pdf_hash,
            'num_chunks': len(self.current_texts),
            'index_info': self.embedding_manager.get_index_info(self.current_index),
            'embedding_model': self.embedding_manager.model_name,
            'qa_model': self.qa_engine.model_name,
            'chunk_size': self.chunk_size,
            'chunk_overlap': self.chunk_overlap
        }
        
        return info
    
    def _generate_pdf_hash(self, pdf_path: str) -> str:
        """Generate a hash for the PDF file for caching."""
        try:
            with open(pdf_path, 'rb') as f:
                content = f.read()
            return hashlib.md5(content).hexdigest()
        except Exception as e:
            logger.error(f"Error generating PDF hash: {e}")
            return str(Path(pdf_path).name)
    
    def _load_from_cache(self, pdf_hash: str) -> bool:
        """Load processed PDF from cache."""
        try:
            index, texts, embeddings = self.embedding_manager.load_index_and_metadata(pdf_hash)
            
            if index is not None and texts:
                self.current_pdf_hash = pdf_hash
                self.current_index = index
                self.current_texts = texts
                self.current_embeddings = embeddings
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error loading from cache: {e}")
            return False
    
    def clear_cache(self) -> bool:
        """Clear all cached data."""
        try:
            import shutil
            if self.cache_dir.exists():
                shutil.rmtree(self.cache_dir)
                self.cache_dir.mkdir(exist_ok=True)
            
            # Reset pipeline state
            self.current_pdf_hash = None
            self.current_index = None
            self.current_texts = []
            self.current_embeddings = None
            
            logger.info("Cache cleared successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error clearing cache: {e}")
            return False


# Convenience functions for simple usage
def create_rag_pipeline(**kwargs) -> RAGPipeline:
    """Create a RAG pipeline with default settings."""
    return RAGPipeline(**kwargs)


def process_and_ask(pdf_path: str, question: str, **kwargs) -> Dict[str, Any]:
    """
    Process a PDF and ask a question in one step.
    
    Args:
        pdf_path: Path to the PDF file
        question: Question to ask
        **kwargs: Additional arguments for RAGPipeline
        
    Returns:
        Answer dictionary
    """
    pipeline = RAGPipeline(**kwargs)
    
    if not pipeline.process_pdf(pdf_path):
        return {
            'answer': '',
            'confidence': 0.0,
            'error': 'Failed to process PDF',
            'context': '',
            'sources': []
        }
    
    return pipeline.ask_question(question) 