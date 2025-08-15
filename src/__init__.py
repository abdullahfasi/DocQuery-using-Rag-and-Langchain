"""
PDF RAG LLM Project
A comprehensive RAG (Retrieval-Augmented Generation) pipeline for PDF question answering.
"""

__version__ = "2.0.0"
__author__ = "PDF RAG Team"

from .pdf_processor import PDFProcessor, load_pdf_simple, split_text_simple
from .embedding_manager import EmbeddingManager, embed_texts_simple, create_faiss_index_simple, search_simple
from .qa_engine import QAEngine, ask_question_simple, ask_question_with_confidence
from .rag_pipeline import RAGPipeline, create_rag_pipeline, process_and_ask

__all__ = [
    # PDF Processing
    'PDFProcessor',
    'load_pdf_simple',
    'split_text_simple',
    
    # Embedding Management
    'EmbeddingManager',
    'embed_texts_simple',
    'create_faiss_index_simple',
    'search_simple',
    
    # Question Answering
    'QAEngine',
    'ask_question_simple',
    'ask_question_with_confidence',
    
    # RAG Pipeline
    'RAGPipeline',
    'create_rag_pipeline',
    'process_and_ask',
] 