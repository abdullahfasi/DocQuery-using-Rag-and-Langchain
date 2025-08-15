"""
Embedding Management Module
Handles text embeddings, FAISS index operations, and similarity search with caching.
"""

import faiss
import numpy as np
import logging
import pickle
from typing import List, Tuple, Optional, Dict, Any
from sentence_transformers import SentenceTransformer
from pathlib import Path
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbeddingManager:
    """Manages text embeddings and FAISS index operations."""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', cache_dir: str = "cache"):
        """
        Initialize embedding manager.
        
        Args:
            model_name: Name of the sentence transformer model
            cache_dir: Directory to cache embeddings and index
        """
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        # Initialize the embedding model
        try:
            logger.info(f"Loading embedding model: {model_name}")
            self.model = SentenceTransformer(model_name)
            logger.info("Embedding model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading embedding model: {e}")
            raise
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Embed a list of texts using the sentence transformer model.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            Array of embeddings
        """
        if not texts:
            logger.warning("No texts provided for embedding")
            return np.array([])
        
        try:
            logger.info(f"Embedding {len(texts)} texts")
            embeddings = self.model.encode(texts, show_progress_bar=True)
            logger.info(f"Successfully embedded {len(texts)} texts")
            return np.array(embeddings)
        except Exception as e:
            logger.error(f"Error embedding texts: {e}")
            raise
    
    def create_faiss_index(self, embeddings: np.ndarray, index_type: str = "flat") -> faiss.Index:
        """
        Create a FAISS index from embeddings.
        
        Args:
            embeddings: Array of embeddings
            index_type: Type of FAISS index ("flat", "ivf", "hnsw")
            
        Returns:
            FAISS index
        """
        if embeddings.size == 0:
            logger.warning("No embeddings provided for index creation")
            return None
        
        try:
            dimension = embeddings.shape[1]
            
            if index_type == "flat":
                index = faiss.IndexFlatL2(dimension)
            elif index_type == "ivf":
                # IVF index with 100 clusters
                quantizer = faiss.IndexFlatL2(dimension)
                index = faiss.IndexIVFFlat(quantizer, dimension, min(100, len(embeddings)))
                # Train the index
                index.train(embeddings)
            elif index_type == "hnsw":
                index = faiss.IndexHNSWFlat(dimension, 32)  # 32 neighbors
            else:
                logger.warning(f"Unknown index type {index_type}, using flat index")
                index = faiss.IndexFlatL2(dimension)
            
            index.add(embeddings)
            logger.info(f"Created FAISS index with {index.ntotal} vectors")
            return index
            
        except Exception as e:
            logger.error(f"Error creating FAISS index: {e}")
            raise
    
    def search(self, query: str, index: faiss.Index, texts: List[str], 
               top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Search for similar texts using FAISS index.
        
        Args:
            query: Query text
            index: FAISS index
            texts: Original text chunks
            top_k: Number of top results to return
            
        Returns:
            List of (text, similarity_score) tuples
        """
        if not query.strip() or index is None or not texts:
            logger.warning("Invalid search parameters")
            return []
        
        try:
            # Embed the query
            query_embedding = self.model.encode([query])
            
            # Search the index
            distances, indices = index.search(np.array(query_embedding), top_k)
            
            # Return results with similarity scores
            results = []
            for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
                if idx < len(texts):
                    # Convert distance to similarity score (1 / (1 + distance))
                    similarity = 1 / (1 + distance)
                    results.append((texts[idx], similarity))
            
            logger.info(f"Found {len(results)} similar texts for query")
            return results
            
        except Exception as e:
            logger.error(f"Error during search: {e}")
            return []
    
    def save_index_and_metadata(self, index: faiss.Index, texts: List[str], 
                               embeddings: np.ndarray, filename: str) -> bool:
        """
        Save FAISS index and metadata to disk.
        
        Args:
            index: FAISS index to save
            texts: Original text chunks
            embeddings: Embeddings array
            filename: Base filename for saving
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Save FAISS index
            index_path = self.cache_dir / f"{filename}_index.faiss"
            faiss.write_index(index, str(index_path))
            
            # Save metadata
            metadata = {
                'texts': texts,
                'embeddings': embeddings,
                'model_name': self.model_name
            }
            metadata_path = self.cache_dir / f"{filename}_metadata.pkl"
            with open(metadata_path, 'wb') as f:
                pickle.dump(metadata, f)
            
            logger.info(f"Saved index and metadata to {self.cache_dir}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving index and metadata: {e}")
            return False
    
    def load_index_and_metadata(self, filename: str) -> Tuple[Optional[faiss.Index], 
                                                             List[str], 
                                                             Optional[np.ndarray]]:
        """
        Load FAISS index and metadata from disk.
        
        Args:
            filename: Base filename for loading
            
        Returns:
            Tuple of (index, texts, embeddings)
        """
        try:
            # Load FAISS index
            index_path = self.cache_dir / f"{filename}_index.faiss"
            if not index_path.exists():
                logger.warning(f"Index file not found: {index_path}")
                return None, [], None
            
            index = faiss.read_index(str(index_path))
            
            # Load metadata
            metadata_path = self.cache_dir / f"{filename}_metadata.pkl"
            if not metadata_path.exists():
                logger.warning(f"Metadata file not found: {metadata_path}")
                return index, [], None
            
            with open(metadata_path, 'rb') as f:
                metadata = pickle.load(f)
            
            texts = metadata.get('texts', [])
            embeddings = metadata.get('embeddings', None)
            
            logger.info(f"Loaded index with {index.ntotal} vectors and {len(texts)} texts")
            return index, texts, embeddings
            
        except Exception as e:
            logger.error(f"Error loading index and metadata: {e}")
            return None, [], None
    
    def get_index_info(self, index: faiss.Index) -> Dict[str, Any]:
        """
        Get information about a FAISS index.
        
        Args:
            index: FAISS index
            
        Returns:
            Dictionary with index information
        """
        if index is None:
            return {}
        
        info = {
            'total_vectors': index.ntotal,
            'dimension': index.d,
            'is_trained': index.is_trained if hasattr(index, 'is_trained') else True,
            'index_type': type(index).__name__
        }
        
        return info


# Backward compatibility functions
def embed_texts_simple(texts: List[str], model_name: str = 'all-MiniLM-L6-v2') -> Tuple[SentenceTransformer, np.ndarray]:
    """
    Simple embedding function for backward compatibility.
    
    Args:
        texts: List of text strings
        model_name: Name of the embedding model
        
    Returns:
        Tuple of (model, embeddings)
    """
    manager = EmbeddingManager(model_name)
    embeddings = manager.embed_texts(texts)
    return manager.model, embeddings


def create_faiss_index_simple(embeddings: np.ndarray) -> faiss.Index:
    """
    Simple FAISS index creation for backward compatibility.
    
    Args:
        embeddings: Array of embeddings
        
    Returns:
        FAISS index
    """
    manager = EmbeddingManager()
    return manager.create_faiss_index(embeddings)


def search_simple(query: str, index: faiss.Index, texts: List[str], 
                 embed_model: SentenceTransformer, top_k: int = 3) -> str:
    """
    Simple search function for backward compatibility.
    
    Args:
        query: Query text
        index: FAISS index
        texts: Original text chunks
        embed_model: Embedding model
        top_k: Number of top results
        
    Returns:
        Concatenated context from top results
    """
    manager = EmbeddingManager()
    manager.model = embed_model
    results = manager.search(query, index, texts, top_k)
    
    if results:
        return " ".join([text for text, _ in results])
    return "" 