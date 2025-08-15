"""
Question Answering Engine Module
Handles QA models and provides answer generation with confidence scoring.
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
from transformers import pipeline
import torch

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QAEngine:
    """Handles question answering with different models and confidence scoring."""
    
    def __init__(self, model_name: str = "distilbert-base-cased-distilled-squad", 
                 device: str = "auto"):
        """
        Initialize QA engine.
        
        Args:
            model_name: Name of the QA model to use
            device: Device to run the model on ("cpu", "cuda", "auto")
        """
        self.model_name = model_name
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        
        try:
            logger.info(f"Loading QA model: {model_name} on {self.device}")
            self.qa_pipeline = pipeline(
                "question-answering",
                model=model_name,
                device=0 if self.device == "cuda" else -1
            )
            logger.info("QA model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading QA model: {e}")
            raise
    
    def ask_question(self, question: str, context: str, 
                    max_answer_length: int = 100) -> Dict[str, Any]:
        """
        Ask a question and get an answer with confidence scoring.
        
        Args:
            question: The question to ask
            context: The context to search for answers
            max_answer_length: Maximum length of the answer
            
        Returns:
            Dictionary with answer, confidence, and metadata
        """
        if not question.strip() or not context.strip():
            return {
                'answer': '',
                'confidence': 0.0,
                'start': 0,
                'end': 0,
                'error': 'Empty question or context'
            }
        
        try:
            # Get answer from the model
            result = self.qa_pipeline(
                question=question,
                context=context,
                max_answer_len=max_answer_length,
                handle_impossible_answer=True
            )
            
            # Calculate additional confidence metrics
            confidence = self._calculate_confidence(result, question, context)
            
            return {
                'answer': result['answer'],
                'confidence': confidence,
                'start': result.get('start', 0),
                'end': result.get('end', 0),
                'model_confidence': result.get('score', 0.0),
                'context_length': len(context),
                'question_length': len(question)
            }
            
        except Exception as e:
            logger.error(f"Error during question answering: {e}")
            return {
                'answer': '',
                'confidence': 0.0,
                'start': 0,
                'end': 0,
                'error': str(e)
            }
    
    def _calculate_confidence(self, result: Dict[str, Any], 
                            question: str, context: str) -> float:
        """
        Calculate confidence score using multiple metrics.
        
        Args:
            result: QA model result
            question: Original question
            context: Original context
            
        Returns:
            Combined confidence score (0-1)
        """
        # Base confidence from model
        model_confidence = result.get('score', 0.0)
        
        # Answer length penalty (very short or very long answers get penalized)
        answer_length = len(result.get('answer', ''))
        length_penalty = 1.0
        if answer_length < 5:
            length_penalty = 0.5
        elif answer_length > 200:
            length_penalty = 0.8
        
        # Context coverage (how much of the context is used)
        start = result.get('start', 0)
        end = result.get('end', 0)
        context_used = end - start
        context_coverage = min(1.0, context_used / len(context))
        
        # Question-answer relevance (simple keyword matching)
        question_words = set(question.lower().split())
        answer_words = set(result.get('answer', '').lower().split())
        word_overlap = len(question_words.intersection(answer_words)) / max(len(question_words), 1)
        
        # Combine all metrics
        confidence = (
            model_confidence * 0.5 +
            length_penalty * 0.2 +
            context_coverage * 0.2 +
            word_overlap * 0.1
        )
        
        return min(1.0, max(0.0, confidence))
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary with model information
        """
        return {
            'model_name': self.model_name,
            'device': self.device,
            'model_type': 'question-answering'
        }


# Backward compatibility functions
def ask_question_simple(question: str, context: str) -> str:
    """
    Simple question answering function for backward compatibility.
    
    Args:
        question: The question to ask
        context: The context to search for answers
        
    Returns:
        Answer string
    """
    qa_engine = QAEngine()
    result = qa_engine.ask_question(question, context)
    return result.get('answer', '')


def ask_question_with_confidence(question: str, context: str) -> Tuple[str, float]:
    """
    Question answering with confidence score.
    
    Args:
        question: The question to ask
        context: The context to search for answers
        
    Returns:
        Tuple of (answer, confidence)
    """
    qa_engine = QAEngine()
    result = qa_engine.ask_question(question, context)
    return result.get('answer', ''), result.get('confidence', 0.0) 