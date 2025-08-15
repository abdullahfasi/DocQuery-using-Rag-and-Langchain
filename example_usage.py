"""
Example Usage of the Improved RAG Pipeline
This script demonstrates how to use the RAG pipeline programmatically.
"""

import logging
from pathlib import Path
from src.rag_pipeline import RAGPipeline, process_and_ask

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def example_basic_usage():
    """Example of basic RAG pipeline usage."""
    print("=== Basic RAG Pipeline Usage ===")
    
    # Create a RAG pipeline
    pipeline = RAGPipeline(
        embedding_model='all-MiniLM-L6-v2',
        qa_model='distilbert-base-cased-distilled-squad',
        chunk_size=500,
        chunk_overlap=50
    )
    
    # Example PDF path (replace with your PDF)
    pdf_path = "example.pdf"  # Replace with actual PDF path
    
    if not Path(pdf_path).exists():
        print(f"PDF file not found: {pdf_path}")
        print("Please provide a valid PDF path to test the pipeline.")
        return
    
    # Process the PDF
    print(f"Processing PDF: {pdf_path}")
    success = pipeline.process_pdf(pdf_path)
    
    if not success:
        print("Failed to process PDF")
        return
    
    # Ask questions
    questions = [
        "What is the main topic of this document?",
        "What are the key findings?",
        "Who are the authors?",
        "What methodology was used?"
    ]
    
    for question in questions:
        print(f"\nQuestion: {question}")
        result = pipeline.ask_question(question)
        
        if result.get('error'):
            print(f"Error: {result['error']}")
        else:
            print(f"Answer: {result['answer']}")
            print(f"Confidence: {result['confidence']:.2f}")
            print(f"Sources: {len(result['sources'])} chunks used")


def example_advanced_usage():
    """Example of advanced RAG pipeline usage with custom configuration."""
    print("\n=== Advanced RAG Pipeline Usage ===")
    
    # Create a pipeline with custom settings
    pipeline = RAGPipeline(
        embedding_model='all-mpnet-base-v2',  # Different embedding model
        qa_model='deepset/roberta-base-squad2',  # Different QA model
        chunk_size=800,  # Larger chunks
        chunk_overlap=100,  # More overlap
        cache_dir="custom_cache",  # Custom cache directory
        device="cpu"  # Force CPU usage
    )
    
    # Get pipeline information
    info = pipeline.get_pipeline_info()
    print("Pipeline Configuration:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # Example usage with error handling
    pdf_path = "example.pdf"  # Replace with actual PDF path
    
    if Path(pdf_path).exists():
        # Process with force reprocess
        success = pipeline.process_pdf(pdf_path, force_reprocess=True)
        
        if success:
            # Ask a complex question
            question = "What are the main conclusions and their implications?"
            result = pipeline.ask_question(question, top_k=5)  # Use more sources
            
            print(f"\nComplex Question: {question}")
            if result.get('error'):
                print(f"Error: {result['error']}")
            else:
                print(f"Answer: {result['answer']}")
                print(f"Confidence: {result['confidence']:.2f}")
                print(f"Model Confidence: {result['model_confidence']:.2f}")
                print(f"Context Length: {result['context_length']} characters")
                print(f"Number of Sources: {result['num_sources']}")
                
                # Show search scores
                print("Search Scores:")
                for i, score in enumerate(result['search_scores'], 1):
                    print(f"  Source {i}: {score:.3f}")


def example_one_shot_usage():
    """Example of one-shot processing and question answering."""
    print("\n=== One-Shot Usage ===")
    
    pdf_path = "example.pdf"  # Replace with actual PDF path
    question = "What is the main contribution of this work?"
    
    if Path(pdf_path).exists():
        # Process and ask in one step
        result = process_and_ask(
            pdf_path=pdf_path,
            question=question,
            embedding_model='all-MiniLM-L6-v2',
            qa_model='distilbert-base-cased-distilled-squad',
            chunk_size=500,
            chunk_overlap=50
        )
        
        print(f"Question: {question}")
        if result.get('error'):
            print(f"Error: {result['error']}")
        else:
            print(f"Answer: {result['answer']}")
            print(f"Confidence: {result['confidence']:.2f}")


def example_cache_management():
    """Example of cache management."""
    print("\n=== Cache Management ===")
    
    # Create pipeline
    pipeline = RAGPipeline(cache_dir="test_cache")
    
    # Clear cache
    success = pipeline.clear_cache()
    if success:
        print("Cache cleared successfully")
    else:
        print("Failed to clear cache")
    
    # Process a PDF (will be cached)
    pdf_path = "example.pdf"  # Replace with actual PDF path
    
    if Path(pdf_path).exists():
        print("Processing PDF (will be cached)...")
        success = pipeline.process_pdf(pdf_path)
        
        if success:
            print("PDF processed and cached")
            
            # Process again (should load from cache)
            print("Processing PDF again (should load from cache)...")
            success = pipeline.process_pdf(pdf_path)
            
            if success:
                print("PDF loaded from cache successfully")


def main():
    """Main function to run all examples."""
    print("PDF RAG Pipeline Examples")
    print("=" * 50)
    
    # Run examples
    example_basic_usage()
    example_advanced_usage()
    example_one_shot_usage()
    example_cache_management()
    
    print("\n" + "=" * 50)
    print("Examples completed!")
    print("\nTo use with your own PDF:")
    print("1. Replace 'example.pdf' with your PDF path")
    print("2. Run the script: python example_usage.py")
    print("3. Or use the Streamlit app: streamlit run improved_app.py")


if __name__ == "__main__":
    main() 