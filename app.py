"""
PDF RAG Application
A Streamlit app for PDF question answering using the improved RAG pipeline.
"""

import streamlit as st
import logging
from pathlib import Path
import tempfile
import os
from typing import Dict, Any

# Import our improved modules
from src.rag_pipeline import RAGPipeline, create_rag_pipeline, process_and_ask

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Advanced PDF RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    .info-box {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #f8d7da;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #dc3545;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables."""
    if 'rag_pipeline' not in st.session_state:
        st.session_state.rag_pipeline = None
    if 'pdf_processed' not in st.session_state:
        st.session_state.pdf_processed = False
    if 'current_pdf_name' not in st.session_state:
        st.session_state.current_pdf_name = None
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []

def create_sidebar():
    """Create the sidebar with configuration options."""
    st.sidebar.markdown("## ⚙️ Configuration")
    
    # Model selection
    st.sidebar.markdown("### Models")
    embedding_model = st.sidebar.selectbox(
        "Embedding Model",
        ["all-MiniLM-L6-v2", "all-mpnet-base-v2", "multi-qa-MiniLM-L6-cos-v1"],
        help="Choose the embedding model for text vectorization"
    )
    
    qa_model = st.sidebar.selectbox(
        "QA Model",
        ["distilbert-base-cased-distilled-squad", "deepset/roberta-base-squad2"],
        help="Choose the question-answering model"
    )
    
    # Processing options
    st.sidebar.markdown("### Processing Options")
    chunk_size = st.sidebar.slider(
        "Chunk Size",
        min_value=200,
        max_value=1000,
        value=500,
        step=100,
        help="Size of text chunks for processing"
    )
    
    chunk_overlap = st.sidebar.slider(
        "Chunk Overlap",
        min_value=0,
        max_value=200,
        value=50,
        step=10,
        help="Overlap between text chunks"
    )
    
    top_k = st.sidebar.slider(
        "Top K Results",
        min_value=1,
        max_value=10,
        value=3,
        help="Number of most relevant chunks to retrieve"
    )
    
    # Advanced options
    with st.sidebar.expander("Advanced Options"):
        device = st.selectbox(
            "Device",
            ["auto", "cpu", "cuda"],
            help="Device to run models on"
        )
        
        cache_dir = st.text_input(
            "Cache Directory",
            value="cache",
            help="Directory to store cached embeddings"
        )
        
        if st.button("Clear Cache"):
            if st.session_state.rag_pipeline:
                if st.session_state.rag_pipeline.clear_cache():
                    st.success("Cache cleared successfully!")
                else:
                    st.error("Failed to clear cache")
            else:
                st.warning("No pipeline initialized")
    
    return {
        'embedding_model': embedding_model,
        'qa_model': qa_model,
        'chunk_size': chunk_size,
        'chunk_overlap': chunk_overlap,
        'top_k': top_k,
        'device': device,
        'cache_dir': cache_dir
    }

def display_pipeline_info(pipeline: RAGPipeline):
    """Display information about the current pipeline."""
    if not pipeline:
        return
    
    info = pipeline.get_pipeline_info()
    
    st.markdown("### 📊 Pipeline Information")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("PDF Processed", "✅" if info['pdf_processed'] else "❌")
    
    with col2:
        st.metric("Text Chunks", info['num_chunks'])
    
    with col3:
        st.metric("Embedding Model", info['embedding_model'].split('/')[-1])
    
    with col4:
        st.metric("QA Model", info['qa_model'].split('/')[-1])
    
    if info['index_info']:
        st.markdown("#### FAISS Index Details")
        index_info = info['index_info']
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Vectors", index_info.get('total_vectors', 0))
        
        with col2:
            st.metric("Dimension", index_info.get('dimension', 0))
        
        with col3:
            st.metric("Index Type", index_info.get('index_type', 'Unknown'))

def display_chat_history():
    """Display the chat history."""
    if not st.session_state.chat_history:
        return
    
    st.markdown("### 💬 Chat History")
    
    for i, (question, answer, confidence) in enumerate(st.session_state.chat_history):
        with st.expander(f"Q: {question[:50]}..."):
            st.markdown(f"**Question:** {question}")
            st.markdown(f"**Answer:** {answer}")
            
            # Confidence indicator
            if confidence > 0.8:
                confidence_color = "🟢"
            elif confidence > 0.6:
                confidence_color = "🟡"
            else:
                confidence_color = "🔴"
            
            st.markdown(f"**Confidence:** {confidence_color} {confidence:.2f}")

def main():
    """Main application function."""
    st.markdown('<h1 class="main-header">📚 Advanced PDF RAG Assistant</h1>', unsafe_allow_html=True)
    
    # Initialize session state
    initialize_session_state()
    
    # Create sidebar
    config = create_sidebar()
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 📄 Upload PDF")
        
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=['pdf'],
            help="Upload a PDF file to process and ask questions about"
        )
        
        if uploaded_file is not None:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                pdf_path = tmp_file.name
            
            # Initialize or update pipeline if configuration changed
            pipeline_key = f"{config['embedding_model']}_{config['qa_model']}_{config['chunk_size']}_{config['chunk_overlap']}"
            
            if (st.session_state.rag_pipeline is None or 
                st.session_state.current_pdf_name != uploaded_file.name):
                
                with st.spinner("Initializing RAG pipeline..."):
                    try:
                        st.session_state.rag_pipeline = RAGPipeline(
                            embedding_model=config['embedding_model'],
                            qa_model=config['qa_model'],
                            chunk_size=config['chunk_size'],
                            chunk_overlap=config['chunk_overlap'],
                            cache_dir=config['cache_dir'],
                            device=config['device']
                        )
                        st.session_state.current_pdf_name = uploaded_file.name
                        st.session_state.pdf_processed = False
                    except Exception as e:
                        st.error(f"Failed to initialize pipeline: {e}")
                        return
            
            # Process PDF
            if not st.session_state.pdf_processed:
                with st.spinner("Processing PDF..."):
                    try:
                        success = st.session_state.rag_pipeline.process_pdf(pdf_path)
                        if success:
                            st.session_state.pdf_processed = True
                            st.success("✅ PDF processed successfully!")
                        else:
                            st.error("❌ Failed to process PDF")
                            return
                    except Exception as e:
                        st.error(f"Error processing PDF: {e}")
                        return
                    finally:
                        # Clean up temporary file
                        try:
                            os.unlink(pdf_path)
                        except:
                            pass
            
            # Question input
            st.markdown("### ❓ Ask a Question")
            question = st.text_input(
                "Enter your question about the PDF:",
                placeholder="e.g., What is the main topic of this paper?",
                help="Ask any question about the content of the uploaded PDF"
            )
            
            if question and st.button("Ask Question", type="primary"):
                with st.spinner("Generating answer..."):
                    try:
                        result = st.session_state.rag_pipeline.ask_question(
                            question, config['top_k']
                        )
                        
                        # Display result
                        st.markdown("### 💡 Answer")
                        
                        if result.get('error'):
                            st.markdown(f'<div class="error-box">❌ {result["error"]}</div>', 
                                      unsafe_allow_html=True)
                        else:
                            # Answer
                            st.markdown(f'<div class="success-box">✅ {result["answer"]}</div>', 
                                      unsafe_allow_html=True)
                            
                            # Confidence
                            confidence = result.get('confidence', 0.0)
                            if confidence > 0.8:
                                confidence_icon = "🟢"
                            elif confidence > 0.6:
                                confidence_icon = "🟡"
                            else:
                                confidence_icon = "🔴"
                            
                            st.markdown(f"**Confidence:** {confidence_icon} {confidence:.2f}")
                            
                            # Sources
                            if result.get('sources'):
                                with st.expander("📚 View Sources"):
                                    for i, source in enumerate(result['sources'], 1):
                                        st.markdown(f"**Source {i}:** {source}")
                            
                            # Add to chat history
                            st.session_state.chat_history.append((
                                question, 
                                result['answer'], 
                                confidence
                            ))
                            
                    except Exception as e:
                        st.error(f"Error generating answer: {e}")
    
    with col2:
        # Pipeline information
        if st.session_state.rag_pipeline:
            display_pipeline_info(st.session_state.rag_pipeline)
        
        # Chat history
        display_chat_history()
        
        # Quick actions
        st.markdown("### ⚡ Quick Actions")
        
        if st.button("Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()
        
        if st.button("Reset Pipeline"):
            st.session_state.rag_pipeline = None
            st.session_state.pdf_processed = False
            st.session_state.current_pdf_name = None
            st.rerun()

if __name__ == "__main__":
    main() 