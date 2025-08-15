# DocQuery-using-Rag-and-Langchain
DocQuery is a document Q/A system using RAG and LangChain. It processes PDFs, uses semantic search with vector embeddings, and answers user queries via QA models like DistilBERT or RoBERTa. Features a modular design and Streamlit UI for fast, accurate, context-aware responses.
# 📚 Advanced PDF RAG Assistant

A comprehensive **Retrieval-Augmented Generation (RAG)** pipeline for PDF question answering, built with modern AI/ML technologies and improved architecture.

## 🚀 Features

### Core Features
- **📄 PDF Processing**: Robust PDF text extraction with error handling
- **🧠 Smart Chunking**: Intelligent text splitting with sentence boundary awareness
- **🔍 Vector Search**: FAISS-based similarity search with multiple index types
- **❓ Question Answering**: State-of-the-art QA models with confidence scoring
- **💾 Caching**: Automatic caching of embeddings and indices for faster processing
- **🎯 Confidence Scoring**: Multi-metric confidence assessment for answers

### Advanced Features
- **🔄 Multiple Models**: Support for various embedding and QA models
- **⚙️ Configurable**: Adjustable chunk sizes, overlap, and search parameters
- **📊 Monitoring**: Real-time pipeline information and metrics
- **💬 Chat History**: Persistent conversation history with confidence tracking
- **🎨 Modern UI**: Beautiful Streamlit interface with responsive design
- **🔧 Modular Architecture**: Clean, maintainable code structure

## 🏗️ Architecture

```
📁 Project Structure
├── 📄 app.py          # Enhanced Streamlit application
├── 📄 example_usage.py         # Programmatic usage examples
├── 📄 requirements.txt # Updated dependencies
├── 📁 src/                     # Core modules
│   ├── 📄 __init__.py          # Package initialization
│   ├── 📄 pdf_processor.py     # PDF processing and chunking
│   ├── 📄 embedding_manager.py # Embeddings and FAISS operations
│   ├── 📄 qa_engine.py         # Question answering engine
│   └── 📄 rag_pipeline.py      # Main RAG pipeline orchestrator
└── 📁 cache/                   # Cached embeddings and indices
```

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Quick Start

1. **Clone or download the project**
   ```bash
   # If you have the files locally, navigate to the project directory
   cd pdf_rag_llm_project
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```

4. **Open your browser**
   - Navigate to `http://localhost:8501`
   - Upload a PDF and start asking questions!

## 📖 Usage

### Web Interface (Recommended)

1. **Launch the app**: `streamlit run improved_app.py`
2. **Upload PDF**: Use the file uploader in the main area
3. **Configure settings**: Adjust models and parameters in the sidebar
4. **Ask questions**: Type your questions and get instant answers
5. **View results**: See answers with confidence scores and source chunks

### Programmatic Usage

```python
from src.rag_pipeline import RAGPipeline

# Create pipeline
pipeline = RAGPipeline(
    embedding_model='all-MiniLM-L6-v2',
    qa_model='distilbert-base-cased-distilled-squad',
    chunk_size=500,
    chunk_overlap=50
)

# Process PDF
success = pipeline.process_pdf('your_document.pdf')

# Ask questions
result = pipeline.ask_question("What is the main topic?")
print(f"Answer: {result['answer']}")
print(f"Confidence: {result['confidence']:.2f}")
```

### One-Shot Processing

```python
from src.rag_pipeline import process_and_ask

result = process_and_ask(
    pdf_path='your_document.pdf',
    question='What are the key findings?'
)
print(result['answer'])
```

## ⚙️ Configuration

### Available Models

**Embedding Models:**
- `all-MiniLM-L6-v2` (default) - Fast and efficient
- `all-mpnet-base-v2` - Higher quality, slower
- `multi-qa-MiniLM-L6-cos-v1` - Optimized for QA

**QA Models:**
- `distilbert-base-cased-distilled-squad` (default) - Fast and accurate
- `deepset/roberta-base-squad2` - Higher quality

### Processing Parameters

- **Chunk Size**: 200-1000 characters (default: 500)
- **Chunk Overlap**: 0-200 characters (default: 50)
- **Top K Results**: 1-10 chunks (default: 3)
- **Device**: auto/cpu/cuda (default: auto)

## 🔧 Advanced Features

### Caching System
- Automatic caching of embeddings and FAISS indices
- PDF hash-based cache invalidation
- Configurable cache directory
- Cache clearing functionality

### Confidence Scoring
The system uses multiple metrics to assess answer confidence:
- Model confidence score
- Answer length appropriateness
- Context coverage
- Question-answer relevance

### Error Handling
- Robust error handling throughout the pipeline
- Graceful degradation on failures
- Detailed logging for debugging
- User-friendly error messages

## 📊 Performance

### Speed Optimizations
- **Caching**: Subsequent runs are much faster
- **Efficient Chunking**: Smart text splitting reduces processing time
- **FAISS Indexing**: Fast similarity search
- **Model Optimization**: Optimized model loading and inference

### Memory Management
- **Lazy Loading**: Models loaded only when needed
- **Efficient Storage**: Compressed embeddings and indices
- **Cleanup**: Automatic temporary file cleanup

## 🧪 Testing

Run the example script to test the pipeline:

```bash
python example_usage.py
```

This will demonstrate:
- Basic pipeline usage
- Advanced configuration
- One-shot processing
- Cache management

## 🔍 Troubleshooting

### Common Issues

1. **PDF Processing Fails**
   - Ensure the PDF is not password-protected
   - Check if the PDF contains extractable text
   - Try a different PDF to isolate the issue

2. **Model Loading Errors**
   - Check internet connection (models are downloaded automatically)
   - Ensure sufficient disk space for model downloads
   - Try using CPU-only mode if GPU issues occur

3. **Memory Issues**
   - Reduce chunk size
   - Use smaller embedding models
   - Process smaller PDFs

4. **Slow Performance**
   - Enable caching (default)
   - Use smaller models
   - Reduce chunk overlap
   - Use GPU if available

### Logging
Enable detailed logging by setting the log level:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 🤝 Contributing

### Development Setup
1. Install development dependencies:
   ```bash
   pip install -r requirements.txt
   # Uncomment development dependencies in requirements file
   ```

2. Follow the existing code structure
3. Add tests for new features
4. Update documentation

### Code Style
- Follow PEP 8 guidelines
- Use type hints
- Add docstrings for all functions
- Keep functions focused and modular

## 📝 License

This project is open source. Feel free to use, modify, and distribute according to your needs.

## 🙏 Acknowledgments

- **Hugging Face** for the transformer models
- **FAISS** for efficient similarity search
- **Streamlit** for the web interface
- **PyMuPDF** for PDF processing
- **Sentence Transformers** for embeddings

## 📞 Support

For issues, questions, or contributions:
1. Check the troubleshooting section
2. Review the example code
3. Open an issue with detailed information

---

**Happy PDF Question Answering! 🎉** 
