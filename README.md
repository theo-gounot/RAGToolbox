# RAGToolbox

A modular Python RAG framework with server/client architecture, designed for CPU-first execution with LLM/VLM tasks offloaded to a remote Ollama server.

## Features

- **Server/Client Architecture**: RESTful API for document ingestion, retrieval, and evaluation
- **Modular Design**: Independent modules for OCR, Indexing, Retrieval, and Post-processing
- **CPU Optimized**: Uses `fastembed`, `flashrank`, and `pypdfium2` for efficient local processing
- **Async Job Processing**: Background job queue for long-running ingestion tasks
- **Python Client Library**: Easy-to-use client for interacting with the server

### Advanced Strategies

- **OCR**: `Nougat` (Formulas), `DocTR` (Layouts), `VLM` (Visual), `Low` (Fast text extraction)
- **Indexing**: `Late Chunking`, `Semantic`, `Propositional`, `Contextual`, `Recursive`
- **Retrieval**: Hybrid Search (BM25 + Vector) with RRF fusion, Multi-Query, HyDE, Sentence Window
- **Evaluation**: Integrated Ragas evaluation (faithfulness, relevancy, context_precision)

## Installation

```bash
# Using uv (recommended)
uv sync

# Or using pip
pip install -e .

# Install with dev dependencies
pip install -e ".[dev]"
```

## Quick Start

### Option 1: Server Mode (Recommended)

Start the server:

```bash
# With default configuration
ragtoolbox serve

# With custom configuration
ragtoolbox serve --config server.yaml

# Development mode with auto-reload
ragtoolbox serve --reload --port 8080
```

Use the Python client:

```python
from ragtoolbox import Client

# Connect to server
client = Client("http://localhost:8080")

# Check server health
print(client.health())

# Get or create a collection
collection = client.collection("my_docs")

# Ingest a PDF file
job = collection.ingest_file("document.pdf")
job.wait()  # Wait for completion
print(f"Ingested {job.result['chunks_stored']} chunks")

# Or ingest raw text
job = collection.ingest_text("Your text content here", source="manual")
job.wait()

# Query the collection
results = collection.retrieve(
    query="What is the main topic?",
    top_k=5,
    hybrid_search=True,
    reranker=True
)

for doc in results["results"]:
    print(f"Score: {doc['metadata']['score']:.3f}")
    print(f"Content: {doc['content'][:200]}...")
    print()

# Run evaluation
metrics = collection.eval(
    queries=["What is RAG?", "How does retrieval work?"],
    ground_truth=["RAG is...", "Retrieval works by..."],
    metrics=["faithfulness", "relevancy"]
)
print(f"Average faithfulness: {metrics['aggregate_scores']['faithfulness']:.3f}")
```

### Option 2: Local Mode (Direct Pipeline)

```python
from ragtoolbox import RAGPipeline, RAGConfig, ChunkingConfig, ChunkingParams, RetrievalConfig, EvalConfig

# Define Configuration
config = RAGConfig(
    ocr_method="low",
    chunking=ChunkingConfig(
        method="recursive",
        params=ChunkingParams(chunk_size=1000, overlap=200)
    ),
    retrieval=RetrievalConfig(
        methods=["standard", "multi_query"],
        hybrid_search=True,
        reranker=True
    ),
    eval=EvalConfig(
        enabled=True,
        metrics=["faithfulness", "relevancy"]
    )
)

# Initialize Pipeline
pipeline = RAGPipeline(config, collection_name="my_collection")

# Ingest
pipeline.ingest_document("path/to/document.pdf")

# Run
result = pipeline.run_pipeline("What is the main conclusion?")
print(result)
```

## Server Configuration

Generate a sample configuration:

```bash
ragtoolbox init-config --output server.yaml
```

Example `server.yaml`:

```yaml
host: "0.0.0.0"
port: 8080

chromadb:
  host: "localhost"
  port: 8000

ollama:
  base_url: "http://localhost:11434"
  llm_model: "llama3.1:8b"
  vlm_model: "llava:7b"

defaults:
  ocr_method: "low"
  chunking:
    method: "recursive"
    params:
      chunk_size: 1000
      overlap: 200
  retrieval:
    methods: ["standard"]
    hybrid_search: false
    reranker: true
  eval:
    metrics: ["faithfulness", "relevancy"]
```

## API Reference

### Health & Info

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Check server health and connectivity |
| GET | `/info` | Get server information and configuration |

### Collections

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/collections` | List all collections |
| POST | `/collections` | Create a new collection |
| GET | `/collections/{name}` | Get collection info |
| DELETE | `/collections/{name}` | Delete a collection |

### Ingestion

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/collections/{name}/ingest` | Ingest a PDF file (async) |
| POST | `/collections/{name}/ingest/text` | Ingest raw text (async) |

### Retrieval & Evaluation

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/collections/{name}/retrieve` | Query collection |
| POST | `/collections/{name}/eval` | Run RAG evaluation |

### Jobs

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/jobs` | List all jobs |
| GET | `/jobs/{id}` | Get job status |
| DELETE | `/jobs/{id}` | Cancel or delete job |

## Environment Variables

Create a `.env` file:

```env
# Required: Ollama configuration
OLLAMA_BASE_URL=http://localhost:11434
LLM_MODEL=llama3.1:8b
VLM_MODEL=llava:7b

# Optional: Server configuration (alternative to server.yaml)
RAGTOOLBOX_HOST=0.0.0.0
RAGTOOLBOX_PORT=8080
CHROMADB_HOST=localhost
CHROMADB_PORT=8000
```

## Prerequisites

1. **ChromaDB**: Run a ChromaDB server:
   ```bash
   docker run -p 8000:8000 chromadb/chroma
   ```

2. **Ollama**: Install and run Ollama with the required models:
   ```bash
   ollama pull llama3.1:8b
   ollama pull llava:7b
   ```

## Running Tests

```bash
# Run all tests
uv run pytest

# Run with coverage
uv run pytest --cov=ragtoolbox --cov-report=html

# Run specific test file
uv run pytest tests/test_server_config.py -v
```

## Project Structure

```
src/ragtoolbox/
├── __init__.py          # Package exports
├── main.py              # RAGPipeline (local mode)
├── config.py            # Configuration schemas
├── base.py              # AbstractBaseModule
├── ocr.py               # OCR modules (Low, Mid, High, VLM)
├── indexing.py          # Chunking strategies
├── retrieval.py         # Retrieval module
├── postprocessing.py    # Reranker and Evaluation
├── utils/
│   └── rrf.py           # Reciprocal Rank Fusion
├── server/              # Server package
│   ├── app.py           # FastAPI app factory
│   ├── config.py        # Server configuration
│   ├── dependencies.py  # FastAPI dependencies
│   ├── jobs.py          # Job queue manager
│   ├── schemas.py       # Request/response schemas
│   └── routes/          # API route handlers
├── client/              # Client package
│   ├── client.py        # Client class
│   ├── collection.py    # Collection class
│   └── exceptions.py    # Client exceptions
└── cli.py               # CLI entry point
```

## License

MIT
