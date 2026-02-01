"""
RAGToolbox - Modular RAG framework with server/client architecture.

This package provides:
- RAGPipeline: Local RAG pipeline for document processing and retrieval
- Client: HTTP client for interacting with the RAGToolbox server
- Configuration classes for customizing RAG behavior

Quick Start (Client Mode):
    from ragtoolbox import Client

    client = Client("http://localhost:8080")
    collection = client.collection("my_docs")

    # Ingest content
    job = collection.ingest_text("My document content")
    job.wait()

    # Query
    results = collection.retrieve("What is this about?")

Quick Start (Local Mode):
    from ragtoolbox import RAGPipeline, RAGConfig

    config = RAGConfig(...)
    pipeline = RAGPipeline(config)
    pipeline.ingest_document("document.pdf")
    results = pipeline.run_pipeline("What is this about?")
"""

# Core RAG components
from ragtoolbox.main import RAGPipeline
from ragtoolbox.config import (
    RAGConfig,
    ChunkingConfig,
    ChunkingParams,
    RetrievalConfig,
    EvalConfig,
    RAGOutput,
)

# Client for server mode
from ragtoolbox.client import (
    Client,
    Collection,
    RAGToolboxError,
    ConnectionError,
    NotFoundError,
    ValidationError,
    ServerError,
    JobError,
)

__version__ = "0.1.0"

__all__ = [
    # Core
    "RAGPipeline",
    "RAGConfig",
    "ChunkingConfig",
    "ChunkingParams",
    "RetrievalConfig",
    "EvalConfig",
    "RAGOutput",
    # Client
    "Client",
    "Collection",
    "RAGToolboxError",
    "ConnectionError",
    "NotFoundError",
    "ValidationError",
    "ServerError",
    "JobError",
]
