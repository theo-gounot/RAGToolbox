import logging
import os
import tempfile
from typing import Any, Dict, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from ragtoolbox.config import (
    ChunkingConfig as RAGChunkingConfig,
    ChunkingParams as RAGChunkingParams,
    EvalConfig as RAGEvalConfig,
    RAGConfig,
    RetrievalConfig as RAGRetrievalConfig,
)
from ragtoolbox.server.app import get_job_manager
from ragtoolbox.server.dependencies import (
    collection_exists,
    get_chroma_client,
    get_server_config,
)
from ragtoolbox.server.jobs import Job
from ragtoolbox.server.schemas import (
    ChunkingConfig,
    IngestTextRequest,
    JobResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def build_rag_config(
    ocr_method: Optional[str] = None,
    chunking: Optional[ChunkingConfig] = None,
) -> RAGConfig:
    """Build RAGConfig from request parameters, using server defaults for missing values."""
    config = get_server_config()
    defaults = config.defaults

    # Use provided values or fall back to defaults
    final_ocr = ocr_method or defaults.ocr_method

    if chunking:
        final_chunking = RAGChunkingConfig(
            method=chunking.method,
            params=RAGChunkingParams(
                chunk_size=chunking.params.chunk_size,
                overlap=chunking.params.overlap,
            ),
        )
    else:
        final_chunking = RAGChunkingConfig(
            method=defaults.chunking.method,
            params=RAGChunkingParams(
                chunk_size=defaults.chunking.params.chunk_size,
                overlap=defaults.chunking.params.overlap,
            ),
        )

    # Build minimal retrieval and eval config (not used for ingestion but required)
    final_retrieval = RAGRetrievalConfig(
        methods=defaults.retrieval.methods,
        hybrid_search=defaults.retrieval.hybrid_search,
        reranker=defaults.retrieval.reranker,
    )

    final_eval = RAGEvalConfig(
        enabled=False,
        metrics=[],
    )

    return RAGConfig(
        ocr_method=final_ocr,
        chunking=final_chunking,
        retrieval=final_retrieval,
        eval=final_eval,
    )


async def ingest_file_task(
    job: Job,
    file_path: str,
    collection_name: str,
    rag_config: RAGConfig,
) -> Dict[str, Any]:
    """Background task for file ingestion."""
    from ragtoolbox.main import RAGPipeline
    from ragtoolbox.indexing import IndexingFactory
    from ragtoolbox.ocr import OCRFactory

    job.update_progress(10, "Initializing OCR module")

    # Create OCR module
    ocr_module = OCRFactory.get_ocr(rag_config)

    job.update_progress(20, "Extracting text from document")

    # Run OCR
    raw_text = ocr_module.run(file_path)

    job.update_progress(50, "Chunking and embedding text")

    # Chunk text
    chunker = IndexingFactory.get_chunker(rag_config)
    chunks = chunker.run(raw_text)

    job.update_progress(80, "Storing chunks in database")

    # Store in ChromaDB
    client = get_chroma_client()
    if client is None:
        raise RuntimeError("ChromaDB not available")

    collection = client.get_or_create_collection(name=collection_name)

    # Generate IDs and prepare data
    base_name = os.path.basename(file_path)
    ids = [f"{base_name}_{i}_{hash(c['content'])}" for i, c in enumerate(chunks)]
    documents = [c["content"] for c in chunks]
    embeddings = [c["embedding"] for c in chunks]
    metadatas = []
    for c in chunks:
        meta = c.get("metadata", {}).copy()
        meta["source"] = file_path
        meta["page"] = 0
        metadatas.append(meta)

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return {
        "chunks_stored": len(chunks),
        "source": base_name,
        "collection": collection_name,
    }


async def ingest_text_task(
    job: Job,
    text: str,
    source: str,
    collection_name: str,
    rag_config: RAGConfig,
) -> Dict[str, Any]:
    """Background task for text ingestion (no OCR)."""
    from ragtoolbox.indexing import IndexingFactory

    job.update_progress(30, "Chunking and embedding text")

    # Chunk text
    chunker = IndexingFactory.get_chunker(rag_config)
    chunks = chunker.run(text)

    job.update_progress(70, "Storing chunks in database")

    # Store in ChromaDB
    client = get_chroma_client()
    if client is None:
        raise RuntimeError("ChromaDB not available")

    collection = client.get_or_create_collection(name=collection_name)

    # Generate IDs and prepare data
    ids = [f"{source}_{i}_{hash(c['content'])}" for i, c in enumerate(chunks)]
    documents = [c["content"] for c in chunks]
    embeddings = [c["embedding"] for c in chunks]
    metadatas = []
    for c in chunks:
        meta = c.get("metadata", {}).copy()
        meta["source"] = source
        meta["page"] = 0
        metadatas.append(meta)

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return {
        "chunks_stored": len(chunks),
        "source": source,
        "collection": collection_name,
    }


@router.post("/{name}/ingest", response_model=JobResponse, status_code=status.HTTP_202_ACCEPTED)
async def ingest_file(
    name: str,
    file: UploadFile = File(..., description="PDF file to ingest"),
    ocr_method: Optional[str] = Form(None, description="OCR method (low, mid, high, VLM)"),
    chunking_method: Optional[str] = Form(None, description="Chunking method"),
    chunk_size: Optional[int] = Form(None, description="Chunk size"),
    chunk_overlap: Optional[int] = Form(None, description="Chunk overlap"),
) -> JobResponse:
    """
    Ingest a PDF file into a collection (async).

    Returns a job ID that can be used to check the status of the ingestion.
    """
    # Validate file type
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported",
        )

    # Build chunking config if any params provided
    chunking = None
    if chunking_method or chunk_size or chunk_overlap:
        defaults = get_server_config().defaults
        chunking = ChunkingConfig(
            method=chunking_method or defaults.chunking.method,
            params={"chunk_size": chunk_size or defaults.chunking.params.chunk_size, "overlap": chunk_overlap or defaults.chunking.params.overlap},
        )

    # Build RAG config
    rag_config = build_rag_config(ocr_method=ocr_method, chunking=chunking)

    # Save uploaded file to temp location
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    # Create job
    job_manager = get_job_manager()
    job = await job_manager.create_job(
        collection=name,
        task=ingest_file_task,
        file_path=tmp_path,
        collection_name=name,
        rag_config=rag_config,
    )

    return job.to_response()


@router.post("/{name}/ingest/text", response_model=JobResponse, status_code=status.HTTP_202_ACCEPTED)
async def ingest_text(name: str, request: IngestTextRequest) -> JobResponse:
    """
    Ingest raw text into a collection (async).

    Useful for ingesting pre-processed or non-PDF content.
    """
    # Build chunking config
    chunking = None
    if request.chunking:
        chunking = request.chunking

    # Build RAG config
    rag_config = build_rag_config(ocr_method=request.ocr_method, chunking=chunking)

    # Create job
    job_manager = get_job_manager()
    job = await job_manager.create_job(
        collection=name,
        task=ingest_text_task,
        text=request.text,
        source=request.source,
        collection_name=name,
        rag_config=rag_config,
    )

    return job.to_response()
