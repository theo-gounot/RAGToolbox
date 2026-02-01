import logging
from typing import List

from fastapi import APIRouter, HTTPException, status

from ragtoolbox.config import (
    ChunkingConfig as RAGChunkingConfig,
    ChunkingParams as RAGChunkingParams,
    EvalConfig as RAGEvalConfig,
    RAGConfig,
    RetrievalConfig as RAGRetrievalConfig,
)
from ragtoolbox.server.dependencies import (
    collection_exists,
    get_chroma_client,
    get_server_config,
)
from ragtoolbox.server.schemas import (
    RetrievalConfig,
    RetrieveRequest,
    RetrieveResponse,
    SourceDocument,
    SourceMetadata,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def build_retrieval_rag_config(retrieval: RetrievalConfig = None) -> RAGConfig:
    """Build RAGConfig for retrieval, using server defaults for missing values."""
    config = get_server_config()
    defaults = config.defaults

    # Build retrieval config
    if retrieval:
        final_retrieval = RAGRetrievalConfig(
            methods=retrieval.methods,
            hybrid_search=retrieval.hybrid_search,
            reranker=retrieval.reranker,
        )
    else:
        final_retrieval = RAGRetrievalConfig(
            methods=defaults.retrieval.methods,
            hybrid_search=defaults.retrieval.hybrid_search,
            reranker=defaults.retrieval.reranker,
        )

    # Use defaults for other configs (not used in retrieval but required for RAGConfig)
    final_chunking = RAGChunkingConfig(
        method=defaults.chunking.method,
        params=RAGChunkingParams(
            chunk_size=defaults.chunking.params.chunk_size,
            overlap=defaults.chunking.params.overlap,
        ),
    )

    final_eval = RAGEvalConfig(
        enabled=False,
        metrics=[],
    )

    return RAGConfig(
        ocr_method=defaults.ocr_method,
        chunking=final_chunking,
        retrieval=final_retrieval,
        eval=final_eval,
    )


@router.post("/{name}/retrieve", response_model=RetrieveResponse)
async def retrieve(name: str, request: RetrieveRequest) -> RetrieveResponse:
    """
    Query a collection and retrieve relevant documents.
    """
    # Check collection exists
    if not collection_exists(name):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Collection '{name}' not found",
        )

    # Build config
    rag_config = build_retrieval_rag_config(request.retrieval)

    # Get client and collection
    client = get_chroma_client()
    if client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ChromaDB not available",
        )

    try:
        # Import and use RetrievalModule
        from ragtoolbox.retrieval import RetrievalModule
        from ragtoolbox.postprocessing import RerankerModule

        # Create retrieval module
        retrieval_module = RetrievalModule(rag_config, client, collection_name=name)

        # Run retrieval
        retrieved_docs = retrieval_module.run(request.query)

        # Apply reranker if configured
        if rag_config.retrieval.reranker and retrieved_docs:
            reranker = RerankerModule(rag_config)
            retrieved_docs = reranker.run(request.query, retrieved_docs)

        # Limit to top_k
        top_docs = retrieved_docs[: request.top_k]

        # Convert to response format
        results = []
        for doc in top_docs:
            metadata = doc.get("metadata", {})
            results.append(
                SourceDocument(
                    content=doc.get("content", ""),
                    metadata=SourceMetadata(
                        source=metadata.get("source", "unknown"),
                        page=metadata.get("page", 0),
                        score=doc.get("score", 0.0),
                        method_origin=doc.get("method_origin", "vector"),
                    ),
                )
            )

        return RetrieveResponse(
            query=request.query,
            results=results,
            total=len(results),
        )

    except Exception as e:
        logger.error(f"Retrieval failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )
