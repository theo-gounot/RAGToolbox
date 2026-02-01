import logging
from typing import List, Optional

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
    EvalConfig,
    EvalRequest,
    EvalResponse,
    EvalResultItem,
    EvaluationScores,
    RetrievalConfig,
    SourceDocument,
    SourceMetadata,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def build_eval_rag_config(
    retrieval: Optional[RetrievalConfig] = None,
    eval_config: Optional[EvalConfig] = None,
) -> RAGConfig:
    """Build RAGConfig for evaluation."""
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

    # Build eval config
    if eval_config:
        final_eval = RAGEvalConfig(
            enabled=eval_config.enabled,
            metrics=eval_config.metrics,
        )
    else:
        final_eval = RAGEvalConfig(
            enabled=True,
            metrics=defaults.eval.metrics,
        )

    # Use defaults for other configs
    final_chunking = RAGChunkingConfig(
        method=defaults.chunking.method,
        params=RAGChunkingParams(
            chunk_size=defaults.chunking.params.chunk_size,
            overlap=defaults.chunking.params.overlap,
        ),
    )

    return RAGConfig(
        ocr_method=defaults.ocr_method,
        chunking=final_chunking,
        retrieval=final_retrieval,
        eval=final_eval,
    )


@router.post("/{name}/eval", response_model=EvalResponse)
async def evaluate(name: str, request: EvalRequest) -> EvalResponse:
    """
    Run full RAG pipeline evaluation with ground truth comparison (Ragas-style).

    This runs the full RAG pipeline for each query, generates answers, and computes
    evaluation metrics comparing against provided ground truth.
    """
    # Validate input
    if len(request.queries) != len(request.ground_truth):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Number of queries must match number of ground truth answers",
        )

    if not request.queries:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one query is required",
        )

    # Check collection exists
    if not collection_exists(name):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Collection '{name}' not found",
        )

    # Build config
    rag_config = build_eval_rag_config(request.retrieval, request.eval)
    server_config = get_server_config()

    # Get client
    client = get_chroma_client()
    if client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ChromaDB not available",
        )

    try:
        import requests as http_requests

        from ragtoolbox.retrieval import RetrievalModule
        from ragtoolbox.postprocessing import RerankerModule, EvaluationModule

        # Initialize modules
        retrieval_module = RetrievalModule(rag_config, client, collection_name=name)
        reranker_module = RerankerModule(rag_config) if rag_config.retrieval.reranker else None
        evaluation_module = EvaluationModule(rag_config)

        results: List[EvalResultItem] = []
        aggregate_faithfulness = []
        aggregate_relevancy = []
        aggregate_precision = []

        for query, ground_truth in zip(request.queries, request.ground_truth):
            # 1. Retrieval
            retrieved_docs = retrieval_module.run(query)

            # 2. Reranking
            if reranker_module and retrieved_docs:
                retrieved_docs = reranker_module.run(query, retrieved_docs)

            # Take top 5 for generation
            top_docs = retrieved_docs[:5]
            context_text = "\n\n".join([d["content"] for d in top_docs])

            # 3. Generation (via Ollama)
            prompt = f"Context:\n{context_text}\n\nQuestion: {query}\n\nAnswer:"
            response = http_requests.post(
                f"{server_config.ollama.base_url}/api/generate",
                json={
                    "model": server_config.ollama.llm_model,
                    "prompt": prompt,
                    "stream": False,
                },
                timeout=60,
            )

            if response.status_code == 200:
                answer = response.json().get("response", "Error generating answer.")
            else:
                answer = "Error generating answer."

            # 4. Evaluation
            scores_dict = {}
            if rag_config.eval.enabled:
                try:
                    eval_result = evaluation_module.run(
                        query,
                        answer,
                        [d["content"] for d in top_docs],
                    )
                    # Ragas returns dict-like object
                    if hasattr(eval_result, "to_pandas"):
                        # New ragas returns Dataset
                        df = eval_result.to_pandas()
                        if len(df) > 0:
                            row = df.iloc[0]
                            scores_dict = {
                                "faithfulness": row.get("faithfulness"),
                                "relevancy": row.get("answer_relevancy"),
                                "context_precision": row.get("context_precision"),
                            }
                    elif isinstance(eval_result, dict):
                        scores_dict = {
                            "faithfulness": eval_result.get("faithfulness"),
                            "relevancy": eval_result.get("answer_relevancy"),
                            "context_precision": eval_result.get("context_precision"),
                        }
                except Exception as e:
                    logger.warning(f"Evaluation failed for query '{query}': {e}")

            # Convert sources
            sources = []
            for doc in top_docs:
                metadata = doc.get("metadata", {})
                sources.append(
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

            # Build scores
            scores = EvaluationScores(
                faithfulness=scores_dict.get("faithfulness"),
                relevancy=scores_dict.get("relevancy"),
                context_precision=scores_dict.get("context_precision"),
            )

            # Collect for aggregates
            if scores.faithfulness is not None:
                aggregate_faithfulness.append(scores.faithfulness)
            if scores.relevancy is not None:
                aggregate_relevancy.append(scores.relevancy)
            if scores.context_precision is not None:
                aggregate_precision.append(scores.context_precision)

            results.append(
                EvalResultItem(
                    query=query,
                    answer=answer,
                    ground_truth=ground_truth,
                    scores=scores,
                    sources=sources,
                )
            )

        # Calculate aggregates
        aggregate_scores = EvaluationScores(
            faithfulness=sum(aggregate_faithfulness) / len(aggregate_faithfulness) if aggregate_faithfulness else None,
            relevancy=sum(aggregate_relevancy) / len(aggregate_relevancy) if aggregate_relevancy else None,
            context_precision=sum(aggregate_precision) / len(aggregate_precision) if aggregate_precision else None,
        )

        return EvalResponse(
            collection=name,
            results=results,
            aggregate_scores=aggregate_scores,
            judge_model=server_config.ollama.llm_model,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )
