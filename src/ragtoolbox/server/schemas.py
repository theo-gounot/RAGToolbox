from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


# --- Enums ---

class JobStatus(str, Enum):
    """Status of an async job."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


# --- Request Schemas ---

class ChunkingParams(BaseModel):
    """Chunking parameters for ingestion."""
    chunk_size: int = 1000
    overlap: int = 200


class ChunkingConfig(BaseModel):
    """Chunking configuration for ingestion."""
    method: Literal["recursive", "semantic", "late", "propositional", "contextual"] = "recursive"
    params: ChunkingParams = Field(default_factory=ChunkingParams)


class RetrievalConfig(BaseModel):
    """Retrieval configuration for queries."""
    methods: List[Literal["standard", "sentence_window", "multi_query", "hyde"]] = Field(
        default_factory=lambda: ["standard"]
    )
    hybrid_search: bool = False
    reranker: bool = True


class EvalConfig(BaseModel):
    """Evaluation configuration."""
    enabled: bool = True
    metrics: List[Literal["faithfulness", "relevancy", "context_precision"]] = Field(
        default_factory=lambda: ["faithfulness", "relevancy"]
    )


class IngestRequest(BaseModel):
    """Request body for document ingestion."""
    ocr_method: Optional[Literal["low", "mid", "high", "VLM"]] = None
    chunking: Optional[ChunkingConfig] = None
    # For file upload, the file comes as form data separately


class IngestTextRequest(BaseModel):
    """Request body for text ingestion (without OCR)."""
    text: str = Field(..., description="Raw text content to ingest")
    source: str = Field(default="api", description="Source identifier for the content")
    ocr_method: Optional[Literal["low", "mid", "high", "VLM"]] = None
    chunking: Optional[ChunkingConfig] = None


class RetrieveRequest(BaseModel):
    """Request body for retrieval."""
    query: str = Field(..., description="Query string for retrieval")
    top_k: int = Field(default=10, ge=1, le=100, description="Number of results to return")
    retrieval: Optional[RetrievalConfig] = None


class EvalRequest(BaseModel):
    """Request body for evaluation (Ragas-style)."""
    queries: List[str] = Field(..., description="List of test queries")
    ground_truth: List[str] = Field(..., description="Expected answers for each query")
    retrieval: Optional[RetrievalConfig] = None
    eval: Optional[EvalConfig] = None


class CreateCollectionRequest(BaseModel):
    """Request body for creating a new collection."""
    name: str = Field(..., pattern=r"^[a-zA-Z0-9_-]+$", description="Collection name (alphanumeric, underscore, dash)")
    metadata: Optional[Dict[str, Any]] = None


# --- Response Schemas ---

class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    chromadb_connected: bool = True
    ollama_connected: bool = True


class InfoResponse(BaseModel):
    """Server info response."""
    version: str
    chromadb_host: str
    chromadb_port: int
    ollama_base_url: str
    llm_model: str
    vlm_model: str


class CollectionInfo(BaseModel):
    """Information about a collection."""
    name: str
    count: int
    metadata: Optional[Dict[str, Any]] = None


class CollectionListResponse(BaseModel):
    """Response for listing collections."""
    collections: List[CollectionInfo]


class CollectionDetailResponse(BaseModel):
    """Detailed response for a single collection."""
    name: str
    count: int
    metadata: Optional[Dict[str, Any]] = None


class JobResponse(BaseModel):
    """Response for job creation/status."""
    job_id: str
    status: JobStatus
    collection: str
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    progress: int = Field(default=0, ge=0, le=100)
    message: Optional[str] = None
    error: Optional[str] = None
    result: Optional[Dict[str, Any]] = None


class JobListResponse(BaseModel):
    """Response for listing jobs."""
    jobs: List[JobResponse]


class SourceMetadata(BaseModel):
    """Metadata for a retrieved source document."""
    source: str = "unknown"
    page: int = 0
    score: float = 0.0
    method_origin: Literal["vector", "bm25", "reranker"] = "vector"


class SourceDocument(BaseModel):
    """A retrieved source document."""
    content: str
    metadata: SourceMetadata


class RetrieveResponse(BaseModel):
    """Response for retrieval."""
    query: str
    results: List[SourceDocument]
    total: int


class EvaluationScores(BaseModel):
    """Evaluation scores for a single query."""
    faithfulness: Optional[float] = None
    relevancy: Optional[float] = None
    context_precision: Optional[float] = None


class EvalResultItem(BaseModel):
    """Evaluation result for a single query."""
    query: str
    answer: str
    ground_truth: str
    scores: EvaluationScores
    sources: List[SourceDocument]


class EvalResponse(BaseModel):
    """Response for evaluation."""
    collection: str
    results: List[EvalResultItem]
    aggregate_scores: EvaluationScores
    judge_model: str


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str
    detail: Optional[str] = None
