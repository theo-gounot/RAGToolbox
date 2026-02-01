from datetime import datetime

import pytest
from pydantic import ValidationError

from ragtoolbox.server.schemas import (
    ChunkingConfig,
    ChunkingParams,
    CollectionInfo,
    CreateCollectionRequest,
    EvalConfig,
    EvalRequest,
    HealthResponse,
    IngestTextRequest,
    JobResponse,
    JobStatus,
    RetrievalConfig,
    RetrieveRequest,
    SourceDocument,
    SourceMetadata,
)


class TestChunkingSchemas:
    def test_chunking_params_defaults(self):
        params = ChunkingParams()
        assert params.chunk_size == 1000
        assert params.overlap == 200

    def test_chunking_params_custom(self):
        params = ChunkingParams(chunk_size=500, overlap=100)
        assert params.chunk_size == 500
        assert params.overlap == 100

    def test_chunking_config_defaults(self):
        config = ChunkingConfig()
        assert config.method == "recursive"
        assert config.params.chunk_size == 1000

    def test_chunking_config_custom(self):
        config = ChunkingConfig(
            method="semantic",
            params=ChunkingParams(chunk_size=512),
        )
        assert config.method == "semantic"
        assert config.params.chunk_size == 512


class TestRetrievalSchemas:
    def test_retrieval_config_defaults(self):
        config = RetrievalConfig()
        assert config.methods == ["standard"]
        assert config.hybrid_search is False
        assert config.reranker is True

    def test_retrieval_config_custom(self):
        config = RetrievalConfig(
            methods=["multi_query", "hyde"],
            hybrid_search=True,
            reranker=False,
        )
        assert "multi_query" in config.methods
        assert config.hybrid_search is True


class TestRequestSchemas:
    def test_ingest_text_request(self):
        request = IngestTextRequest(text="Hello world", source="test")
        assert request.text == "Hello world"
        assert request.source == "test"

    def test_retrieve_request(self):
        request = RetrieveRequest(query="What is RAG?")
        assert request.query == "What is RAG?"
        assert request.top_k == 10

    def test_retrieve_request_with_options(self):
        request = RetrieveRequest(
            query="Test query",
            top_k=5,
            retrieval=RetrievalConfig(hybrid_search=True),
        )
        assert request.top_k == 5
        assert request.retrieval.hybrid_search is True

    def test_eval_request(self):
        request = EvalRequest(
            queries=["Q1?", "Q2?"],
            ground_truth=["A1", "A2"],
        )
        assert len(request.queries) == 2
        assert len(request.ground_truth) == 2

    def test_create_collection_request_valid(self):
        request = CreateCollectionRequest(name="my_collection")
        assert request.name == "my_collection"

    def test_create_collection_request_with_metadata(self):
        request = CreateCollectionRequest(
            name="test-collection",
            metadata={"description": "Test collection"},
        )
        assert request.metadata["description"] == "Test collection"


class TestResponseSchemas:
    def test_health_response(self):
        response = HealthResponse()
        assert response.status == "healthy"
        assert response.chromadb_connected is True

    def test_collection_info(self):
        info = CollectionInfo(name="test", count=100)
        assert info.name == "test"
        assert info.count == 100

    def test_source_metadata(self):
        metadata = SourceMetadata(
            source="doc.pdf",
            page=5,
            score=0.95,
            method_origin="vector",
        )
        assert metadata.source == "doc.pdf"
        assert metadata.score == 0.95

    def test_source_document(self):
        doc = SourceDocument(
            content="Test content",
            metadata=SourceMetadata(source="test", page=0, score=0.9, method_origin="bm25"),
        )
        assert doc.content == "Test content"
        assert doc.metadata.method_origin == "bm25"

    def test_job_response(self):
        response = JobResponse(
            job_id="123",
            status=JobStatus.PROCESSING,
            collection="test",
            created_at=datetime.utcnow(),
            progress=50,
        )
        assert response.job_id == "123"
        assert response.status == JobStatus.PROCESSING
        assert response.progress == 50

    def test_job_status_enum(self):
        assert JobStatus.PENDING == "pending"
        assert JobStatus.PROCESSING == "processing"
        assert JobStatus.COMPLETED == "completed"
        assert JobStatus.FAILED == "failed"
        assert JobStatus.CANCELLED == "cancelled"
