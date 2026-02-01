import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

from ragtoolbox.client.exceptions import JobError, RAGToolboxError

if TYPE_CHECKING:
    from ragtoolbox.client.client import Client

logger = logging.getLogger(__name__)


class Job:
    """Represents an async job with status polling."""

    def __init__(self, client: "Client", job_data: Dict[str, Any]):
        self._client = client
        self._data = job_data

    @property
    def job_id(self) -> str:
        return self._data["job_id"]

    @property
    def status(self) -> str:
        return self._data["status"]

    @property
    def collection(self) -> str:
        return self._data["collection"]

    @property
    def progress(self) -> int:
        return self._data.get("progress", 0)

    @property
    def message(self) -> Optional[str]:
        return self._data.get("message")

    @property
    def error(self) -> Optional[str]:
        return self._data.get("error")

    @property
    def result(self) -> Optional[Dict[str, Any]]:
        return self._data.get("result")

    def refresh(self) -> "Job":
        """Refresh job status from server."""
        self._data = self._client.get_job(self.job_id)
        return self

    def wait(
        self,
        poll_interval: float = 1.0,
        timeout: Optional[float] = None,
    ) -> "Job":
        """
        Wait for job to complete.

        Args:
            poll_interval: Seconds between status checks
            timeout: Maximum seconds to wait (None for no timeout)

        Returns:
            Self after completion

        Raises:
            JobError: If job fails or times out
        """
        start_time = time.time()

        while True:
            self.refresh()

            if self.status == "completed":
                return self
            elif self.status == "failed":
                raise JobError(f"Job failed: {self.error}")
            elif self.status == "cancelled":
                raise JobError("Job was cancelled")

            # Check timeout
            if timeout and (time.time() - start_time) > timeout:
                raise JobError(f"Job timed out after {timeout}s")

            time.sleep(poll_interval)

    def cancel(self) -> None:
        """Cancel the job if it's still running."""
        self._client.cancel_job(self.job_id)
        self.refresh()


class Collection:
    """
    Represents a document collection for RAG operations.

    Example:
        collection = client.collection("my_docs")

        # Ingest a file
        job = collection.ingest_file("document.pdf")
        job.wait()

        # Ingest text
        job = collection.ingest_text("My content")
        job.wait()

        # Query
        results = collection.retrieve("What is this about?")

        # Evaluate
        metrics = collection.eval(
            queries=["Q1?", "Q2?"],
            ground_truth=["A1", "A2"]
        )
    """

    def __init__(self, client: "Client", name: str):
        self._client = client
        self.name = name

    def info(self) -> Dict[str, Any]:
        """Get collection information."""
        return self._client.get_collection_info(self.name)

    def delete(self) -> None:
        """Delete this collection."""
        self._client.delete_collection(self.name)

    # Ingestion

    def ingest_file(
        self,
        file_path: Union[str, Path],
        ocr_method: Optional[str] = None,
        chunking_method: Optional[str] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> Job:
        """
        Ingest a PDF file into the collection.

        Args:
            file_path: Path to the PDF file
            ocr_method: OCR method (low, mid, high, VLM)
            chunking_method: Chunking method (recursive, semantic, late, propositional, contextual)
            chunk_size: Chunk size in characters
            chunk_overlap: Chunk overlap in characters

        Returns:
            Job object for tracking progress
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        # Build form data
        data = {}
        if ocr_method:
            data["ocr_method"] = ocr_method
        if chunking_method:
            data["chunking_method"] = chunking_method
        if chunk_size:
            data["chunk_size"] = str(chunk_size)
        if chunk_overlap:
            data["chunk_overlap"] = str(chunk_overlap)

        # Upload file
        with open(file_path, "rb") as f:
            files = {"file": (file_path.name, f, "application/pdf")}
            job_data = self._client._request(
                "POST",
                f"/collections/{self.name}/ingest",
                data=data,
                files=files,
            )

        return Job(self._client, job_data)

    def ingest_text(
        self,
        text: str,
        source: str = "api",
        ocr_method: Optional[str] = None,
        chunking_method: Optional[str] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> Job:
        """
        Ingest raw text into the collection.

        Args:
            text: Text content to ingest
            source: Source identifier for the content
            ocr_method: OCR method (not typically used for text)
            chunking_method: Chunking method
            chunk_size: Chunk size in characters
            chunk_overlap: Chunk overlap in characters

        Returns:
            Job object for tracking progress
        """
        payload: Dict[str, Any] = {
            "text": text,
            "source": source,
        }

        if ocr_method:
            payload["ocr_method"] = ocr_method

        if chunking_method or chunk_size or chunk_overlap:
            chunking: Dict[str, Any] = {}
            if chunking_method:
                chunking["method"] = chunking_method
            params = {}
            if chunk_size:
                params["chunk_size"] = chunk_size
            if chunk_overlap:
                params["overlap"] = chunk_overlap
            if params:
                chunking["params"] = params
            if chunking:
                payload["chunking"] = chunking

        job_data = self._client._request(
            "POST",
            f"/collections/{self.name}/ingest/text",
            json=payload,
        )

        return Job(self._client, job_data)

    # Retrieval

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        methods: Optional[List[str]] = None,
        hybrid_search: Optional[bool] = None,
        reranker: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Query the collection and retrieve relevant documents.

        Args:
            query: Query string
            top_k: Number of results to return
            methods: Retrieval methods (standard, sentence_window, multi_query, hyde)
            hybrid_search: Enable hybrid search (vector + BM25)
            reranker: Enable reranking

        Returns:
            Response with query, results, and total count
        """
        payload: Dict[str, Any] = {
            "query": query,
            "top_k": top_k,
        }

        # Build retrieval config if any options specified
        if methods is not None or hybrid_search is not None or reranker is not None:
            retrieval: Dict[str, Any] = {}
            if methods is not None:
                retrieval["methods"] = methods
            if hybrid_search is not None:
                retrieval["hybrid_search"] = hybrid_search
            if reranker is not None:
                retrieval["reranker"] = reranker
            payload["retrieval"] = retrieval

        return self._client._request(
            "POST",
            f"/collections/{self.name}/retrieve",
            json=payload,
        )

    # Evaluation

    def eval(
        self,
        queries: List[str],
        ground_truth: List[str],
        methods: Optional[List[str]] = None,
        hybrid_search: Optional[bool] = None,
        reranker: Optional[bool] = None,
        metrics: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Run full RAG pipeline evaluation with ground truth comparison.

        Args:
            queries: List of test queries
            ground_truth: Expected answers for each query
            methods: Retrieval methods
            hybrid_search: Enable hybrid search
            reranker: Enable reranking
            metrics: Evaluation metrics (faithfulness, relevancy, context_precision)

        Returns:
            Evaluation response with per-query results and aggregate scores
        """
        payload: Dict[str, Any] = {
            "queries": queries,
            "ground_truth": ground_truth,
        }

        # Build retrieval config
        if methods is not None or hybrid_search is not None or reranker is not None:
            retrieval: Dict[str, Any] = {}
            if methods is not None:
                retrieval["methods"] = methods
            if hybrid_search is not None:
                retrieval["hybrid_search"] = hybrid_search
            if reranker is not None:
                retrieval["reranker"] = reranker
            payload["retrieval"] = retrieval

        # Build eval config
        if metrics is not None:
            payload["eval"] = {
                "enabled": True,
                "metrics": metrics,
            }

        return self._client._request(
            "POST",
            f"/collections/{self.name}/eval",
            json=payload,
        )
