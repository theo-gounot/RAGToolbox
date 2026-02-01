import logging
from typing import Any, Dict, List, Optional

import httpx

from ragtoolbox.client.collection import Collection
from ragtoolbox.client.exceptions import (
    ConnectionError,
    NotFoundError,
    RAGToolboxError,
    ServerError,
    ValidationError,
)

logger = logging.getLogger(__name__)


class Client:
    """
    RAGToolbox client for interacting with the server API.

    Example:
        client = Client("http://localhost:8080")
        client.health()  # Check server health

        # List collections
        collections = client.list_collections()

        # Get or create a collection
        collection = client.collection("my_docs")

        # Ingest content
        job = collection.ingest_text("My document content")
        job.wait()  # Wait for completion

        # Query
        results = collection.retrieve("What is this about?")
    """

    def __init__(
        self,
        url: str = "http://localhost:8080",
        timeout: float = 30.0,
    ):
        """
        Initialize the client.

        Args:
            url: Base URL of the RAGToolbox server
            timeout: Request timeout in seconds
        """
        self.base_url = url.rstrip("/")
        self.timeout = timeout
        self._client = httpx.Client(timeout=timeout)

    def _request(
        self,
        method: str,
        path: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Make an HTTP request to the server."""
        url = f"{self.base_url}{path}"

        try:
            response = self._client.request(method, url, **kwargs)
        except httpx.ConnectError as e:
            raise ConnectionError(f"Failed to connect to server: {e}")
        except httpx.TimeoutException as e:
            raise ConnectionError(f"Request timed out: {e}")

        # Handle errors
        if response.status_code == 404:
            detail = response.json().get("detail", "Not found") if response.content else "Not found"
            raise NotFoundError(detail, status_code=404)
        elif response.status_code == 400:
            detail = response.json().get("detail", "Bad request") if response.content else "Bad request"
            raise ValidationError(detail, status_code=400)
        elif response.status_code == 409:
            detail = response.json().get("detail", "Conflict") if response.content else "Conflict"
            raise ValidationError(detail, status_code=409)
        elif response.status_code >= 500:
            detail = response.json().get("detail", "Server error") if response.content else "Server error"
            raise ServerError(detail, status_code=response.status_code)
        elif response.status_code >= 400:
            detail = response.json().get("detail", "Request failed") if response.content else "Request failed"
            raise RAGToolboxError(detail, status_code=response.status_code)

        # Return JSON or empty dict
        if response.content:
            return response.json()
        return {}

    def close(self) -> None:
        """Close the client connection."""
        self._client.close()

    def __enter__(self) -> "Client":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    # Health & Info

    def health(self) -> Dict[str, Any]:
        """Check server health and connectivity."""
        return self._request("GET", "/health")

    def info(self) -> Dict[str, Any]:
        """Get server information and configuration."""
        return self._request("GET", "/info")

    # Collections

    def list_collections(self) -> List[Dict[str, Any]]:
        """List all collections."""
        response = self._request("GET", "/collections")
        return response.get("collections", [])

    def create_collection(
        self,
        name: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Create a new collection.

        Args:
            name: Collection name (alphanumeric, underscore, dash)
            metadata: Optional metadata for the collection

        Returns:
            Collection info
        """
        payload = {"name": name}
        if metadata:
            payload["metadata"] = metadata
        return self._request("POST", "/collections", json=payload)

    def get_collection_info(self, name: str) -> Dict[str, Any]:
        """Get information about a collection."""
        return self._request("GET", f"/collections/{name}")

    def delete_collection(self, name: str) -> None:
        """Delete a collection."""
        self._request("DELETE", f"/collections/{name}")

    def collection(self, name: str, create: bool = True) -> Collection:
        """
        Get a collection by name.

        Args:
            name: Collection name
            create: If True, create the collection if it doesn't exist

        Returns:
            Collection object for further operations
        """
        if create:
            try:
                self.get_collection_info(name)
            except NotFoundError:
                self.create_collection(name)

        return Collection(client=self, name=name)

    # Jobs

    def list_jobs(
        self,
        collection: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        List all jobs.

        Args:
            collection: Filter by collection name
            status: Filter by job status (pending, processing, completed, failed, cancelled)

        Returns:
            List of job info dicts
        """
        params = {}
        if collection:
            params["collection"] = collection
        if status:
            params["status"] = status
        response = self._request("GET", "/jobs", params=params)
        return response.get("jobs", [])

    def get_job(self, job_id: str) -> Dict[str, Any]:
        """Get job status."""
        return self._request("GET", f"/jobs/{job_id}")

    def cancel_job(self, job_id: str) -> None:
        """Cancel a running job."""
        self._request("DELETE", f"/jobs/{job_id}")
