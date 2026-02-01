import pytest
from unittest.mock import MagicMock, patch

from ragtoolbox.client import (
    Client,
    Collection,
    ConnectionError,
    NotFoundError,
    ValidationError,
    ServerError,
    JobError,
)
from ragtoolbox.client.collection import Job


class TestClient:
    @patch("ragtoolbox.client.client.httpx.Client")
    def test_client_init(self, mock_httpx):
        """Test client initialization."""
        client = Client("http://localhost:8080")
        assert client.base_url == "http://localhost:8080"
        assert client.timeout == 30.0

    @patch("ragtoolbox.client.client.httpx.Client")
    def test_client_init_strips_trailing_slash(self, mock_httpx):
        """Test that trailing slashes are stripped from URL."""
        client = Client("http://localhost:8080/")
        assert client.base_url == "http://localhost:8080"

    @patch("ragtoolbox.client.client.httpx.Client")
    def test_health_check(self, mock_httpx_cls):
        """Test health check."""
        mock_client = MagicMock()
        mock_httpx_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = b'{"status": "healthy"}'
        mock_response.json.return_value = {"status": "healthy", "chromadb_connected": True}
        mock_client.request.return_value = mock_response

        client = Client("http://localhost:8080")
        result = client.health()

        assert result["status"] == "healthy"
        mock_client.request.assert_called_once_with("GET", "http://localhost:8080/health")

    @patch("ragtoolbox.client.client.httpx.Client")
    def test_list_collections(self, mock_httpx_cls):
        """Test listing collections."""
        mock_client = MagicMock()
        mock_httpx_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = b'{"collections": []}'
        mock_response.json.return_value = {
            "collections": [{"name": "test", "count": 10}]
        }
        mock_client.request.return_value = mock_response

        client = Client()
        result = client.list_collections()

        assert len(result) == 1
        assert result[0]["name"] == "test"

    @patch("ragtoolbox.client.client.httpx.Client")
    def test_create_collection(self, mock_httpx_cls):
        """Test creating a collection."""
        mock_client = MagicMock()
        mock_httpx_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.status_code = 201
        mock_response.content = b'{"name": "new_col"}'
        mock_response.json.return_value = {"name": "new_col", "count": 0}
        mock_client.request.return_value = mock_response

        client = Client()
        result = client.create_collection("new_col")

        assert result["name"] == "new_col"

    @patch("ragtoolbox.client.client.httpx.Client")
    def test_not_found_error(self, mock_httpx_cls):
        """Test 404 error handling."""
        mock_client = MagicMock()
        mock_httpx_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_response.content = b'{"detail": "Not found"}'
        mock_response.json.return_value = {"detail": "Not found"}
        mock_client.request.return_value = mock_response

        client = Client()
        with pytest.raises(NotFoundError):
            client.get_collection_info("nonexistent")

    @patch("ragtoolbox.client.client.httpx.Client")
    def test_validation_error(self, mock_httpx_cls):
        """Test 400 error handling."""
        mock_client = MagicMock()
        mock_httpx_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.content = b'{"detail": "Invalid request"}'
        mock_response.json.return_value = {"detail": "Invalid request"}
        mock_client.request.return_value = mock_response

        client = Client()
        with pytest.raises(ValidationError):
            client.create_collection("invalid name!")

    @patch("ragtoolbox.client.client.httpx.Client")
    def test_server_error(self, mock_httpx_cls):
        """Test 500 error handling."""
        mock_client = MagicMock()
        mock_httpx_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.content = b'{"detail": "Server error"}'
        mock_response.json.return_value = {"detail": "Server error"}
        mock_client.request.return_value = mock_response

        client = Client()
        with pytest.raises(ServerError):
            client.health()


class TestCollection:
    @patch("ragtoolbox.client.client.httpx.Client")
    def test_collection_info(self, mock_httpx_cls):
        """Test getting collection info."""
        mock_client = MagicMock()
        mock_httpx_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = b'{"name": "test"}'
        mock_response.json.return_value = {"name": "test", "count": 50}
        mock_client.request.return_value = mock_response

        client = Client()
        collection = Collection(client, "test")
        info = collection.info()

        assert info["name"] == "test"
        assert info["count"] == 50

    @patch("ragtoolbox.client.client.httpx.Client")
    def test_retrieve(self, mock_httpx_cls):
        """Test retrieval."""
        mock_client = MagicMock()
        mock_httpx_cls.return_value = mock_client
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = b'{"query": "test"}'
        mock_response.json.return_value = {
            "query": "test query",
            "results": [{"content": "Result 1", "metadata": {}}],
            "total": 1,
        }
        mock_client.request.return_value = mock_response

        client = Client()
        collection = Collection(client, "test")
        results = collection.retrieve("test query")

        assert results["query"] == "test query"
        assert len(results["results"]) == 1


class TestJob:
    def test_job_properties(self):
        """Test job property access."""
        mock_client = MagicMock()
        job_data = {
            "job_id": "123",
            "status": "processing",
            "collection": "test",
            "progress": 50,
            "message": "Working",
        }

        job = Job(mock_client, job_data)

        assert job.job_id == "123"
        assert job.status == "processing"
        assert job.collection == "test"
        assert job.progress == 50
        assert job.message == "Working"

    def test_job_refresh(self):
        """Test job refresh."""
        mock_client = MagicMock()
        mock_client.get_job.return_value = {
            "job_id": "123",
            "status": "completed",
            "collection": "test",
            "progress": 100,
        }

        job = Job(mock_client, {
            "job_id": "123",
            "status": "processing",
            "collection": "test",
            "progress": 50,
        })

        job.refresh()

        assert job.status == "completed"
        assert job.progress == 100

    def test_job_cancel(self):
        """Test job cancellation."""
        mock_client = MagicMock()
        mock_client.get_job.return_value = {
            "job_id": "123",
            "status": "cancelled",
            "collection": "test",
        }

        job = Job(mock_client, {
            "job_id": "123",
            "status": "processing",
            "collection": "test",
        })

        job.cancel()

        mock_client.cancel_job.assert_called_once_with("123")
        assert job.status == "cancelled"


class TestClientExceptions:
    def test_connection_error(self):
        """Test ConnectionError."""
        err = ConnectionError("Failed to connect")
        assert "Failed to connect" in str(err)

    def test_not_found_error_with_status(self):
        """Test NotFoundError with status code."""
        err = NotFoundError("Resource not found", status_code=404)
        assert err.status_code == 404

    def test_job_error(self):
        """Test JobError."""
        err = JobError("Job failed: timeout")
        assert "timeout" in str(err)
