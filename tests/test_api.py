import pytest
from unittest.mock import MagicMock, patch, AsyncMock

from fastapi.testclient import TestClient

from ragtoolbox.server.config import ServerConfig
from ragtoolbox.server.app import create_app


@pytest.fixture
def server_config():
    """Create a test server configuration."""
    return ServerConfig(
        host="localhost",
        port=8080,
    )


@pytest.fixture
def mock_chroma():
    """Mock ChromaDB client."""
    with patch("ragtoolbox.server.dependencies.chromadb") as mock_chromadb:
        mock_client = MagicMock()
        mock_chromadb.HttpClient.return_value = mock_client
        mock_client.heartbeat.return_value = 1

        # Mock collections
        mock_collection = MagicMock()
        mock_collection.name = "test"
        mock_collection.count.return_value = 10
        mock_collection.metadata = {}

        mock_client.list_collections.return_value = [mock_collection]
        mock_client.get_or_create_collection.return_value = mock_collection

        yield mock_client


@pytest.fixture
def app(server_config, mock_chroma):
    """Create test application."""
    return create_app(server_config)


@pytest.fixture
def client(app):
    """Create test client."""
    with TestClient(app) as c:
        yield c


class TestHealthEndpoints:
    def test_health_endpoint(self, client):
        """Test /health endpoint."""
        with patch("ragtoolbox.server.routes.health.check_ollama_health", new_callable=AsyncMock) as mock_ollama:
            mock_ollama.return_value = True
            response = client.get("/health")
            assert response.status_code == 200
            data = response.json()
            assert "status" in data

    def test_info_endpoint(self, client):
        """Test /info endpoint."""
        response = client.get("/info")
        assert response.status_code == 200
        data = response.json()
        assert data["version"] == "0.1.0"
        assert "chromadb_host" in data


class TestCollectionEndpoints:
    def test_list_collections(self, client, mock_chroma):
        """Test GET /collections."""
        response = client.get("/collections")
        assert response.status_code == 200
        data = response.json()
        assert "collections" in data

    def test_create_collection(self, client, mock_chroma):
        """Test POST /collections."""
        # Mock to simulate collection doesn't exist yet
        mock_chroma.list_collections.return_value = []

        new_collection = MagicMock()
        new_collection.name = "new_collection"
        new_collection.metadata = None
        mock_chroma.create_collection.return_value = new_collection

        response = client.post(
            "/collections",
            json={"name": "new_collection"},
        )
        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "new_collection"

    def test_create_collection_invalid_name(self, client):
        """Test POST /collections with invalid name."""
        response = client.post(
            "/collections",
            json={"name": "invalid name!"},
        )
        assert response.status_code == 422  # Validation error

    def test_get_collection_info(self, client, mock_chroma):
        """Test GET /collections/{name}."""
        mock_collection = MagicMock()
        mock_collection.name = "test"
        mock_collection.count.return_value = 100
        mock_collection.metadata = {"description": "Test"}
        mock_chroma.list_collections.return_value = [mock_collection]
        mock_chroma.get_or_create_collection.return_value = mock_collection

        response = client.get("/collections/test")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "test"
        assert data["count"] == 100

    def test_get_collection_not_found(self, client, mock_chroma):
        """Test GET /collections/{name} when not found."""
        mock_chroma.list_collections.return_value = []

        response = client.get("/collections/nonexistent")
        assert response.status_code == 404

    def test_delete_collection(self, client, mock_chroma):
        """Test DELETE /collections/{name}."""
        mock_collection = MagicMock()
        mock_collection.name = "test"
        mock_chroma.list_collections.return_value = [mock_collection]

        response = client.delete("/collections/test")
        assert response.status_code == 204
        mock_chroma.delete_collection.assert_called_once_with(name="test")


class TestRetrieveEndpoints:
    def test_retrieve(self, client, mock_chroma):
        """Test POST /collections/{name}/retrieve."""
        mock_collection = MagicMock()
        mock_collection.name = "test"
        mock_collection.query.return_value = {
            "ids": [["doc1"]],
            "documents": [["Test content"]],
            "metadatas": [[{"source": "test.pdf"}]],
            "distances": [[0.1]],
        }
        mock_collection.get.return_value = {
            "ids": ["doc1"],
            "documents": ["Test content"],
        }
        mock_chroma.list_collections.return_value = [mock_collection]
        mock_chroma.get_or_create_collection.return_value = mock_collection

        with patch("ragtoolbox.retrieval.RetrievalModule") as MockRetrieval:
            mock_retrieval = MagicMock()
            MockRetrieval.return_value = mock_retrieval
            mock_retrieval.run.return_value = [
                {
                    "content": "Test content",
                    "score": 0.9,
                    "method_origin": "vector",
                    "metadata": {"source": "test.pdf"},
                }
            ]

            with patch("ragtoolbox.postprocessing.RerankerModule") as MockReranker:
                mock_reranker = MagicMock()
                MockReranker.return_value = mock_reranker
                mock_reranker.run.return_value = [
                    {
                        "content": "Test content",
                        "score": 0.95,
                        "method_origin": "reranker",
                        "metadata": {"source": "test.pdf"},
                    }
                ]

                response = client.post(
                    "/collections/test/retrieve",
                    json={"query": "What is this?"},
                )

                assert response.status_code == 200
                data = response.json()
                assert data["query"] == "What is this?"
                assert len(data["results"]) > 0


class TestJobEndpoints:
    def test_list_jobs(self, client):
        """Test GET /jobs."""
        response = client.get("/jobs")
        assert response.status_code == 200
        data = response.json()
        assert "jobs" in data

    def test_get_job_not_found(self, client):
        """Test GET /jobs/{id} when not found."""
        response = client.get("/jobs/nonexistent-id")
        assert response.status_code == 404
