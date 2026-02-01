import logging
from functools import lru_cache
from typing import Any, Generator, Optional

import httpx

try:
    import chromadb
    from chromadb import ClientAPI
except ImportError:
    chromadb = None
    ClientAPI = Any

from ragtoolbox.server.config import ServerConfig

logger = logging.getLogger(__name__)

# Global server config - set during app startup
_server_config: Optional[ServerConfig] = None
_chroma_client: Optional[ClientAPI] = None


def set_server_config(config: ServerConfig) -> None:
    """Set the global server configuration."""
    global _server_config
    _server_config = config


def get_server_config() -> ServerConfig:
    """Get the current server configuration."""
    if _server_config is None:
        raise RuntimeError("Server config not initialized")
    return _server_config


def init_chroma_client(config: ServerConfig) -> Optional[ClientAPI]:
    """Initialize the ChromaDB client."""
    global _chroma_client
    if chromadb is None:
        logger.warning("ChromaDB not installed")
        return None

    try:
        _chroma_client = chromadb.HttpClient(
            host=config.chromadb.host,
            port=config.chromadb.port
        )
        # Test connection
        _chroma_client.heartbeat()
        logger.info(f"Connected to ChromaDB at {config.chromadb.host}:{config.chromadb.port}")
        return _chroma_client
    except Exception as e:
        logger.error(f"Failed to connect to ChromaDB: {e}")
        return None


def get_chroma_client() -> Optional[ClientAPI]:
    """Get the ChromaDB client dependency."""
    return _chroma_client


async def check_ollama_health(config: ServerConfig) -> bool:
    """Check if Ollama is reachable."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{config.ollama.base_url}/api/tags")
            return response.status_code == 200
    except Exception:
        return False


def get_collection(name: str) -> Any:
    """Get or create a ChromaDB collection."""
    client = get_chroma_client()
    if client is None:
        raise RuntimeError("ChromaDB client not available")
    return client.get_or_create_collection(name=name)


def collection_exists(name: str) -> bool:
    """Check if a collection exists."""
    client = get_chroma_client()
    if client is None:
        return False
    try:
        collections = client.list_collections()
        return any(c.name == name for c in collections)
    except Exception:
        return False


def delete_collection(name: str) -> bool:
    """Delete a collection."""
    client = get_chroma_client()
    if client is None:
        return False
    try:
        client.delete_collection(name=name)
        return True
    except Exception:
        return False
