import logging

from fastapi import APIRouter, HTTPException

from ragtoolbox.server.dependencies import (
    check_ollama_health,
    get_chroma_client,
    get_server_config,
)
from ragtoolbox.server.schemas import HealthResponse, InfoResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Check server health and connectivity to external services."""
    config = get_server_config()

    # Check ChromaDB
    chroma_connected = False
    client = get_chroma_client()
    if client:
        try:
            client.heartbeat()
            chroma_connected = True
        except Exception as e:
            logger.warning(f"ChromaDB health check failed: {e}")

    # Check Ollama
    ollama_connected = await check_ollama_health(config)

    return HealthResponse(
        status="healthy" if (chroma_connected and ollama_connected) else "degraded",
        chromadb_connected=chroma_connected,
        ollama_connected=ollama_connected,
    )


@router.get("/info", response_model=InfoResponse)
async def server_info() -> InfoResponse:
    """Get server information and configuration."""
    config = get_server_config()

    return InfoResponse(
        version="0.1.0",
        chromadb_host=config.chromadb.host,
        chromadb_port=config.chromadb.port,
        ollama_base_url=config.ollama.base_url,
        llm_model=config.ollama.llm_model,
        vlm_model=config.ollama.vlm_model,
    )
