import logging
from typing import List

from fastapi import APIRouter, HTTPException, status

from ragtoolbox.server.dependencies import (
    collection_exists,
    delete_collection,
    get_chroma_client,
    get_collection,
)
from ragtoolbox.server.schemas import (
    CollectionDetailResponse,
    CollectionInfo,
    CollectionListResponse,
    CreateCollectionRequest,
    ErrorResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("", response_model=CollectionListResponse)
async def list_collections() -> CollectionListResponse:
    """List all collections."""
    client = get_chroma_client()
    if client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ChromaDB not available",
        )

    try:
        collections = client.list_collections()
        collection_infos = []
        for col in collections:
            count = col.count()
            collection_infos.append(
                CollectionInfo(
                    name=col.name,
                    count=count,
                    metadata=col.metadata,
                )
            )
        return CollectionListResponse(collections=collection_infos)
    except Exception as e:
        logger.error(f"Failed to list collections: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.post("", response_model=CollectionDetailResponse, status_code=status.HTTP_201_CREATED)
async def create_collection(request: CreateCollectionRequest) -> CollectionDetailResponse:
    """Create a new collection."""
    client = get_chroma_client()
    if client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ChromaDB not available",
        )

    # Check if collection already exists
    if collection_exists(request.name):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Collection '{request.name}' already exists",
        )

    try:
        collection = client.create_collection(
            name=request.name,
            metadata=request.metadata,
        )
        return CollectionDetailResponse(
            name=collection.name,
            count=0,
            metadata=collection.metadata,
        )
    except Exception as e:
        logger.error(f"Failed to create collection: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.get("/{name}", response_model=CollectionDetailResponse)
async def get_collection_info(name: str) -> CollectionDetailResponse:
    """Get information about a specific collection."""
    client = get_chroma_client()
    if client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ChromaDB not available",
        )

    if not collection_exists(name):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Collection '{name}' not found",
        )

    try:
        collection = get_collection(name)
        return CollectionDetailResponse(
            name=collection.name,
            count=collection.count(),
            metadata=collection.metadata,
        )
    except Exception as e:
        logger.error(f"Failed to get collection info: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.delete("/{name}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_collection_endpoint(name: str) -> None:
    """Delete a collection."""
    client = get_chroma_client()
    if client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ChromaDB not available",
        )

    if not collection_exists(name):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Collection '{name}' not found",
        )

    try:
        if not delete_collection(name):
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to delete collection",
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete collection: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )
