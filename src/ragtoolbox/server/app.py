import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ragtoolbox.server.config import ServerConfig
from ragtoolbox.server.dependencies import (
    init_chroma_client,
    set_server_config,
    get_server_config,
)
from ragtoolbox.server.jobs import JobManager

logger = logging.getLogger(__name__)

# Global job manager
job_manager: Optional[JobManager] = None


def get_job_manager() -> JobManager:
    """Get the job manager instance."""
    if job_manager is None:
        raise RuntimeError("Job manager not initialized")
    return job_manager


def create_app(config: Optional[ServerConfig] = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    if config is None:
        try:
            config = get_server_config()
        except RuntimeError:
            config = ServerConfig.from_env()

    # Set global config
    set_server_config(config)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """Application lifespan manager."""
        global job_manager

        # Startup
        logger.info("Starting RAGToolbox server...")
        init_chroma_client(config)
        job_manager = JobManager()

        yield

        # Shutdown
        logger.info("Shutting down RAGToolbox server...")
        if job_manager:
            await job_manager.shutdown()

    app = FastAPI(
        title="RAGToolbox API",
        description="RESTful API for RAG (Retrieval-Augmented Generation) operations",
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Import and register routes
    from ragtoolbox.server.routes import health, collections, ingest, retrieve, eval, jobs

    app.include_router(health.router, tags=["Health"])
    app.include_router(collections.router, prefix="/collections", tags=["Collections"])
    app.include_router(ingest.router, prefix="/collections", tags=["Ingest"])
    app.include_router(retrieve.router, prefix="/collections", tags=["Retrieve"])
    app.include_router(eval.router, prefix="/collections", tags=["Evaluation"])
    app.include_router(jobs.router, prefix="/jobs", tags=["Jobs"])

    return app
