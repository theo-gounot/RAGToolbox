import logging
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(
    name="ragtoolbox",
    help="RAGToolbox - Modular RAG framework with server/client architecture",
    add_completion=False,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@app.command()
def serve(
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to server configuration YAML file",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
    ),
    host: Optional[str] = typer.Option(
        None,
        "--host",
        "-h",
        help="Host to bind to (overrides config file)",
    ),
    port: Optional[int] = typer.Option(
        None,
        "--port",
        "-p",
        help="Port to bind to (overrides config file)",
    ),
    reload: bool = typer.Option(
        False,
        "--reload",
        help="Enable auto-reload for development",
    ),
) -> None:
    """
    Start the RAGToolbox server.

    The server provides a REST API for document ingestion, retrieval,
    and evaluation operations.

    Examples:

        # Start with default configuration
        ragtoolbox serve

        # Start with a configuration file
        ragtoolbox serve --config server.yaml

        # Start on a specific port
        ragtoolbox serve --port 8080

        # Development mode with auto-reload
        ragtoolbox serve --reload
    """
    import uvicorn

    from ragtoolbox.server.config import ServerConfig

    # Load configuration
    if config:
        logger.info(f"Loading configuration from {config}")
        server_config = ServerConfig.from_yaml(str(config))
    else:
        logger.info("Using default/environment configuration")
        server_config = ServerConfig.from_env()

    # Override with CLI options
    final_host = host or server_config.host
    final_port = port or server_config.port

    # Store config for app creation
    import ragtoolbox.server.dependencies as deps

    deps.set_server_config(server_config)

    logger.info(f"Starting server on {final_host}:{final_port}")

    # Run with uvicorn
    uvicorn.run(
        "ragtoolbox.server.app:create_app",
        host=final_host,
        port=final_port,
        reload=reload,
        factory=True,
    )


@app.command()
def version() -> None:
    """Show the version of RAGToolbox."""
    typer.echo("RAGToolbox version 0.1.0")


@app.command()
def init_config(
    output: Path = typer.Option(
        Path("server.yaml"),
        "--output",
        "-o",
        help="Output path for configuration file",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Overwrite existing file",
    ),
) -> None:
    """
    Generate a sample server configuration file.

    This creates a YAML file with all available configuration options
    and sensible defaults.
    """
    if output.exists() and not force:
        typer.echo(f"File {output} already exists. Use --force to overwrite.")
        raise typer.Exit(code=1)

    sample_config = '''# RAGToolbox Server Configuration

# Server settings
host: "0.0.0.0"
port: 8080

# ChromaDB connection
chromadb:
  host: "localhost"
  port: 8000

# Ollama settings
ollama:
  base_url: "http://localhost:11434"
  llm_model: "llama3.1:8b"
  vlm_model: "llava:7b"

# Default RAG configuration (can be overridden per request)
defaults:
  ocr_method: "low"  # Options: low, mid, high, VLM

  chunking:
    method: "recursive"  # Options: recursive, semantic, late, propositional, contextual
    params:
      chunk_size: 1000
      overlap: 200

  retrieval:
    methods:
      - "standard"  # Options: standard, sentence_window, multi_query, hyde
    hybrid_search: false
    reranker: true

  eval:
    metrics:
      - "faithfulness"
      - "relevancy"
      # - "context_precision"
'''

    with open(output, "w") as f:
        f.write(sample_config)

    typer.echo(f"Configuration file created: {output}")


if __name__ == "__main__":
    app()
