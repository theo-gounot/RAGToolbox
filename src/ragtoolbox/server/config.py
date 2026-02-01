import os
from pathlib import Path
from typing import Optional, List, Literal

import yaml
from pydantic import BaseModel, Field


class ChromaDBConfig(BaseModel):
    """Configuration for ChromaDB connection."""
    host: str = "localhost"
    port: int = 8000


class OllamaConfig(BaseModel):
    """Configuration for Ollama service."""
    base_url: str = "http://localhost:11434"
    llm_model: str = "llama3.1:8b"
    vlm_model: str = "llava:7b"


class ChunkingDefaultParams(BaseModel):
    """Default chunking parameters."""
    chunk_size: int = 1000
    overlap: int = 200


class ChunkingDefaults(BaseModel):
    """Default chunking configuration."""
    method: Literal["recursive", "semantic", "late", "propositional", "contextual"] = "recursive"
    params: ChunkingDefaultParams = Field(default_factory=ChunkingDefaultParams)


class RetrievalDefaults(BaseModel):
    """Default retrieval configuration."""
    methods: List[Literal["standard", "sentence_window", "multi_query", "hyde"]] = Field(
        default_factory=lambda: ["standard"]
    )
    hybrid_search: bool = False
    reranker: bool = True


class EvalDefaults(BaseModel):
    """Default evaluation configuration."""
    metrics: List[Literal["faithfulness", "relevancy", "context_precision"]] = Field(
        default_factory=lambda: ["faithfulness", "relevancy"]
    )


class DefaultsConfig(BaseModel):
    """Default RAG configuration values."""
    ocr_method: Literal["low", "mid", "high", "VLM"] = "low"
    chunking: ChunkingDefaults = Field(default_factory=ChunkingDefaults)
    retrieval: RetrievalDefaults = Field(default_factory=RetrievalDefaults)
    eval: EvalDefaults = Field(default_factory=EvalDefaults)


class ServerConfig(BaseModel):
    """Server configuration loaded from YAML."""
    host: str = "0.0.0.0"
    port: int = 8080
    chromadb: ChromaDBConfig = Field(default_factory=ChromaDBConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "ServerConfig":
        """Load configuration from a YAML file."""
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(config_path, "r") as f:
            data = yaml.safe_load(f) or {}

        return cls(**data)

    @classmethod
    def from_env(cls) -> "ServerConfig":
        """Create configuration from environment variables with defaults."""
        return cls(
            host=os.getenv("RAGTOOLBOX_HOST", "0.0.0.0"),
            port=int(os.getenv("RAGTOOLBOX_PORT", "8080")),
            chromadb=ChromaDBConfig(
                host=os.getenv("CHROMADB_HOST", "localhost"),
                port=int(os.getenv("CHROMADB_PORT", "8000")),
            ),
            ollama=OllamaConfig(
                base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
                llm_model=os.getenv("LLM_MODEL", "llama3.1:8b"),
                vlm_model=os.getenv("VLM_MODEL", "llava:7b"),
            ),
        )
