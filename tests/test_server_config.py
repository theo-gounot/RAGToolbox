import os
import tempfile

import pytest

from ragtoolbox.server.config import (
    ChromaDBConfig,
    DefaultsConfig,
    OllamaConfig,
    ServerConfig,
)


def test_server_config_defaults():
    """Test default server configuration."""
    config = ServerConfig()
    assert config.host == "0.0.0.0"
    assert config.port == 8080
    assert config.chromadb.host == "localhost"
    assert config.chromadb.port == 8000
    assert config.ollama.base_url == "http://localhost:11434"
    assert config.ollama.llm_model == "llama3.1:8b"


def test_server_config_from_yaml():
    """Test loading configuration from YAML."""
    yaml_content = """
host: "127.0.0.1"
port: 9000
chromadb:
  host: "chroma.local"
  port: 8001
ollama:
  base_url: "http://ollama.local:11434"
  llm_model: "llama2"
  vlm_model: "llava"
defaults:
  ocr_method: "mid"
  chunking:
    method: "semantic"
    params:
      chunk_size: 500
      overlap: 100
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(yaml_content)
        f.flush()

        config = ServerConfig.from_yaml(f.name)

        assert config.host == "127.0.0.1"
        assert config.port == 9000
        assert config.chromadb.host == "chroma.local"
        assert config.chromadb.port == 8001
        assert config.ollama.base_url == "http://ollama.local:11434"
        assert config.defaults.ocr_method == "mid"
        assert config.defaults.chunking.method == "semantic"
        assert config.defaults.chunking.params.chunk_size == 500

    os.unlink(f.name)


def test_server_config_from_yaml_not_found():
    """Test error when YAML file doesn't exist."""
    with pytest.raises(FileNotFoundError):
        ServerConfig.from_yaml("/nonexistent/path.yaml")


def test_server_config_from_env(monkeypatch):
    """Test loading configuration from environment variables."""
    monkeypatch.setenv("RAGTOOLBOX_HOST", "192.168.1.1")
    monkeypatch.setenv("RAGTOOLBOX_PORT", "8888")
    monkeypatch.setenv("CHROMADB_HOST", "chroma.local")
    monkeypatch.setenv("CHROMADB_PORT", "9999")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama:11434")
    monkeypatch.setenv("LLM_MODEL", "mistral")

    config = ServerConfig.from_env()

    assert config.host == "192.168.1.1"
    assert config.port == 8888
    assert config.chromadb.host == "chroma.local"
    assert config.chromadb.port == 9999
    assert config.ollama.base_url == "http://ollama:11434"
    assert config.ollama.llm_model == "mistral"


def test_chromadb_config():
    """Test ChromaDB configuration."""
    config = ChromaDBConfig(host="myhost", port=1234)
    assert config.host == "myhost"
    assert config.port == 1234


def test_ollama_config():
    """Test Ollama configuration."""
    config = OllamaConfig(
        base_url="http://custom:11434",
        llm_model="custom-model",
        vlm_model="custom-vlm",
    )
    assert config.base_url == "http://custom:11434"
    assert config.llm_model == "custom-model"
    assert config.vlm_model == "custom-vlm"


def test_defaults_config():
    """Test defaults configuration."""
    config = DefaultsConfig()
    assert config.ocr_method == "low"
    assert config.chunking.method == "recursive"
    assert config.retrieval.methods == ["standard"]
    assert config.retrieval.reranker is True
