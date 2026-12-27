"""Configuration management for DocOracle.

Uses Pydantic for type-safe configuration loading and validation.
Supports loading from YAML files, environment variables, and provides defaults.
"""

import os
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# =============================================================================
# CONFIGURATION MODELS
# =============================================================================


class EmbeddingConfig(BaseModel):
    """Embedding model configuration."""

    model: str = Field("mistral-embed", description="Embedding model name")
    api_key: str | None = Field(
        None, description="API key for embedding service (resolved from env if ${VAR} syntax)"
    )
    chunk_size: int = Field(
        512, ge=1, le=4096, description="Tokens per chunk (BPE tokens, cl100k_base)"
    )
    chunk_overlap: int = Field(50, ge=0, le=1024, description="Token overlap between chunks")
    rate_limit_delay: float = Field(
        0.1,
        ge=0.0,
        le=10.0,
        description="Delay in seconds between batch embedding requests (for rate limiting)",
    )


class VectorStoreConfig(BaseModel):
    """Vector store configuration."""

    type: str = Field("faiss", description="Vector store type")
    path: str = Field("./data/vectorstore", description="Storage directory for vector store files")


class RequestLogConfig(BaseModel):
    """Local SQLite request-log configuration."""

    path: str = Field("./data/requests.db", description="Path to the SQLite request log")


class TracingConfig(BaseModel):
    """Opt-in OpenTelemetry trace export configuration."""

    enabled: bool = Field(False, description="Enable OTLP/HTTP trace export")
    endpoint: str = Field(
        "http://localhost:4318/v1/traces",
        description="OTLP/HTTP traces endpoint (http or https URL with a host)",
    )
    service_name: str = Field(
        "docoracle",
        description="OpenTelemetry service.name resource attribute (non-empty)",
    )
    include_content: bool = Field(
        False,
        description=(
            "Export prompts, completions, message history, tool arguments, and tool results. "
            "Off by default to avoid leaking content to the collector."
        ),
    )
    sample_ratio: float = Field(
        1.0,
        gt=0.0,
        le=1.0,
        description="Fraction of traces to sample, in (0, 1]; 1.0 exports every trace",
    )

    @field_validator("endpoint")
    @classmethod
    def _valid_endpoint(cls, value: str) -> str:
        """Require an HTTP or HTTPS URL with a host."""
        parsed = urlparse(value)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(
                f"Invalid tracing endpoint {value!r}: expected an http or https URL with a host"
            )
        return value

    @field_validator("service_name")
    @classmethod
    def _valid_service_name(cls, value: str) -> str:
        """Require a non-empty service name after stripping whitespace."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Invalid tracing service_name: must not be empty")
        return stripped


class SourcesConfig(BaseModel):
    """Documentation sources configuration."""

    antora_root: str = Field("./antora-docs", description="Path to Antora project root")
    disabled_sources: list[str] = Field(
        default_factory=list,
        description="Repository URLs of playbook sources to exclude from loading and ingestion",
    )


class AntoraSiteConfig(BaseModel):
    """Published Antora site configuration."""

    url: str | None = Field(
        None, description="Base URL of published Antora site for link generation"
    )


class LLMConfig(BaseModel):
    """LLM API configuration."""

    api_url: str = Field("https://api.mistral.ai/v1", description="Base URL for LLM API")
    api_key: str | None = Field(
        None, description="API key for LLM service (resolved from env if ${VAR} syntax)"
    )
    timeout: int = Field(120, ge=1, le=600, description="API timeout in seconds")


class BM25Config(BaseModel):
    """BM25 retrieval configuration."""

    k1: float = Field(1.5, ge=0.0, description="BM25 k1 parameter")
    b: float = Field(0.75, ge=0.0, le=1.0, description="BM25 b parameter")
    stemming: str = Field("german", description="Snowball stemmer language (or 'none')")
    stopwords: bool = Field(True, description="Enable stopword removal")
    min_token_length: int = Field(2, ge=1, le=10, description="Minimum token length")


class RetrievalConfig(BaseModel):
    """Retrieval configuration."""

    top_k: int = Field(5, ge=1, le=100, description="Number of chunks to retrieve")
    mode: Literal["hybrid", "semantic", "bm25"] = Field(
        "hybrid", description="Default retrieval mode"
    )
    rrf_k: int = Field(60, ge=1, description="RRF damping constant")
    prefetch_k: int | None = Field(
        None, ge=1, description="Per-retriever prefetch count (defaults to 4 * top_k)"
    )
    bm25_min_score_ratio: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description=(
            "During hybrid fusion, BM25 results scoring below this ratio of the "
            "best BM25 score are dropped (and the whole BM25 list when its best "
            "score is 0), so lexical noise cannot outvote strong semantic hits. "
            "Set to 0 to disable."
        ),
    )
    bm25: BM25Config = Field(
        default_factory=lambda: BM25Config(),  # type: ignore[call-arg]
        description="BM25-specific configuration",
    )


class GenerationConfig(BaseModel):
    """LLM generation configuration."""

    model: str = Field(
        "mistral-small-latest",
        description=(
            "Chat model name. Sent to the configured ``llm.api_url`` via "
            "pydantic-ai's OpenAI-compatible provider, so any vendor with "
            "an OpenAI-compatible endpoint (e.g. Mistral's ``/v1`` API) "
            "works without an extra provider package."
        ),
    )
    temperature: float = Field(0.3, ge=0.0, le=2.0, description="Sampling temperature")
    max_context_length: int = Field(
        16000,
        ge=1,
        le=1_000_000,
        description=(
            "Maximum tokens of retrieved context sent to the LLM (engine backend). "
            "Must fit the model's context window."
        ),
    )


class PromptsConfig(BaseModel):
    """Prompt configuration."""

    system: str = Field(
        "You are an expert assistant answering questions about technical documentation.",
        description="System prompt",
    )
    user: str = Field(
        "QUESTION: {question}\n\nCONTEXT:\n{context}\n\nAnswer the question based only on the context above.",
        description="User prompt template",
    )


class StdioMCPServerConfig(BaseModel):
    """Configuration for an MCP server reached over stdio.

    ``command`` is the executable name (e.g. ``uvx``) and ``args`` are its
    arguments, mirroring pydantic-ai's stdio transport convention. The runtime
    itself (e.g. ``uvx`` and     the server package) must be provided by the host;
    DocOracle does not install it.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Unique server name, used in logs and errors")
    transport: Literal["stdio"]
    command: str = Field(description="Executable that speaks MCP over stdio (e.g. 'uvx')")
    args: list[str] = Field(default_factory=list, description="Arguments passed to ``command``")
    env: dict[str, str] = Field(
        default_factory=dict, description="Extra environment variables for the subprocess"
    )
    enabled: bool = Field(True, description="Whether to connect this server")


class StreamableHTTPMCPServerConfig(BaseModel):
    """Configuration for an MCP server reached over streamable HTTP."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Unique server name, used in logs and errors")
    transport: Literal["streamable-http"]
    url: str = Field(description="Streamable HTTP endpoint of the MCP server")
    headers: dict[str, str] = Field(
        default_factory=dict, description="Extra HTTP headers sent with each request"
    )
    verify: bool = Field(True, description="Verify TLS certificates for HTTPS endpoints")
    enabled: bool = Field(True, description="Whether to connect this server")


MCPServerConfig = Annotated[
    StdioMCPServerConfig | StreamableHTTPMCPServerConfig,
    Field(discriminator="transport"),
]


class AgentConfig(BaseModel):
    """Agent backend configuration."""

    timezone: str = Field(
        "UTC",
        description=(
            "IANA timezone name used by the agent's current-time tool "
            "(e.g. 'Europe/Berlin'; defaults to 'UTC')."
        ),
    )
    max_requests: int = Field(
        12,
        ge=1,
        le=100,
        description=(
            "Maximum number of model requests per agent run. Caps tool-call "
            "loops; pydantic-ai's default is 50."
        ),
    )
    max_tool_calls: int = Field(
        10,
        ge=1,
        le=100,
        description="Maximum number of successful tool calls per agent run.",
    )
    mcp_servers: list[MCPServerConfig] = Field(
        default_factory=list,
        description=(
            "MCP servers whose tools the agent may use. Each entry selects 'stdio' "
            "or 'streamable-http' and carries only that transport's fields. Enabled "
            "servers are connected at startup and their metadata is snapshotted; "
            "tools are mounted per question only when metadata-based routing clearly "
            "matches the request, otherwise the agent falls back to document search."
        ),
    )

    @field_validator("timezone")
    @classmethod
    def _valid_timezone(cls, value: str) -> str:
        """Reject unknown IANA timezone names during configuration loading."""
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(
                f"Invalid timezone {value!r}: expected an IANA name such as "
                "'UTC' or 'Europe/Berlin'"
            ) from exc
        return value

    @model_validator(mode="after")
    def _unique_server_names(self) -> "AgentConfig":
        """Reject duplicate server names, which are used in logs and errors."""
        seen: set[str] = set()
        for server in self.mcp_servers:
            if server.name in seen:
                raise ValueError(f"Duplicate MCP server name: {server.name!r}")
            seen.add(server.name)
        return self


class DocOracleConfig(BaseModel):
    """Answer-backend selection."""

    backend: Literal["engine", "agent"] = Field(
        "engine",
        description="Answer backend: 'engine' (deterministic) or 'agent' (tool-using)",
    )
    agent: AgentConfig = Field(
        default_factory=lambda: AgentConfig(),  # type: ignore[arg-type]
        description="Agent backend configuration (timezone, MCP servers)",
    )


# =============================================================================
# MAIN CONFIG WITH ENV VAR RESOLUTION
# =============================================================================


def _resolve_env_var(value: Any) -> Any:
    """Resolve ``${ENV_VAR}`` syntax in a single value.

    Returns the original string unchanged if the env var is not set; the
    caller (``Config.from_yaml``) will then accept it as a literal value
    and any downstream consumer (``resolve_api_key``) will report the
    missing key with a clear error.
    """
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        env_var = value[2:-1]
        return os.environ.get(env_var, value)
    return value


def resolve_api_key(config: "Config", *, chat: bool = False) -> str:
    """Resolve the API key for embeddings, or for chat models with ``chat=True``.

    Lookup order:
      1. ``config.embedding.api_key`` (``config.llm.api_key`` for chat).
      2. ``config.llm.api_key`` (``config.embedding.api_key`` for chat).
      3. ``LLM_API_KEY`` environment variable.
      4. ``MISTRAL_API_KEY`` environment variable (backward compatibility).

    Config values may be literal or use ``${VAR}`` syntax.

    Raises:
        ValueError: if no key is found anywhere.
    """
    candidates = [config.embedding.api_key, config.llm.api_key]
    if chat:
        candidates.reverse()
    for api_key in candidates:
        if api_key and api_key.startswith("${") and api_key.endswith("}"):
            api_key = os.environ.get(api_key[2:-1])
        if api_key:
            return api_key

    # Try environment variables
    if env_key := os.environ.get("LLM_API_KEY") or os.environ.get("MISTRAL_API_KEY"):
        return env_key

    raise ValueError(
        "API key not found. Set LLM_API_KEY environment variable "
        "(or MISTRAL_API_KEY for backward compatibility)."
    )


def _resolve_env_vars_recursive(data: Any) -> Any:
    """Recursively resolve ${ENV_VAR} syntax in config data."""
    if isinstance(data, dict):
        return {k: _resolve_env_vars_recursive(v) for k, v in data.items()}  # type: ignore[return-value]
    elif isinstance(data, list):
        return [_resolve_env_vars_recursive(item) for item in data]  # type: ignore[return-value]
    else:
        return _resolve_env_var(data)


class Config(BaseModel):
    """Main configuration for DocOracle.

    This is the root configuration model that contains all nested configurations.
    It can be loaded from a YAML file or created with defaults.

    Environment variables in ${VAR} syntax are resolved automatically.
    """

    embedding: EmbeddingConfig = Field(default_factory=lambda: EmbeddingConfig())  # type: ignore[arg-type]
    vector_store: VectorStoreConfig = Field(default_factory=lambda: VectorStoreConfig())  # type: ignore[arg-type]
    request_log: RequestLogConfig = Field(default_factory=lambda: RequestLogConfig())  # type: ignore[arg-type]
    tracing: TracingConfig = Field(default_factory=lambda: TracingConfig())  # type: ignore[arg-type]
    sources: SourcesConfig = Field(default_factory=lambda: SourcesConfig())  # type: ignore[arg-type]
    antora_site: AntoraSiteConfig = Field(default_factory=lambda: AntoraSiteConfig())  # type: ignore[arg-type]
    llm: LLMConfig = Field(default_factory=lambda: LLMConfig())  # type: ignore[arg-type]
    retrieval: RetrievalConfig = Field(default_factory=lambda: RetrievalConfig())  # type: ignore[arg-type]
    generation: GenerationConfig = Field(default_factory=lambda: GenerationConfig())  # type: ignore[arg-type]
    prompts: PromptsConfig = Field(default_factory=lambda: PromptsConfig())  # type: ignore[arg-type]
    docoracle: DocOracleConfig = Field(default_factory=lambda: DocOracleConfig())  # type: ignore[arg-type]

    @classmethod
    def from_yaml(cls, config_path: str = "config.yaml") -> "Config":
        """Load configuration from a YAML file.

        Args:
            config_path: Path to YAML config file

        Returns:
            Validated Config instance
        """
        env_file = Path(config_path).expanduser().resolve().parent / ".env"
        if env_file.is_file():
            load_dotenv(env_file)

        yaml_config: dict[str, Any] = {}
        try:
            with open(config_path) as f:
                yaml_config = yaml.safe_load(f) or {}
        except FileNotFoundError:
            yaml_config = {}

        # Resolve ${ENV_VAR} syntax recursively
        yaml_config = _resolve_env_vars_recursive(yaml_config)

        # Create config from dict. If the YAML has invalid values (wrong
        # type, out-of-range number, etc.), pydantic raises ValidationError.
        # We let it propagate so the caller sees a clear error rather than
        # silently running with defaults that ignore their config.
        return cls(**yaml_config)


# =============================================================================
# CONFIG LOADING
# =============================================================================


def get_config(config_path: str = "config.yaml") -> Config:
    """Get the configuration, loading from YAML if the file exists.

    Args:
        config_path: Path to YAML config file

    Returns:
        Validated Config instance
    """
    return Config.from_yaml(config_path)
