"""Configuration management for Paperless-AI."""

import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from config.metadata_guidance import MetadataGuidance, load_metadata_guidance_from_mapping

ENV_FILE = ".env"
DEFAULT_CONFIG_FILE = "config.yaml"
CONFIG_FILE_ENV_VAR = "PAPERLESS_AI_CONFIG_FILE"


class PaperlessSettings(BaseModel):
    """Paperless-ngx connection settings."""

    model_config = ConfigDict(extra="ignore")

    url: str = Field(..., description="URL of the Paperless-ngx instance")
    api_token: str = Field(..., description="API token for Paperless-ngx")

    @field_validator("url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        """Ensure URL doesn't end with a trailing slash."""
        return v.rstrip("/")


class CodexSettings(BaseModel):
    """Codex CLI settings."""

    model_config = ConfigDict(extra="ignore")

    command: str = Field(default="codex", description="Path to Codex CLI")
    model: str | None = Field(default="gpt-5", description="Codex model to use")
    timeout: int = Field(default=120, description="Timeout for Codex responses in seconds")
    max_content_chars: int = Field(
        default=2000,
        description="Maximum characters of document content to send to Codex",
    )
    reasoning_effort: str | None = Field(
        default="minimal",
        description='Codex reasoning effort passed via "--config model_reasoning_effort=<value>"',
    )


class AttachmentSettings(BaseModel):
    """Document attachment settings."""

    model_config = ConfigDict(extra="ignore")

    enabled: bool = Field(
        default=True,
        description="Download supported Paperless document files for agent context",
    )
    max_bytes: int = Field(
        default=20_000_000,
        description="Maximum downloaded document attachment size in bytes",
    )
    supported_mime_types: list[str] = Field(
        default_factory=lambda: ["application/pdf", "image/jpeg", "image/png"],
        description="MIME types that can be supplied as document attachments",
    )

    @field_validator("supported_mime_types")
    @classmethod
    def normalize_supported_mime_types(cls, v: list[str]) -> list[str]:
        """Normalize MIME types loaded from the YAML list."""
        return [item.strip().lower() for item in v if item.strip()]


class OmlxSettings(BaseModel):
    """Local inference via an oMLX (OpenAI-compatible) server.

    The pipeline runs up to five stages per document; each stage's model is configurable:
    vision description (documents without usable OCR), similar-document retrieval
    (embeddings), fact extraction, a decision model for document type and tags, and a chat
    model for title, date, correspondent and storage path.
    """

    model_config = ConfigDict(extra="ignore")

    url: str = Field(default="http://localhost:8000", description="oMLX server base URL")
    api_key: str | None = Field(default=None, description="oMLX API key (from OMLX_API_KEY)")
    timeout: int = Field(default=900, ge=1, description="Per-request timeout in seconds")
    max_content_chars: int = Field(default=5000, ge=500, description="Max OCR chars per prompt")
    min_ocr_chars: int = Field(
        default=100,
        ge=0,
        description="Below this many OCR characters the vision model reads the page instead",
    )
    vision_model: str | None = Field(
        default="Qwen3.5-9B-MLX-4bit",
        description="Vision model used to transcribe/describe documents without usable OCR",
    )
    extract_model: str = Field(
        default="Qwen3.5-9B-MLX-4bit", description="Chat model that extracts document facts"
    )
    decision_model: str | None = Field(
        default="clef-flash-4bit",
        description="Decision model for document type and tags (null: use chat_model)",
    )
    chat_model: str = Field(
        default="Qwen3.5-9B-MLX-4bit",
        description="Chat model for title, date, correspondent and storage path",
    )
    embedding_model: str | None = Field(
        default="Qwen3-Embedding-0.6B-8bit",
        description="Embedding model for similar-document examples (null disables)",
    )
    date_model: str | None = Field(
        default="Qwen3.5-9B-MLX-4bit",
        description="Model for a dedicated document-date question (null: classifier's date)",
    )
    date_vision: bool = Field(
        default=True, description="Show the date model the first page image when available"
    )
    examples: int = Field(default=8, ge=0, description="Similar labelled documents to show")
    index_path: str = Field(
        default=".paperless-ai/embeddings.json",
        description="Local cache of document embeddings for similar-document retrieval",
    )
    correspondent_shortlist: int = Field(
        default=15, ge=2, le=50, description="Correspondent candidates offered per decision"
    )
    tag_threshold: float = Field(default=0.5, gt=0, lt=1)
    classify_samples: int = Field(
        default=1,
        ge=1,
        le=9,
        description="Classifier samples to majority-vote (>1 samples at classify_temperature)",
    )
    classify_temperature: float = Field(
        default=0.7, ge=0, description="Sampling temperature when classify_samples > 1"
    )
    decide_storage_path: bool = Field(
        default=False, description="Let the decision model choose the storage path"
    )
    swap_models: bool = Field(
        default=False,
        description="Unload each model before switching to another (for models that don't fit "
        "in memory together; slower)",
    )
    thinking: bool = Field(default=False, description="Let the chat model reason first")
    thinking_budget: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, ge=1)
    presence_penalty: float | None = None


class ProcessingSettings(BaseModel):
    """Document processing settings."""

    model_config = ConfigDict(extra="ignore")

    delay_between_documents_seconds: float = Field(
        default=0,
        ge=0,
        description="Delay between document analyses in seconds (0 disables delay)",
    )
    backfill_comparison_version: str = Field(
        default="1",
        description=("Marker stored on processed documents for custom-field query backfills"),
    )


class Settings(BaseModel):
    """Application settings loaded from YAML plus environment secrets."""

    model_config = ConfigDict(extra="ignore")

    paperless: PaperlessSettings
    agent: Literal["codex", "omlx"] = Field(default="codex", description="Categorization backend")
    codex: CodexSettings = Field(default_factory=CodexSettings)
    omlx: OmlxSettings = Field(default_factory=OmlxSettings)
    attachments: AttachmentSettings = Field(default_factory=AttachmentSettings)
    metadata_guidance: MetadataGuidance = Field(default_factory=MetadataGuidance)
    processing: ProcessingSettings = Field(default_factory=ProcessingSettings)

    @field_validator("metadata_guidance", mode="before")
    @classmethod
    def parse_metadata_guidance(cls, v: object) -> MetadataGuidance:
        if v is None:
            return MetadataGuidance()
        if isinstance(v, MetadataGuidance):
            return v
        if not isinstance(v, dict):
            raise ValueError("metadata_guidance must be a YAML mapping")
        if not v:
            return MetadataGuidance()
        return load_metadata_guidance_from_mapping(v, path=Path("metadata_guidance"))


def _load_config_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ValueError(f"Configuration file not found: {path}")

    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")
    _reject_yaml_secret(loaded, path=path)
    return loaded


def _reject_yaml_secret(config: Mapping[str, Any], *, path: Path) -> None:
    if "paperless_api_token" in config:
        raise ValueError(
            f"paperless_api_token must not be stored in {path}; use PAPERLESS_API_TOKEN"
        )

    paperless = config.get("paperless")
    if isinstance(paperless, Mapping) and {"api_token", "token", "paperless_api_token"} & set(
        paperless
    ):
        raise ValueError(
            f"Paperless API token must not be stored in {path}; use PAPERLESS_API_TOKEN"
        )

    omlx = config.get("omlx")
    if isinstance(omlx, Mapping) and "api_key" in omlx:
        raise ValueError(f"oMLX API key must not be stored in {path}; use OMLX_API_KEY")


def load_settings(
    *,
    config_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Load settings from YAML configuration and environment secrets."""
    if environ is None:
        env_path = Path.cwd() / ENV_FILE

        if env_path.exists():
            load_dotenv(env_path)
        else:
            print(
                f"Warning: {ENV_FILE} file not found. Reading secrets from process environment.",
                file=sys.stderr,
            )
        environ = os.environ

    if config_path is None:
        config_path = Path(environ.get(CONFIG_FILE_ENV_VAR, DEFAULT_CONFIG_FILE))

    try:
        config = _load_config_file(config_path)
        paperless_config = config.setdefault("paperless", {})
        if not isinstance(paperless_config, dict):
            raise ValueError("paperless must be a YAML mapping")
        paperless_config["api_token"] = environ.get("PAPERLESS_API_TOKEN")
        omlx_config = config.setdefault("omlx", {})
        if not isinstance(omlx_config, dict):
            raise ValueError("omlx must be a YAML mapping")
        if environ.get("OMLX_API_KEY"):
            omlx_config["api_key"] = environ["OMLX_API_KEY"]
        return Settings(**config)
    except (ValidationError, ValueError) as e:
        print(f"Error loading configuration: {e}", file=sys.stderr)
        print("\nConfiguration file:", file=sys.stderr)
        print(f"  - {CONFIG_FILE_ENV_VAR}: optional path to YAML config", file=sys.stderr)
        print(f"  - default: {DEFAULT_CONFIG_FILE}", file=sys.stderr)
        print("\nRequired YAML settings:", file=sys.stderr)
        print("  - paperless.url: URL of your Paperless-ngx instance", file=sys.stderr)
        print("\nRequired secret:", file=sys.stderr)
        print("  - PAPERLESS_API_TOKEN: API token from Paperless", file=sys.stderr)
        print("\nOptional YAML settings:", file=sys.stderr)
        print('  - agent: "codex" (default) or "omlx" for local inference', file=sys.stderr)
        print("  - omlx.url / omlx.*_model: local oMLX server and models", file=sys.stderr)
        print("  - OMLX_API_KEY (secret): oMLX API key", file=sys.stderr)
        print("  - codex.command: Path to Codex CLI (default: codex)", file=sys.stderr)
        print("  - codex.model: Codex model to use (default: gpt-5)", file=sys.stderr)
        print("  - codex.timeout: Timeout in seconds (default: 120)", file=sys.stderr)
        print(
            "  - codex.max_content_chars: Max document chars to analyze (default: 2000)",
            file=sys.stderr,
        )
        print('  - codex.reasoning_effort: Reasoning effort (default: "minimal")', file=sys.stderr)
        print(
            "  - attachments.enabled: Download supported files for context (default: true)",
            file=sys.stderr,
        )
        print(
            "  - attachments.max_bytes: Max attachment size in bytes (default: 20000000)",
            file=sys.stderr,
        )
        print(
            "  - attachments.supported_mime_types: MIME type list "
            "(default: application/pdf, image/jpeg, image/png)",
            file=sys.stderr,
        )
        print(
            "  - metadata_guidance: tag, document type, and storage path guidance "
            "for agent choices",
            file=sys.stderr,
        )
        print(
            "  - processing.delay_between_documents_seconds: Delay between document analyses "
            "(default: 0, disabled)",
            file=sys.stderr,
        )
        print(
            "  - processing.backfill_comparison_version: marker stored for "
            'custom-field query backfills (default: "1")',
            file=sys.stderr,
        )
        sys.exit(1)


# Global settings instance
settings = load_settings()
