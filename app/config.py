"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Centralized, validated settings for ATRAS."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "ATRAS Multi-Agent AI Exam Mentor"
    app_version: str = "0.1.0"
    log_level: str = "INFO"

    # LLM (Groq)
    groq_api_key: str = Field(default="", repr=False)
    groq_model: str = "llama-3.3-70b-versatile"
    groq_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    groq_timeout_seconds: int = Field(default=30, ge=5, le=180)
    groq_max_retries: int = Field(default=2, ge=0, le=5)

    # Paths & Persistence
    data_dir: Path = Path("data/syllabus")
    artifacts_dir: Path = Path("artifacts")
    faiss_index_dir: Path = Path("artifacts/faiss_index")
    database_url: str = "sqlite:///artifacts/atras.db"
    checkpoint_db_path: Path = Path("artifacts/checkpoints.db")

    # RAG Settings
    embedding_model: str = "all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    use_reranker: bool = True
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)
    retrieval_top_k: int = Field(default=12, ge=3, le=50)
    rerank_top_k: int = Field(default=4, ge=1, le=15)
    min_rerank_score: float = -2.0
    min_semantic_score: float = 0.25
    max_upload_size_mb: int = Field(default=20, ge=1, le=100)

    # Performance Thresholds (percentage)
    threshold_needs_improvement: float = Field(default=50.0, gt=0.0, lt=100.0)
    threshold_moderate: float = Field(default=70.0, gt=0.0, lt=100.0)
    threshold_good: float = Field(default=85.0, gt=0.0, le=100.0)

    # Backend / Frontend / MCP
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_base_url: str = "http://localhost:8000"
    enable_mcp: bool = True
    mcp_timeout_seconds: int = Field(default=30, ge=5, le=120)

    # MLflow
    mlflow_enabled: bool = True
    mlflow_tracking_uri: str = "sqlite:///artifacts/mlflow.db"
    mlflow_experiment_name: str = "ATRAS-Exam-Mentor"

    @model_validator(mode="after")
    def validate_settings(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if not (
            self.threshold_needs_improvement
            < self.threshold_moderate
            < self.threshold_good
        ):
            raise ValueError(
                "Performance thresholds must satisfy: "
                "needs_improvement < moderate < good"
            )
        return self

    def resolve_path(self, path: Path) -> Path:
        """Resolve relative paths against the repository root."""
        return path if path.is_absolute() else (BASE_DIR / path).resolve()

    @property
    def resolved_data_dir(self) -> Path:
        return self.resolve_path(self.data_dir)

    @property
    def resolved_artifacts_dir(self) -> Path:
        return self.resolve_path(self.artifacts_dir)

    @property
    def resolved_faiss_index_dir(self) -> Path:
        return self.resolve_path(self.faiss_index_dir)

    @property
    def resolved_checkpoint_db_path(self) -> Path:
        return self.resolve_path(self.checkpoint_db_path)

    @property
    def resolved_database_url(self) -> str:
        if self.database_url.startswith("sqlite:///") and not self.database_url.startswith(
            "sqlite:////"
        ):
            raw_path = self.database_url.removeprefix("sqlite:///")
            if raw_path == ":memory:":
                return self.database_url
            p = Path(raw_path)
            if not p.is_absolute():
                p = (BASE_DIR / p).resolve()
            return f"sqlite:///{p.as_posix()}"
        return self.database_url

    @property
    def resolved_mlflow_tracking_uri(self) -> str:
        if self.mlflow_tracking_uri.startswith(
            "sqlite:///"
        ) and not self.mlflow_tracking_uri.startswith("sqlite:////"):
            raw_path = self.mlflow_tracking_uri.removeprefix("sqlite:///")
            p = Path(raw_path)
            if not p.is_absolute():
                p = (BASE_DIR / p).resolve()
            return f"sqlite:///{p.as_posix()}"
        return self.mlflow_tracking_uri

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        self.resolved_data_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_faiss_index_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings

