from decimal import Decimal
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Load credentials at runtime only. Never serialize this object into telemetry."""

    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", extra="ignore", hide_input_in_errors=True
    )
    anthropic_api_key: SecretStr = Field(default=SecretStr(""), repr=False, exclude=True)
    sentry_dsn: SecretStr = Field(default=SecretStr(""), repr=False, exclude=True)
    sentry_environment: str = "development"
    sentry_traces_sample_rate: float = Field(default=1, ge=0, le=1)
    sentry_capture_content: bool = False
    executor_model: str = "claude-sonnet-4-6"
    summarizer_model: str = "claude-sonnet-4-6"
    compaction_threshold: int = Field(default=4096, ge=32, le=100000)
    context_target_tokens: int = Field(default=8192, ge=64, le=100000)
    summary_token_budget: int = Field(default=512, ge=16, le=4096)
    executor_max_output_tokens: int = Field(default=1024, ge=64, le=4096)
    model_request_timeout_seconds: int = Field(default=60, ge=1, le=180)
    max_model_calls_per_episode: int = Field(default=30, ge=1, le=30)
    max_experiment_cost_usd: Decimal = Field(default=Decimal("5"), gt=0, le=100)
    database_url: str = "sqlite:///./data/memorycrime.db"
    results_root: Path = ROOT / "results"

    def database_path(self) -> Path:
        if not self.database_url.startswith("sqlite:///"):
            raise ValueError("This CLI supports file-backed SQLite only")
        path = Path(self.database_url.removeprefix("sqlite:///"))
        return path if path.is_absolute() else ROOT / path
