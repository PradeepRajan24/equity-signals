"""Application settings loaded from environment variables."""

from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Database — all required; no defaults to prevent silent misconfiguration
    database_url: str
    postgres_user: str = "signals"
    postgres_password: SecretStr
    postgres_db: str = "equity_signals"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # Zerodha Kite
    kite_api_key: str = ""
    kite_api_secret: SecretStr = SecretStr("")
    kite_access_token: str = ""
    kite_totp_secret: SecretStr = SecretStr("")
    kite_user_id: str = ""
    kite_password: SecretStr = SecretStr("")

    # Angel One (fallback)
    angel_api_key: str = ""
    angel_client_id: str = ""
    angel_password: SecretStr = SecretStr("")
    angel_totp_secret: SecretStr = SecretStr("")

    # Telegram
    telegram_bot_token: SecretStr = SecretStr("")
    telegram_chat_ids: str = ""  # comma-separated chat IDs

    # API — key is required and must be ≥32 characters
    api_secret_key: SecretStr = Field(min_length=32)
    api_rate_limit_per_minute: int = 100

    # CORS — comma-separated list of allowed origins; empty disables CORS entirely
    cors_allowed_origins: str = ""

    @field_validator("api_secret_key", mode="before")
    @classmethod
    def _check_api_key_not_placeholder(cls, v: object) -> object:
        known_bad = "change-this-to-a-secure-random-string"
        val = v.get_secret_value() if hasattr(v, "get_secret_value") else str(v)
        if val == known_bad:
            raise ValueError(
                "API_SECRET_KEY must be changed from the placeholder value"
            )
        return v

    # ML
    model_dir: str = "./models"
    active_model_version: str = ""

    # Feature engineering
    label_threshold_pct: float = 0.3
    label_horizon_minutes: int = 15
    confidence_threshold_pct: float = 65.0

    # Risk filters
    min_average_daily_volume: int = 500_000
    max_atr_multiplier: float = 2.0
    event_filter_days_before: int = 3
    event_filter_days_after: int = 1

    # Monitoring
    drift_psi_threshold: float = 0.2
    accuracy_min_threshold: float = 0.50

    # Logging
    log_level: str = "INFO"

    @property
    def telegram_chat_id_list(self) -> list[int]:
        if not self.telegram_chat_ids:
            return []
        return [int(cid.strip()) for cid in self.telegram_chat_ids.split(",") if cid.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
