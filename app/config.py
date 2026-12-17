from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        extra='ignore',
    )

    openai_api_key: str = ""
    openai_base_url: str = "https://api.deepseek.com"
    default_model: str = "deepseek-v4.1-flash-1017"

    redis_url: str = "redis://localhost:6379/0"

    threshold: float = 0.5
    top_k: int = 5
    rerank_top_n: int = 3
    max_upload_bytes: int = 10 * 1024 * 1024
    sse_max_rounds: int = 180
    sse_poll_interval: float = 1.0

settings = Settings()
