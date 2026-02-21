from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    APP_NAME: str = "Sentiment Analysis API"
    VERSION: str = "1.0.0"
    DEBUG: bool = False

    # Model
    MODEL_TYPE: str = "bert"          # "baseline" or "bert"
    MODEL_PATH: str = "./models"

    # Redis cache
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    CACHE_TTL: int = 3600             # seconds

    # Database
    DATABASE_URL: str = "sqlite:///./sentiment.db"

    # API limits
    MAX_TEXT_LENGTH: int = 5000
    MAX_BATCH_SIZE: int = 100

    class Config:
        env_file = ".env"


settings = Settings()
