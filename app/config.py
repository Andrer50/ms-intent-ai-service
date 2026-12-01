import os
from typing import List, Union
from dotenv import load_dotenv, find_dotenv
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv(find_dotenv(usecwd=True))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    SERVICE_NAME: str = "ms-intent-ai-service"
    VERSION: str = "2.0.0"
    MODEL_VERSION: str = "intent-v2.0.0"
    PORT: int = 8086
    HOST: str = "0.0.0.0"

    MODEL_PATH: str = "models_saved/intent_pipeline_v2.joblib"
    DATASET_PATH: str = "app/ml/data/dataset_comentarios_basic21_v2.csv"
    CONFIDENCE_THRESHOLD: float = 0.55
    PREDICTIONS_LOG_PATH: str = "logs/predictions.jsonl"

    CORS_ORIGINS: Union[List[str], str] = ["*"]

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, v: Union[List[str], str]) -> List[str]:
        if isinstance(v, str):
            return [origin.strip() for origin in v.split(",") if origin.strip()]
        return v


settings = Settings()
