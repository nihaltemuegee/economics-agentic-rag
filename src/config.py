import os
from functools import lru_cache

from pydantic import BaseModel


class Settings(BaseModel):
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    sample_docs_path: str = "data/economic_docs"


@lru_cache
def get_settings() -> Settings:
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        sample_docs_path=os.getenv("SAMPLE_DOCS_PATH", "data/economic_docs"),
    )
