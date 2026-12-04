from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import SecretStr

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: SecretStr
    phoenix_collector_endpoint: str = "http://localhost:6006/v1/traces"
    q_url: str = "http://localhost:6333"
    r_url: str = "redis://localhost:6379/0"
    collection_name: str
    llm_model: str = "gpt-6-luna"
    embed_dim: int = 384
    session_ttl_seconds: int = 3600
    rate_limit_per_min: int = 5
    rate_expire_sec: int = 60
    token_limit_per_session: int = 20000
    dense_model_id: str = "intfloat/multilingual-e5-small"
    sparse_model_id: str = "Qdrant/bm25"
    reranker_model_id: str = "jinaai/jina-reranker-v2-base-multilingual"
    nli_model_id: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
    dense_limit: int = 7
    sparse_limit: int = 7
    query_limit: int = 5
    return_limit: int = 3
    parent_max_tokens: int = 1024
    child_max_tokens: int = 316
    max_file_number: int = 10
    max_file_size_mb: int = 10
    supported_files: set[str] = {".pdf", ".pptx", ".docx", ".xlsx"}
    tracing_enabled: bool = False
    log_dir: str