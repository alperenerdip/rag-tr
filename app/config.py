from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import SecretStr

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: SecretStr
    q_url: str = "http://localhost:6333"
    r_url: str = "redis://localhost:6379/0"
    collection_name: str
    llm_model: str = "gpt-6-luna"
    evaluation_model: str = "gpt-6.1-terra"
    embed_dim: int = 768
    session_ttl_seconds: int = 3600
    rate_limit_per_min: int = 5
    rate_expire_sec: int = 60
    token_limit_per_session: int = 20000
    dense_model_id: str = "intfloat/multilingual-e5-base"
    sparse_model_id: str = "Qdrant/bm25"
    reranker_model_id: str = "jinaai/jina-reranker-v2-base-multilingual"
    dense_limit: int = 7
    sparse_limit: int = 7
    query_limit: int = 5
    return_limit: int = 3
    parent_max_tokens: int = 1024
    child_max_tokens: int = 316
    max_tokens: int = 512
    max_file_number: int = 10
    max_file_size_mb: int = 10
    supported_files: set[str] = {".pdf", ".pptx", ".docx", ".xlsx"}
    log_dir: str
    chunk_dir: str
    dataset_dir: str
    save_chunks: bool