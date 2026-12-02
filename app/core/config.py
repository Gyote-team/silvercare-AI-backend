"""환경 변수와 .env 파일에서 서버 설정을 읽는다."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """환경 변수와 .env 파일에서 읽는 서버 설정."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str
    ai_internal_token: SecretStr = Field(min_length=1)
    # 아래 두 검증기가 storage_type을 읽으므로 storage_local_root, s3_bucket보다 먼저 둔다.
    storage_type: Literal["local", "s3"] = "local"
    # local이면 필수다.
    storage_local_root: str = Field(default="", validate_default=True)
    # s3이면 필수다.
    s3_bucket: str = Field(default="", validate_default=True)
    aws_region: str = "ap-northeast-2"
    # MinIO 같은 S3 호환 저장소의 주소. 비어 있으면 AWS 기본 주소를 쓴다.
    s3_endpoint: str | None = None
    llm_provider: str = "openai"
    # 결과 문서 작업이 아닌 VLM 파이프라인도 이 설정을 사용하므로, 실제 호출 시점에만 키를 검증한다.
    llm_api_key: SecretStr | None = None
    llm_base_url: str = Field(default="https://api.openai.com/v1", min_length=1)
    llm_model: str = Field(default="gpt-5.6-sol", min_length=1)
    llm_timeout_seconds: float = Field(default=90, gt=0, le=120)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_temperature: float = Field(default=0.2, ge=0, le=1)
    llm_reasoning_effort: str = "low"
    document_render_dpi: int = Field(default=150, gt=0)
    document_max_pages: int = Field(default=30, gt=0)
    # 문서 원본 최대 크기. Spring 업로드 상한(max-file-size: 20MB)과 같다.
    document_max_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
    document_max_page_side_px: int = Field(default=2048, gt=0)
    document_analysis_stale_minutes: int = Field(default=360, gt=0)
    document_analysis_max_workers: int = Field(default=2, gt=0)
    document_analysis_resume_on_startup: bool = True
    document_analysis_resume_pending_minutes: int = Field(default=10, gt=0)
    document_analysis_resume_limit: int = Field(default=100, gt=0)
    openai_api_key: SecretStr | None = None
    stt_api_key: SecretStr | None = None
    stt_base_url: str = "https://api.openai.com/v1"
    stt_model: str = "gpt-transcribe"
    stt_timeout_seconds: float = Field(default=180, gt=0, le=300)
    stt_lease_seconds: int = Field(default=600, gt=0)
    stt_db_retry_seconds: float = Field(default=5, gt=0, le=60)
    stt_max_transcript_chars: int = Field(default=100000, gt=0, le=1000000)
    previsit_summary_api_key: SecretStr | None = None
    previsit_summary_model: str = "gpt-5.6-sol"
    previsit_summary_base_url: str = "https://api.openai.com/v1"
    previsit_summary_timeout_seconds: float = Field(default=90, gt=0, le=90)
    openai_vlm_model: str = Field(default="gpt-5.6-sol", min_length=1)
    openai_vlm_reasoning_effort: Literal["none", "low", "medium", "high", "xhigh", "max"] = "high"
    openai_vlm_max_output_tokens: int = Field(default=16000, gt=0)
    openai_vlm_timeout_seconds: float = Field(default=180, gt=0)
    openai_vlm_connect_timeout_seconds: float = Field(default=10, gt=0)
    openai_vlm_max_retries: int = Field(default=2, ge=0)
    openai_vlm_retry_backoff_seconds: float = Field(default=1.0, ge=0)
    # 문서 조각 임베딩 전용 키. OPENAI_API_KEY 등 다른 키로 대체하지 않는다.
    embedding_api_key: SecretStr | None = None
    embedding_model: str = Field(default="text-embedding-3-small", min_length=1)
    embedding_timeout_seconds: float = Field(default=30, gt=0)
    embedding_max_retries: int = Field(default=2, ge=0, le=5)
    embedding_retry_backoff_seconds: float = Field(default=1.0, ge=0)
    embedding_batch_size: int = Field(default=100, gt=0, le=2048)
    chat_retrieval_enabled: bool = True
    chat_retrieval_top_k: int = Field(default=8, gt=0, le=40)
    chat_retrieval_min_similarity: float = Field(default=0.30, ge=-1, le=1)
    # AI 작업 재시도 상한. 첫 실행은 execution_no 1이므로 재시도 횟수는 execution_no - 1이다.
    operation_max_retries: int = Field(default=3, ge=0, le=10)
    operation_retry_worker_enabled: bool = True
    operation_retry_batch_size: int = Field(default=10, gt=0, le=100)
    # 워커가 대기 중인 재시도를 다시 확인하는 주기다. 재시도 API가 즉시 깨우므로
    # 이 주기는 다른 프로세스가 남긴 실행과 기동 전에 쌓인 실행을 위한 것이다.
    operation_retry_poll_interval_seconds: float = 5.0

    # 모델 검증기는 오류 메시지에 다른 설정값까지 찍을 수 있어, 저장소 설정은 필드마다 검증한다.
    @field_validator("storage_type", "aws_region", "s3_endpoint", mode="before")
    @classmethod
    def _blank_to_default(cls, value: object, info: ValidationInfo) -> object:
        # .env.example을 복사하면 값 없는 줄이 빈 문자열로 들어온다.
        if isinstance(value, str) and not value.strip():
            return cls.model_fields[info.field_name].default
        return value

    @field_validator("storage_local_root")
    @classmethod
    def _require_local_root(cls, value: str, info: ValidationInfo) -> str:
        if info.data.get("storage_type") == "local" and not value:
            raise ValueError("STORAGE_TYPE=local requires STORAGE_LOCAL_ROOT")
        return value

    @field_validator("s3_bucket")
    @classmethod
    def _require_bucket(cls, value: str, info: ValidationInfo) -> str:
        value = value.strip()
        if info.data.get("storage_type") == "s3" and not value:
            raise ValueError("STORAGE_TYPE=s3 requires S3_BUCKET")
        return value

    @model_validator(mode="after")
    def validate_stt_lease(self):
        """전사 전체 제한 시간과 자식 종료 여유보다 임대가 짧으면 기동을 거절한다."""
        if self.stt_lease_seconds <= self.stt_timeout_seconds + 30:
            raise ValueError("STT_LEASE_SECONDS must exceed STT_TIMEOUT_SECONDS + 30")
        return self


@lru_cache
def get_settings() -> Settings:
    """설정을 한 번만 읽어 재사용한다."""
    return Settings()
