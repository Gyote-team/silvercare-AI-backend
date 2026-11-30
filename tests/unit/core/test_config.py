"""서버 설정의 기본값을 검증한다."""

import pytest
from pydantic import SecretStr, ValidationError

from app.core.config import Settings


def test_embedding_key_does_not_fall_back_to_other_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPENAI_API_KEY나 LLM_API_KEY만 있으면 임베딩 키는 비어 있다."""
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("LLM_API_KEY", "sk-llm")

    settings = Settings(
        _env_file=None,
        database_url="postgresql+psycopg://localhost/test",
        ai_internal_token=SecretStr("test-token"),
        storage_local_root="./data",
    )

    assert settings.embedding_api_key is None
    assert settings.embedding_model == "text-embedding-3-small"


@pytest.fixture
def storage_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """저장소 관련 환경 변수를 모두 지운다."""
    for name in ("STORAGE_TYPE", "STORAGE_LOCAL_ROOT", "S3_BUCKET", "AWS_REGION", "S3_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _load() -> Settings:
    """.env를 읽지 않고 환경 변수에서 저장소 설정을 읽는다."""
    return Settings(
        _env_file=None,
        database_url="postgresql+psycopg://user:private-password@localhost/test",
        ai_internal_token=SecretStr("private-token"),
    )


@pytest.mark.parametrize("blank", [None, "", "  "])
def test_blank_storage_settings_use_defaults(
    storage_env: pytest.MonkeyPatch, blank: str | None
) -> None:
    """저장소 설정이 없거나 비어 있으면 local이고, 리전은 기본값, 엔드포인트는 없다."""
    storage_env.setenv("STORAGE_LOCAL_ROOT", "./data")
    if blank is not None:
        for name in ("STORAGE_TYPE", "S3_BUCKET", "AWS_REGION", "S3_ENDPOINT"):
            storage_env.setenv(name, blank)

    settings = _load()

    assert settings.storage_type == "local"
    assert settings.storage_local_root == "./data"
    assert settings.s3_bucket == ""
    assert settings.aws_region == "ap-northeast-2"
    assert settings.s3_endpoint is None


def test_s3_settings_are_read_without_local_root(storage_env: pytest.MonkeyPatch) -> None:
    """s3면 local 폴더 없이도 설정을 읽는다."""
    storage_env.setenv("STORAGE_TYPE", "s3")
    storage_env.setenv("S3_BUCKET", "test-bucket")
    storage_env.setenv("AWS_REGION", "us-east-1")
    storage_env.setenv("S3_ENDPOINT", "http://localhost:9000")
    storage_env.setenv("STORAGE_LOCAL_ROOT", "")

    settings = _load()

    assert (settings.storage_type, settings.s3_bucket) == ("s3", "test-bucket")
    assert settings.aws_region == "us-east-1"
    assert settings.s3_endpoint == "http://localhost:9000"


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"STORAGE_TYPE": "s3"}, "S3_BUCKET"),
        ({"STORAGE_TYPE": "s3", "S3_BUCKET": ""}, "S3_BUCKET"),
        ({"STORAGE_TYPE": "s3", "S3_BUCKET": "  "}, "S3_BUCKET"),
        ({}, "STORAGE_LOCAL_ROOT"),
        ({"STORAGE_TYPE": "local", "STORAGE_LOCAL_ROOT": ""}, "STORAGE_LOCAL_ROOT"),
        ({"STORAGE_TYPE": "gcs", "STORAGE_LOCAL_ROOT": "./data"}, "storage_type"),
    ],
)
def test_invalid_storage_settings_fail_without_leaking_other_values(
    storage_env: pytest.MonkeyPatch, env: dict[str, str], message: str
) -> None:
    """저장소 설정이 잘못되면 실패하고, 오류 메시지에 다른 설정값은 없다."""
    for name, value in env.items():
        storage_env.setenv(name, value)

    with pytest.raises(ValidationError, match=message) as error:
        _load()

    assert "private" not in str(error.value)


def _default(name: str) -> object:
    """.env와 환경 변수를 읽지 않고 필드 기본값만 꺼낸다."""
    return Settings.model_fields[name].default


def test_stale_minutes_default_exceeds_worst_analysis_time() -> None:
    """멈춘 분석 판단 시간의 기본값이 기본 설정의 최악 분석 시간보다 길다."""
    attempts = _default("openai_vlm_max_retries") + 1
    per_attempt = _default("openai_vlm_connect_timeout_seconds") + _default(
        "openai_vlm_timeout_seconds"
    )
    backoff = _default("openai_vlm_retry_backoff_seconds") * (
        2 ** _default("openai_vlm_max_retries") - 1
    )
    worst_seconds = _default("document_max_pages") * (attempts * per_attempt + backoff)

    assert _default("document_analysis_stale_minutes") * 60 > worst_seconds
