"""저장소 구현 선택 테스트. client를 만들기만 하고 요청은 보내지 않는다."""

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from app.core.config import Settings
from app.infrastructure.storage import storage_factory
from app.infrastructure.storage.local_document_storage import LocalDocumentStorage
from app.infrastructure.storage.s3_document_storage import S3DocumentStorage

# 마지막 s3 확인은 import가 실제로 막혔는지 보는 것이다.
_LOCAL_WITHOUT_BOTO3 = """
import sys

for name in ("boto3", "botocore"):
    sys.modules[name] = None

import app.main
import app.workers.voice_worker
from app.core.config import Settings
from app.infrastructure.storage.storage_factory import (
    create_document_storage,
    create_voice_storage,
)

values = dict(_env_file=None, database_url="unused", ai_internal_token="token")
local = Settings(**values, storage_type="local", storage_local_root="root")
print(type(create_document_storage(local)).__name__, type(create_voice_storage(local)).__name__)
try:
    create_document_storage(Settings(**values, storage_type="s3", s3_bucket="test-bucket"))
except ImportError:
    print("ImportError")
"""


@pytest.fixture(autouse=True)
def clear_client_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """테스트끼리 client를 나눠 쓰지 않게 하고, 개인 AWS 설정과 실제 키를 쓰지 않게 한다."""
    for name in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", "missing-config")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "missing-credentials")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "chain-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "chain-secret")
    storage_factory._s3_client.cache_clear()
    yield
    storage_factory._s3_client.cache_clear()


def make_settings(**values: Any) -> Settings:
    """.env를 읽지 않는 설정을 만든다."""
    defaults = {
        "database_url": "unused",
        "ai_internal_token": "token",
        "storage_local_root": "root",
        "storage_type": "s3",
        "s3_bucket": "test-bucket",
    }
    return Settings(_env_file=None, **{**defaults, **values})


def make_client(**values: Any) -> Any:
    """설정으로 만든 S3 저장소의 client를 꺼낸다."""
    storage = storage_factory.create_document_storage(make_settings(**values))
    assert isinstance(storage, S3DocumentStorage)
    return storage._client


def presigned_url(client: Any) -> str:
    """요청을 보내지 않고 실제로 쓸 주소를 만든다."""
    return client.generate_presigned_url("get_object", {"Bucket": "test-bucket", "Key": "a/b.pdf"})


def test_local_does_not_create_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """local이면 LocalDocumentStorage이고 boto3를 쓰지 않는다."""
    session = Mock()
    monkeypatch.setattr("boto3.session.Session", session)

    storage = storage_factory.create_document_storage(make_settings(storage_type="local"))

    assert isinstance(storage, LocalDocumentStorage)
    session.assert_not_called()


def test_local_works_without_boto3() -> None:
    """boto3를 import할 수 없어도 서버와 음성 워커를 불러오고 local 저장소를 만든다.

    이 프로세스는 boto3를 이미 불러왔으므로 새 프로세스에서 import를 막고 확인한다.
    """
    result = subprocess.run(
        [sys.executable, "-c", _LOCAL_WITHOUT_BOTO3],
        cwd=Path(__file__).parents[3],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["LocalDocumentStorage", "LocalVoiceStorage", "ImportError"]


@pytest.mark.parametrize("endpoint", [None, "", "  "])
def test_blank_endpoint_uses_aws_address(
    monkeypatch: pytest.MonkeyPatch, endpoint: str | None
) -> None:
    """S3_ENDPOINT가 비어 있으면 다른 환경 변수와 상관없이 AWS 기본 주소다."""
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://elsewhere:9000")

    client = make_client(s3_endpoint=endpoint)

    assert client.meta.region_name == "ap-northeast-2"
    assert presigned_url(client).startswith(
        ("https://test-bucket.s3.amazonaws.com/", "https://test-bucket.s3.ap-northeast-2.")
    )


def test_endpoint_uses_path_style() -> None:
    """S3_ENDPOINT가 있으면 그 주소에 path-style로 요청한다."""
    client = make_client(s3_endpoint="http://localhost:9000", aws_region="us-east-1")

    assert client.meta.endpoint_url == "http://localhost:9000"
    assert client.meta.region_name == "us-east-1"
    assert client.meta.config.s3["addressing_style"] == "path"
    assert presigned_url(client).startswith("http://localhost:9000/test-bucket/a/b.pdf?")


@pytest.mark.parametrize("endpoint", [None, "http://localhost:9000"])
def test_client_is_created_without_keys(
    monkeypatch: pytest.MonkeyPatch, endpoint: str | None
) -> None:
    """client에 키를 넘기지 않고, 시간 제한과 시도 횟수를 정해 넘긴다."""
    session = Mock()
    monkeypatch.setattr("boto3.session.Session", session)

    make_client(s3_endpoint=endpoint)

    session.assert_called_once_with()
    args, kwargs = session.return_value.client.call_args
    assert args == ("s3",)
    assert set(kwargs) == {"region_name", "endpoint_url", "config"}
    assert kwargs["endpoint_url"] == endpoint
    config = kwargs["config"]
    assert (config.connect_timeout, config.read_timeout) == (5, 30)
    assert config.retries["total_max_attempts"] == 2


def test_client_is_reused() -> None:
    """같은 설정이면 client를 다시 만들지 않는다."""
    assert make_client() is make_client()
