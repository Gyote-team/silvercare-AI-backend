"""설정(STORAGE_TYPE)에 따라 저장소 구현을 고른다.

local이면 boto3가 없어도 동작하도록, S3 구현과 boto3는 s3일 때만 함수 안에서 import한다.
"""

from functools import lru_cache
from typing import TYPE_CHECKING, Any

from app.core.config import Settings
from app.infrastructure.storage.local_document_storage import LocalDocumentStorage
from app.infrastructure.storage.local_voice_storage import LocalVoiceStorage

if TYPE_CHECKING:
    from app.infrastructure.storage.s3_document_storage import S3DocumentStorage
    from app.infrastructure.storage.s3_voice_storage import S3VoiceStorage

# 기본값(60초)으로 두면 저장소 장애 때 음성 작업의 임대 시간을 다 써 버린다.
_CONNECT_TIMEOUT_SECONDS = 5
_READ_TIMEOUT_SECONDS = 30
_MAX_ATTEMPTS = 2


def create_document_storage(settings: Settings) -> "LocalDocumentStorage | S3DocumentStorage":
    """문서 원본과 렌더링 이미지 저장소를 만든다."""
    if settings.storage_type == "s3":
        from app.infrastructure.storage.s3_document_storage import S3DocumentStorage

        client = _s3_client(settings.aws_region, settings.s3_endpoint)
        return S3DocumentStorage(client, settings.s3_bucket)
    return LocalDocumentStorage(settings.storage_local_root)


def create_voice_storage(settings: Settings) -> "LocalVoiceStorage | S3VoiceStorage":
    """음성 원본 저장소를 만든다."""
    if settings.storage_type == "s3":
        from app.infrastructure.storage.s3_voice_storage import S3VoiceStorage

        client = _s3_client(settings.aws_region, settings.s3_endpoint)
        return S3VoiceStorage(client, settings.s3_bucket)
    return LocalVoiceStorage(settings.storage_local_root)


@lru_cache
def _s3_client(region: str, endpoint: str | None) -> Any:
    from boto3.session import Session
    from botocore.config import Config

    # client는 스레드가 함께 써도 되지만 기본 세션은 아니어서 세션을 따로 만든다.
    # 키를 넘기지 않아 boto3 기본 자격 증명 체인(환경 변수, 프로필, IAM 역할)을 쓴다.
    config = Config(
        connect_timeout=_CONNECT_TIMEOUT_SECONDS,
        read_timeout=_READ_TIMEOUT_SECONDS,
        retries={"mode": "standard", "total_max_attempts": _MAX_ATTEMPTS},
        # 주소는 S3_ENDPOINT로만 바꾼다. AWS_ENDPOINT_URL 같은 다른 설정은 보지 않는다.
        ignore_configured_endpoint_urls=True,
        s3={"addressing_style": "path"} if endpoint else None,
    )
    return Session().client("s3", region_name=region, endpoint_url=endpoint, config=config)
