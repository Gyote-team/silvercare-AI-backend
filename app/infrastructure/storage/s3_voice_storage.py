"""S3에서 음성 원본을 읽는 저장소 구현."""

from typing import Any

from app.application.ports.voice_storage import VoiceReadError
from app.infrastructure.storage.s3_object import (
    S3InvalidKeyError,
    S3ObjectNotFoundError,
    S3RequestError,
    read_object,
)


class S3VoiceStorage:
    """버킷 하나에서 음성 원본을 읽는다."""

    def __init__(self, client: Any, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    def read_voice(self, storage_key: str, max_bytes: int) -> bytes:
        """storage_key 객체를 최대 max_bytes까지 읽는다."""
        try:
            return read_object(self._client, self._bucket, storage_key, max_bytes)
        except (S3InvalidKeyError, S3ObjectNotFoundError, S3RequestError):
            raise VoiceReadError from None
