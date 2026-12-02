"""S3에서 문서 원본을 읽고 렌더링 이미지를 쓰는 저장소 구현."""

from typing import Any

from app.application.ports.document_storage import (
    DocumentNotFoundError,
    InvalidObjectKeyError,
    OriginalDocumentReadError,
    OriginalDocumentTooLargeError,
    RenderedPageWriteError,
)
from app.infrastructure.storage.s3_object import (
    S3InvalidKeyError,
    S3ObjectNotFoundError,
    S3RequestError,
    read_object,
    write_object,
)


class S3DocumentStorage:
    """버킷 하나에서 원본을 읽고 렌더링 이미지를 쓴다. 키 규칙은 LocalDocumentStorage와 같다."""

    def __init__(self, client: Any, bucket: str, max_bytes: int) -> None:
        self._client = client
        self._bucket = bucket
        self._max_bytes = max_bytes

    def read_original(self, object_key: str) -> bytes:
        """objectKey 객체의 바이트를 반환한다. 상한보다 크면 상한+1바이트까지만 읽고 거절한다."""
        try:
            data = read_object(self._client, self._bucket, object_key, self._max_bytes + 1)
        except S3InvalidKeyError:
            raise InvalidObjectKeyError(object_key) from None
        except S3ObjectNotFoundError:
            raise DocumentNotFoundError(object_key) from None
        except S3RequestError:
            raise OriginalDocumentReadError(object_key) from None
        if len(data) > self._max_bytes:
            raise OriginalDocumentTooLargeError(object_key)
        return data

    def write_rendered_page(self, object_key: str, png_bytes: bytes) -> None:
        """objectKey에 PNG를 쓴다. 같은 키가 있으면 덮어쓴다."""
        try:
            write_object(self._client, self._bucket, object_key, png_bytes, "image/png")
        except S3InvalidKeyError:
            raise InvalidObjectKeyError(object_key) from None
        except (S3ObjectNotFoundError, S3RequestError):
            raise RenderedPageWriteError(object_key) from None
