"""문서와 음성의 S3 구현이 함께 쓰는 키 검사와 객체 읽기·쓰기."""

import logging
import ntpath
import posixpath
from collections.abc import Iterator
from contextlib import closing, contextmanager
from typing import Any

from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger(__name__)

# NoSuchBucket도 HTTP 404지만 설정 오류이므로, 상태 코드가 아니라 오류 코드로 판단한다.
_NOT_FOUND_CODES = frozenset({"NoSuchKey", "404"})


class S3InvalidKeyError(Exception):
    """키가 저장소 루트 밖이나 루트 자체를 가리키거나 형식이 올바르지 않다."""


class S3ObjectNotFoundError(Exception):
    """키에 해당하는 객체가 없다."""


class S3RequestError(Exception):
    """S3 요청이 실패했다."""


def read_object(client: Any, bucket: str, key: str, max_bytes: int | None = None) -> bytes:
    """객체의 바이트를 읽는다. max_bytes를 주면 최대 그만큼만 읽는다.

    실패하면 S3InvalidKeyError, S3ObjectNotFoundError, S3RequestError 중 하나를 던진다.
    """
    key = _normalize_key(key)
    with _translate_errors():
        response = client.get_object(Bucket=bucket, Key=key)
        with closing(response["Body"]) as body:
            length = response.get("ContentLength")
            # 전체를 읽어야 연결이 중간에 끊긴 것을 botocore가 길이로 알아챈다.
            if max_bytes is None or (length is not None and length <= max_bytes):
                return body.read()
            data = body.read(max_bytes)
            # 길이가 max_bytes보다 큰 객체인데 덜 읽혔으면 연결이 중간에 끊긴 것이다.
            if length is not None and len(data) < max_bytes:
                raise OSError("truncated body")
            return data


def write_object(client: Any, bucket: str, key: str, data: bytes, content_type: str) -> None:
    """객체를 쓴다. 같은 키가 있으면 덮어쓴다.

    실패하면 S3InvalidKeyError나 S3RequestError를 던진다.
    """
    key = _normalize_key(key)
    with _translate_errors():
        client.put_object(Bucket=bucket, Key=key, Body=data, ContentType=content_type)


def _normalize_key(key: str) -> str:
    # LocalDocumentStorage와 같은 규칙이다. 서버 OS에 따라 달라지지 않게 문자열로만 판단한다.
    normalized = posixpath.normpath(key.replace("\\", "/"))
    if (
        "\0" in key
        or ntpath.splitdrive(key)[0]
        or normalized.startswith("/")
        or normalized in (".", "..")
        or normalized.startswith("../")
    ):
        raise S3InvalidKeyError
    # 역슬래시를 /로 바꿔 검사한 키를 그대로 S3 키로 쓴다.
    # 로컬 저장소가 같은 키로 여는 파일과 같은 객체를 가리키게 한다.
    return normalized


@contextmanager
def _translate_errors() -> Iterator[None]:
    # AWS 예외 메시지에는 버킷이나 자격 증명 정보가 들어 있을 수 있어 from None으로 끊고,
    # 로그에는 예외 이름과 오류 코드만 남긴다.
    try:
        yield
    except ClientError as error:
        code = str(error.response.get("Error", {}).get("Code"))
        if code in _NOT_FOUND_CODES:
            raise S3ObjectNotFoundError from None
        logger.warning("S3 요청 실패: error=%s, code=%s", type(error).__name__, code)
        raise S3RequestError from None
    except (BotoCoreError, OSError) as error:
        logger.warning("S3 요청 실패: error=%s", type(error).__name__)
        raise S3RequestError from None
