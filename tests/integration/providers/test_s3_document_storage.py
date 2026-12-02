"""S3 문서 저장소 테스트. 실제 AWS를 부르지 않고 botocore Stubber로 응답을 대신한다."""

import io
import logging
from collections.abc import Iterator
from typing import Any
from unittest.mock import Mock

import pytest
from boto3.session import Session
from botocore.exceptions import EndpointConnectionError, NoCredentialsError
from botocore.response import StreamingBody
from botocore.stub import Stubber

from app.application.ports.document_storage import (
    DocumentNotFoundError,
    InvalidObjectKeyError,
    OriginalDocumentReadError,
    OriginalDocumentTooLargeError,
    RenderedPageWriteError,
)
from app.infrastructure.storage.s3_document_storage import S3DocumentStorage

BUCKET = "private-bucket"
KEY = "documents/1/original.pdf"
PAGE_KEY = "documents/1/pages/1.png"
MAX_BYTES = 10
# 로컬 저장소 테스트의 목록에 절대경로, 드라이브, 역슬래시를 더했다.
INVALID_KEYS = [
    "../outside.txt",
    "documents/../../outside.txt",
    "",
    ".",
    "..",
    "documents/..",
    "a\0b",
    "/documents/1/original.pdf",
    "//server/share/original.pdf",
    "C:\\documents\\original.pdf",
    "C:original.pdf",
    "\\documents\\original.pdf",
    "..\\outside.txt",
    "documents\\..\\..\\outside.txt",
]
REQUEST_ERRORS = [
    EndpointConnectionError(endpoint_url="https://private-bucket.example"),
    NoCredentialsError(),
    OSError("private-bucket"),
]


@pytest.fixture
def client() -> Any:
    """가짜 키로 만든 S3 client."""
    return Session().client(
        "s3",
        region_name="ap-northeast-2",
        aws_access_key_id="test",
        aws_secret_access_key="private-secret",
    )


@pytest.fixture
def stubber(client: Any) -> Iterator[Stubber]:
    """등록하지 않은 호출은 네트워크로 나가지 않고 실패한다."""
    with Stubber(client) as stubber:
        yield stubber


@pytest.fixture
def storage(client: Any, stubber: Stubber) -> S3DocumentStorage:
    """Stubber를 켠 client의 저장소."""
    return S3DocumentStorage(client, BUCKET, MAX_BYTES)


def body(data: bytes, length: int | None = None) -> StreamingBody:
    """응답 본문을 만든다. length가 데이터보다 길면 중간에 끊긴 응답이다."""
    return StreamingBody(io.BytesIO(data), len(data) if length is None else length)


def assert_hidden(error: pytest.ExceptionInfo[Exception], key: str) -> None:
    """예외에 objectKey만 있고 버킷, 자격 증명, AWS 예외는 없는지 확인한다."""
    assert key in str(error.value)
    assert "private" not in str(error.value)
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__ is True


@pytest.mark.parametrize(
    ("object_key", "sent_key"),
    [
        (KEY, KEY),
        ("documents//1/./original.pdf", KEY),
        ("documents/2/../1/original.pdf", KEY),
        ("documents\\1\\original.pdf", KEY),
    ],
)
def test_reads_original_bytes(
    storage: S3DocumentStorage, stubber: Stubber, object_key: str, sent_key: str
) -> None:
    """버킷의 objectKey 바이트를 그대로 읽는다. 로컬과 같은 파일을 가리키게 경로를 정리한다."""
    stubber.add_response(
        "get_object",
        {"Body": body(b"original"), "ContentLength": 8},
        {"Bucket": BUCKET, "Key": sent_key},
    )

    assert storage.read_original(object_key) == b"original"
    stubber.assert_no_pending_responses()


@pytest.mark.parametrize("code", ["NoSuchKey", "404"])
def test_missing_object_raises_not_found(
    storage: S3DocumentStorage, stubber: Stubber, code: str
) -> None:
    """없는 키는 DocumentNotFoundError다."""
    stubber.add_client_error("get_object", code, "private message", 404)

    with pytest.raises(DocumentNotFoundError) as error:
        storage.read_original(KEY)

    assert_hidden(error, KEY)


@pytest.mark.parametrize(
    ("code", "status"), [("NoSuchBucket", 404), ("AccessDenied", 403), ("InternalError", 500)]
)
def test_client_error_raises_read_error_and_logs_code_only(
    storage: S3DocumentStorage,
    stubber: Stubber,
    caplog: pytest.LogCaptureFixture,
    code: str,
    status: int,
) -> None:
    """그 밖의 AWS 오류는 읽기 실패이고, 로그에는 오류 코드만 남는다."""
    stubber.add_client_error("get_object", code, "private message", status)

    with (
        caplog.at_level(logging.INFO, logger="app"),
        pytest.raises(OriginalDocumentReadError) as error,
    ):
        storage.read_original(KEY)

    assert_hidden(error, KEY)
    assert code in caplog.text
    assert "private" not in caplog.text
    assert KEY not in caplog.text


@pytest.mark.parametrize("failure", REQUEST_ERRORS, ids=lambda e: type(e).__name__)
def test_connection_or_credential_error_raises_read_error(
    caplog: pytest.LogCaptureFixture, failure: Exception
) -> None:
    """연결하지 못하거나 자격 증명이 없으면 읽기 실패다."""
    client = Mock()
    client.get_object.side_effect = failure

    with (
        caplog.at_level(logging.INFO, logger="app"),
        pytest.raises(OriginalDocumentReadError) as error,
    ):
        S3DocumentStorage(client, BUCKET, MAX_BYTES).read_original(KEY)

    assert_hidden(error, KEY)
    assert type(failure).__name__ in caplog.text
    assert "private" not in caplog.text


def test_truncated_body_raises_read_error(storage: S3DocumentStorage, stubber: Stubber) -> None:
    """본문이 중간에 끊기면 잘린 바이트를 돌려주지 않고 읽기 실패다."""
    stubber.add_response("get_object", {"Body": body(b"half", 100), "ContentLength": 100})

    with pytest.raises(OriginalDocumentReadError) as error:
        storage.read_original(KEY)

    assert_hidden(error, KEY)


def test_original_at_limit_is_read(storage: S3DocumentStorage, stubber: Stubber) -> None:
    """상한과 같은 크기의 원본은 그대로 읽는다."""
    data = b"x" * MAX_BYTES
    stubber.add_response("get_object", {"Body": body(data), "ContentLength": MAX_BYTES})

    assert storage.read_original(KEY) == data


def test_original_over_limit_raises_too_large() -> None:
    """상한을 넘는 원본은 상한+1바이트까지만 읽고 OriginalDocumentTooLargeError다."""
    response_body = Mock()
    response_body.read.return_value = b"x" * (MAX_BYTES + 1)
    client = Mock()
    client.get_object.return_value = {"Body": response_body, "ContentLength": 1000}

    with pytest.raises(OriginalDocumentTooLargeError) as error:
        S3DocumentStorage(client, BUCKET, MAX_BYTES).read_original(KEY)

    assert KEY in str(error.value)
    response_body.read.assert_called_once_with(MAX_BYTES + 1)


@pytest.mark.parametrize("failure", [None, OSError("private")])
def test_body_is_closed(failure: Exception | None) -> None:
    """읽기에 성공하든 실패하든 본문을 닫아 연결을 돌려준다."""
    response_body = Mock()
    response_body.read.side_effect = failure
    response_body.read.return_value = b"data"
    client = Mock()
    client.get_object.return_value = {"Body": response_body, "ContentLength": 4}
    storage = S3DocumentStorage(client, BUCKET, MAX_BYTES)

    if failure is None:
        assert storage.read_original(KEY) == b"data"
    else:
        with pytest.raises(OriginalDocumentReadError):
            storage.read_original(KEY)

    response_body.close.assert_called_once_with()


@pytest.mark.parametrize("object_key", INVALID_KEYS)
def test_invalid_key_is_rejected_without_request(object_key: str) -> None:
    """로컬과 같은 규칙으로 잘못된 키를 거절하고 S3를 부르지 않는다."""
    client = Mock()
    storage = S3DocumentStorage(client, BUCKET, MAX_BYTES)

    with pytest.raises(InvalidObjectKeyError):
        storage.read_original(object_key)
    with pytest.raises(InvalidObjectKeyError):
        storage.write_rendered_page(object_key, b"png")

    assert client.mock_calls == []


def test_writes_rendered_page_as_png(storage: S3DocumentStorage, stubber: Stubber) -> None:
    """받은 바이트를 image/png로 쓴다."""
    stubber.add_response(
        "put_object",
        {},
        {"Bucket": BUCKET, "Key": PAGE_KEY, "Body": b"png", "ContentType": "image/png"},
    )

    storage.write_rendered_page(PAGE_KEY, b"png")

    stubber.assert_no_pending_responses()


@pytest.mark.parametrize("code", ["AccessDenied", "NoSuchBucket", "404"])
def test_failed_write_raises_write_error(
    storage: S3DocumentStorage, stubber: Stubber, code: str
) -> None:
    """AWS 오류로 쓰지 못하면 RenderedPageWriteError다."""
    stubber.add_client_error("put_object", code, "private message", 403)

    with pytest.raises(RenderedPageWriteError) as error:
        storage.write_rendered_page(PAGE_KEY, b"png")

    assert_hidden(error, PAGE_KEY)


@pytest.mark.parametrize("failure", REQUEST_ERRORS, ids=lambda e: type(e).__name__)
def test_write_connection_error_raises_write_error(failure: Exception) -> None:
    """연결하지 못하거나 자격 증명이 없으면 RenderedPageWriteError다."""
    client = Mock()
    client.put_object.side_effect = failure

    with pytest.raises(RenderedPageWriteError) as error:
        S3DocumentStorage(client, BUCKET, MAX_BYTES).write_rendered_page(PAGE_KEY, b"png")

    assert_hidden(error, PAGE_KEY)
