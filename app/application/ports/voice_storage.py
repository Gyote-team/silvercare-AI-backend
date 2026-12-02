"""음성 원본을 읽는 저장소 포트와 예외를 정의한다."""

from typing import Protocol


class VoiceReadError(Exception):
    """음성 원본이 없거나 읽지 못했다. 키, 경로, 버킷은 담지 않는다."""


class VoiceReader(Protocol):
    """storage_key로 음성 원본을 읽는 인터페이스."""

    def read_voice(self, storage_key: str, max_bytes: int) -> bytes:
        """원본을 최대 max_bytes까지만 읽어 반환한다. 실패하면 VoiceReadError를 던진다."""
        ...
