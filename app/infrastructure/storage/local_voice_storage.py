"""로컬 파일시스템에서 음성 원본을 읽는 저장소 구현."""

from pathlib import Path

from app.application.ports.voice_storage import VoiceReadError


class LocalVoiceStorage:
    """루트 폴더 아래에서만 음성 원본을 읽는다."""

    def __init__(self, root: str) -> None:
        self._root = Path(root).resolve()

    def read_voice(self, storage_key: str, max_bytes: int) -> bytes:
        """루트 아래 storage_key 파일을 최대 max_bytes까지 읽는다."""
        # OSError 메시지에는 전체 파일 경로가 들어 있으므로 from None으로 끊는다.
        # 널 문자가 든 경로는 ValueError가 난다.
        try:
            # 링크를 따라간 실제 경로가 루트 안인지 본다.
            path = (self._root / storage_key).resolve()
            if not path.is_relative_to(self._root) or not path.is_file():
                raise VoiceReadError
            with path.open("rb") as voice:
                return voice.read(max_bytes)
        except (OSError, ValueError):
            raise VoiceReadError from None
