"""서버가 허용한 원본 하나를 읽고 사용자 확인용 초안만 저장한다."""

import hashlib
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

from app.application.ports.speech_transcriber import SpeechFailure, SpeechTranscriber
from app.application.ports.voice_job_queue import VoiceJob, VoiceJobQueue
from app.application.ports.voice_storage import VoiceReader, VoiceReadError

logger = logging.getLogger(__name__)

_MAX_AUDIO_BYTES = 20 * 1024 * 1024


class TranscribeVoiceUseCase:
    """개인·방문 범위는 Spring이 검증한 작업 행을 기준으로 고정한다."""

    def __init__(self, jobs: VoiceJobQueue, provider: SpeechTranscriber, storage: VoiceReader,
                 max_transcript_chars: int = 100000) -> None:
        self.jobs = jobs
        self.provider = provider
        self.storage = storage
        self.max_transcript_chars = max_transcript_chars

    def run_once(self) -> bool:
        """작업이 있으면 하나 처리하고, 원문이나 공급자 오류 본문을 로그에 남기지 않는다."""
        job = self.jobs.claim()
        if job is None:
            return False
        logger.info("VOICE_JOB_STARTED job_id=%s", job.id)
        draft, code = None, None
        try:
            draft = self._transcribe(job, self._read(job))
            if not draft.strip() or len(draft) > self.max_transcript_chars:
                raise SpeechFailure("TRANSCRIPT_INVALID")
        except SpeechFailure as failure:
            draft, code = None, failure.code
        except (OSError, ValueError):
            draft, code = None, "AUDIO_UNAVAILABLE"
        except Exception:
            draft, code = None, "STT_UNAVAILABLE"
        # DB 장애는 변환 실패로 덮어쓰거나 공급자를 재호출하지 않고 작업 루프로 전달한다.
        self._complete(job, draft, code)
        return True

    def _complete(self, job: VoiceJob, draft: str | None, code: str | None) -> None:
        saved = self.jobs.complete(job, draft, code)
        logger.info("VOICE_JOB_FINISHED job_id=%s code=%s saved=%s",
                    job.id, code or "DRAFT_READY", bool(saved))

    def _read(self, job: VoiceJob) -> bytes:
        expected = Path("voice") / str(job.patient_id)
        relative = Path(job.storage_key)
        if relative.parent != expected or relative.stem != str(job.id):
            raise SpeechFailure("AUDIO_INVALID")
        try:
            # 한 바이트 더 읽어 한도를 넘는 원본도 크기 비교에서 걸러지게 한다.
            data = self.storage.read_voice(job.storage_key, _MAX_AUDIO_BYTES + 1)
        except VoiceReadError:
            raise SpeechFailure("AUDIO_UNAVAILABLE") from None
        if len(data) != job.size_bytes or not 0 < job.size_bytes <= _MAX_AUDIO_BYTES:
            raise SpeechFailure("AUDIO_INVALID")
        if hashlib.sha256(data).hexdigest() != job.content_hash:
            raise SpeechFailure("AUDIO_INVALID")
        return data

    def _transcribe(self, job: VoiceJob, data: bytes) -> str:
        """검증한 바이트를 임시 파일로 넘기고, 어떻게 끝나든 지운다."""
        # 정리 실패가 STT 자식 종료 실패(SystemExit)를 OSError로 가리면 작업자가 다음 작업을
        # 가져간다. 그래서 정리 오류는 올리지 않고 남았는지만 확인한다.
        folder = TemporaryDirectory(prefix="voice-", ignore_cleanup_errors=True)
        try:
            # 공급자에 보내는 파일 이름이 원본과 같게 한다.
            path = Path(folder.name) / f"{job.id}{Path(job.storage_key).suffix}"
            path.write_bytes(data)
            return self.provider.transcribe(path)
        finally:
            folder.cleanup()
            if Path(folder.name).exists():
                logger.warning("VOICE_TEMP_NOT_REMOVED job_id=%s", job.id)
