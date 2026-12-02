"""음성 저장소와 임시 파일 정리 테스트. 실제 AWS와 STT를 부르지 않는다."""

import hashlib
import io
import logging
import signal
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from boto3.session import Session
from botocore.exceptions import NoCredentialsError
from botocore.response import StreamingBody
from botocore.stub import Stubber

from app.application.ports.speech_transcriber import SpeechFailure
from app.application.ports.voice_job_queue import VoiceJob
from app.application.ports.voice_storage import VoiceReadError
from app.application.use_cases import transcribe_voice
from app.application.use_cases.transcribe_voice import TranscribeVoiceUseCase
from app.infrastructure.storage import storage_factory
from app.infrastructure.storage.local_voice_storage import LocalVoiceStorage
from app.infrastructure.storage.s3_voice_storage import S3VoiceStorage
from app.workers import voice_worker

BUCKET = "private-bucket"
AUDIO = b"RIFF" + b"\x00" * 40
KEY = "voice/1/2.wav"
LIMIT = 20 * 1024 * 1024


@pytest.fixture
def s3():
    """가짜 키로 만든 client와 Stubber. 등록하지 않은 호출은 실패한다."""
    client = Session().client(
        "s3",
        region_name="ap-northeast-2",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    with Stubber(client) as stubber:
        yield S3VoiceStorage(client, BUCKET), stubber


def add_audio(stubber, data=AUDIO):
    """get_object 응답을 등록한다."""
    stubber.add_response(
        "get_object",
        {"Body": StreamingBody(io.BytesIO(data), len(data)), "ContentLength": len(data)},
        {"Bucket": BUCKET, "Key": KEY},
    )


@pytest.mark.parametrize(
    ("limit", "expected"),
    [(len(AUDIO) + 1, AUDIO), (len(AUDIO), AUDIO), (4, b"RIFF")],
)
def test_s3_reads_up_to_limit(s3, limit, expected):
    """S3 객체를 max_bytes까지만 읽는다."""
    storage, stubber = s3
    add_audio(stubber)

    assert storage.read_voice(KEY, limit) == expected


def test_s3_closes_body():
    """본문을 일부만 읽어도 닫는다."""
    client = Mock()
    body = client.get_object.return_value = {"Body": Mock(), "ContentLength": 100}
    body["Body"].read.return_value = b"data"

    assert S3VoiceStorage(client, BUCKET).read_voice(KEY, 4) == b"data"

    body["Body"].read.assert_called_once_with(4)
    body["Body"].close.assert_called_once_with()


@pytest.mark.parametrize("code", ["NoSuchKey", "404", "NoSuchBucket", "AccessDenied"])
def test_s3_error_hides_details(s3, caplog, code):
    """없거나 읽지 못하면 버킷, 키, AWS 메시지 없이 VoiceReadError다."""
    storage, stubber = s3
    stubber.add_client_error("get_object", code, "private message", 403)

    with caplog.at_level(logging.INFO, logger="app"), pytest.raises(VoiceReadError) as error:
        storage.read_voice(KEY, LIMIT)

    assert str(error.value) == ""
    assert error.value.__cause__ is None
    assert "private" not in caplog.text
    assert KEY not in caplog.text


def test_s3_without_credentials_fails():
    """자격 증명이 없으면 VoiceReadError다."""
    client = Mock()
    client.get_object.side_effect = NoCredentialsError()

    with pytest.raises(VoiceReadError):
        S3VoiceStorage(client, BUCKET).read_voice(KEY, LIMIT)


@pytest.mark.parametrize("key", ["../secret.wav", "/secret.wav", "", "a\0b", "C:\\secret.wav"])
def test_key_outside_root_is_rejected(tmp_path, key):
    """루트 밖 키는 로컬에서도 S3에서도 읽지 않는다."""
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "secret.wav").write_bytes(b"secret")
    client = Mock()

    for storage in (LocalVoiceStorage(str(root)), S3VoiceStorage(client, BUCKET)):
        with pytest.raises(VoiceReadError):
            storage.read_voice(key, LIMIT)

    assert client.mock_calls == []


@pytest.mark.parametrize(("limit", "expected"), [(LIMIT, AUDIO), (4, b"RIFF")])
def test_local_reads_up_to_limit(tmp_path, limit, expected):
    """로컬 파일을 max_bytes까지만 읽는다."""
    path = tmp_path / KEY
    path.parent.mkdir(parents=True)
    path.write_bytes(AUDIO)

    assert LocalVoiceStorage(str(tmp_path)).read_voice(KEY, limit) == expected


def test_local_missing_or_unreadable_file_hides_path(tmp_path, monkeypatch):
    """파일이 없거나 읽지 못하면 경로 없이 VoiceReadError다."""
    storage = LocalVoiceStorage(str(tmp_path))
    with pytest.raises(VoiceReadError):
        storage.read_voice(KEY, LIMIT)

    path = tmp_path / KEY
    path.parent.mkdir(parents=True)
    path.write_bytes(AUDIO)

    def fail_open(self, *args, **kwargs):
        raise PermissionError(f"cannot open {self}")

    monkeypatch.setattr(Path, "open", fail_open)
    with pytest.raises(VoiceReadError) as error:
        storage.read_voice(KEY, LIMIT)
    assert str(error.value) == ""
    assert error.value.__cause__ is None


@pytest.fixture
def job():
    """키, 크기, 해시가 AUDIO와 맞는 작업."""
    job_id, patient_id = uuid4(), uuid4()
    key = f"voice/{patient_id}/{job_id}.wav"
    return VoiceJob(job_id, patient_id, key, hashlib.sha256(AUDIO).hexdigest(), len(AUDIO), uuid4())


class Runner:
    """가짜 큐·저장소·공급자로 유스케이스를 실행하고, 공급자가 받은 파일을 기록한다."""

    def __init__(self, job, data=AUDIO, outcome="초안"):
        self.jobs, self.storage, self.provider = Mock(), Mock(), Mock()
        self.jobs.claim.return_value = job
        self.storage.read_voice.side_effect = data if isinstance(data, Exception) else [data]
        self.provider.transcribe.side_effect = self._transcribe
        self.outcome = outcome
        self.sent = []

    def _transcribe(self, path):
        self.sent.append((path.name, path.read_bytes()))
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome

    def run(self):
        TranscribeVoiceUseCase(self.jobs, self.provider, self.storage).run_once()
        return self.jobs.complete.call_args.args[1:]


@pytest.fixture
def temp_root(tmp_path, monkeypatch):
    """임시 폴더를 테스트 폴더 안에 만들게 한다."""
    root = tmp_path / "temp"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    return root


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        ("초안", ("초안", None)),
        ("  ", (None, "TRANSCRIPT_INVALID")),
        (SpeechFailure("STT_TIMEOUT"), (None, "STT_TIMEOUT")),
        (RuntimeError("private"), (None, "STT_UNAVAILABLE")),
        (OSError("private"), (None, "AUDIO_UNAVAILABLE")),
    ],
    ids=["success", "blank", "speech-failure", "unexpected", "os-error"],
)
def test_verified_bytes_are_sent_and_temp_file_is_removed(job, temp_root, outcome, expected):
    """검증한 바이트를 원본과 같은 이름으로 넘기고, 성공하든 실패하든 임시 파일을 지운다."""
    runner = Runner(job, outcome=outcome)

    assert runner.run() == expected

    assert runner.sent == [(f"{job.id}.wav", AUDIO)]
    assert list(temp_root.iterdir()) == []
    runner.storage.read_voice.assert_called_once_with(job.storage_key, LIMIT + 1)


@pytest.mark.parametrize("stop", [SystemExit("stop"), KeyboardInterrupt()], ids=["exit", "ctrl-c"])
def test_temp_file_is_removed_when_process_stops(job, temp_root, stop):
    """자식 종료 실패나 종료 신호로 멈출 때도 임시 파일을 지우고, 예외를 그대로 올린다."""
    runner = Runner(job, outcome=stop)

    with pytest.raises(type(stop)):
        runner.run()

    assert runner.sent
    assert list(temp_root.iterdir()) == []
    runner.jobs.complete.assert_not_called()


@pytest.mark.parametrize("outcome", [SystemExit("stop"), "초안"], ids=["exit", "success"])
def test_cleanup_failure_does_not_replace_outcome(job, temp_root, monkeypatch, caplog, outcome):
    """임시 파일을 지우지 못해도 SystemExit을 가리거나 초안을 버리지 않고 경고만 남긴다."""
    folder = SimpleNamespace(name=str(temp_root), cleanup=lambda: None)
    factory = Mock(return_value=folder)
    monkeypatch.setattr(transcribe_voice, "TemporaryDirectory", factory)
    runner = Runner(job, outcome=outcome)

    with caplog.at_level(logging.INFO, logger="app"):
        if isinstance(outcome, SystemExit):
            with pytest.raises(SystemExit):
                runner.run()
        else:
            assert runner.run() == (outcome, None)

    assert factory.call_args.kwargs["ignore_cleanup_errors"] is True
    assert f"VOICE_TEMP_NOT_REMOVED job_id={job.id}" in caplog.text
    assert str(temp_root) not in caplog.text


@pytest.mark.parametrize(
    ("data", "code"),
    [
        (VoiceReadError(), "AUDIO_UNAVAILABLE"),
        (AUDIO + b"x", "AUDIO_INVALID"),
        (AUDIO[:-1], "AUDIO_INVALID"),
        (b"", "AUDIO_INVALID"),
        (b"X" * len(AUDIO), "AUDIO_INVALID"),
    ],
    ids=["unreadable", "longer", "shorter", "empty", "changed"],
)
def test_unverified_audio_is_not_sent(job, temp_root, data, code):
    """읽지 못했거나 크기, 해시가 다르면 STT를 부르지 않고 임시 파일도 만들지 않는다."""
    runner = Runner(job, data)

    assert runner.run() == (None, code)

    assert runner.sent == []
    assert list(temp_root.iterdir()) == []


@pytest.mark.parametrize(("size", "accepted"), [(0, False), (LIMIT, True), (LIMIT + 1, False)])
def test_size_limit(job, temp_root, size, accepted):
    """크기와 해시가 작업 행과 같아도 0바이트이거나 20MiB를 넘으면 거절한다."""
    data = b"\0" * size
    changed = replace(job, size_bytes=size, content_hash=hashlib.sha256(data).hexdigest())

    expected = ("초안", None) if accepted else (None, "AUDIO_INVALID")
    assert Runner(changed, data).run() == expected


def test_s3_audio_reaches_provider(job, temp_root):
    """S3 저장소를 연결하면 원본이 공급자까지 전달된다."""
    client = Mock()
    client.get_object.return_value = {
        "Body": StreamingBody(io.BytesIO(AUDIO), len(AUDIO)),
        "ContentLength": len(AUDIO),
    }
    runner = Runner(job)
    runner.storage = S3VoiceStorage(client, BUCKET)

    assert runner.run() == ("초안", None)

    client.get_object.assert_called_once_with(Bucket=BUCKET, Key=job.storage_key)
    assert runner.sent == [(f"{job.id}.wav", AUDIO)]


@pytest.mark.parametrize(
    ("storage_type", "expected"), [("local", LocalVoiceStorage), ("s3", S3VoiceStorage)]
)
def test_factory_selects_voice_storage(test_settings, monkeypatch, storage_type, expected):
    """설정에 따라 음성 저장소 구현을 고른다."""
    monkeypatch.setattr(storage_factory, "_s3_client", Mock())
    settings = test_settings.model_copy(update={"storage_type": storage_type, "s3_bucket": BUCKET})

    assert type(storage_factory.create_voice_storage(settings)) is expected


def test_worker_exits_cleanly_on_sigterm(test_settings, monkeypatch):
    """SIGTERM을 받으면 SystemExit이 나고 공급자를 닫는다."""
    handlers, provider, storage = {}, Mock(), Mock()
    use_case = Mock()
    monkeypatch.setattr(voice_worker, "get_settings", lambda: test_settings)
    monkeypatch.setattr(voice_worker, "get_engine", Mock())
    monkeypatch.setattr(voice_worker, "OpenAiSpeechTranscriber", lambda _: provider)
    monkeypatch.setattr(voice_worker, "create_voice_storage", lambda _: storage)
    monkeypatch.setattr(voice_worker, "TranscribeVoiceUseCase", use_case)
    monkeypatch.setattr(voice_worker.signal, "signal", handlers.__setitem__)
    monkeypatch.setattr(
        voice_worker, "run_loop", lambda *args: handlers[signal.SIGTERM](signal.SIGTERM, None)
    )

    with pytest.raises(SystemExit) as stop:
        voice_worker.main()

    assert stop.value.code == 0
    assert use_case.call_args.args[2] is storage
    provider.close.assert_called_once_with()
