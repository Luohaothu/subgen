from __future__ import annotations

import base64
import json
import socket
import wave
from dataclasses import replace
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from subtitle_pipeline.align_runner import (
    AlignmentTask,
    alignment_from_funasr_timestamps,
)
from subtitle_pipeline.asr_http import (
    ASR_TRANSCRIBE_PATH,
    RemoteAsrError,
    RemoteAsrModel,
)
from subtitle_pipeline.asr_runner import GENERATE_KWARGS, generate_with_retries
from subtitle_pipeline.runtime_cli import _runtime_config
from subtitle_pipeline.segments import SpeechSegment
from subtitle_pipeline.settings import RemoteAsrSettings, SettingsError, load_settings

REVISION = "a" * 40
TIMESTAMPS = [
    {"token": "こんにちは", "start_time": 0.16, "end_time": 0.65},
    {"token": "。", "start_time": 0.65, "end_time": 0.65},
]


def test_remote_config_without_local_asr_weights(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    source, work, models = (root / name for name in ("source", "work", "models"))
    for path in (source, work, models):
        path.mkdir()
    for folder in ("fsmn-vad", "Qwen3-ForcedAligner-0.6B-hf"):
        (models / folder).mkdir()
        (models / folder / "config.json").write_text("{}")
    config_file = root / "subgen.toml"
    config_file.write_text(
        f'[paths]\nsource_root = "{source}"\nwork_root = "{work}"\nmodel_root = "{models}"\n'
        '[runtime]\nasr_engine = "remote"\ndevice = "cpu"\n'
        f'[asr]\nendpoint = "http://localhost:8124"\nrevision = "{REVISION}"\n'
        '[translation]\nendpoint = "http://localhost:3425/v1"\nmodel = "primary"\nrevision = "v1"\n'
    )
    monkeypatch.setenv("SUBGEN_CONFIG", str(config_file))
    monkeypatch.setenv("SUBGEN_ASR_TIMEOUT_SECONDS", "45")
    settings = load_settings()
    assert settings.remote_asr == RemoteAsrSettings(
        "http://localhost:8124", REVISION, timeout_seconds=45
    )
    config = _runtime_config()
    assert config.stage_settings.asr.engine == "remote"
    assert config.asr_model.revision == REVISION
    assert not config.asr_model.local_path.exists()


def test_remote_config_requires_an_endpoint_and_revision():
    with pytest.raises(SettingsError, match="remote ASR requires"):
        load_settings(environ={"SUBGEN_ASR_ENGINE": "remote"})
    with pytest.raises(SettingsError, match="ASR revision"):
        RemoteAsrSettings("http://localhost:8124", "unversioned")


@pytest.fixture
def http_asr(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    uvicorn = pytest.importorskip("uvicorn")
    from subtitle_pipeline.asr_serve_cli import create_app

    wav_path = tmp_path / "input.wav"
    samples = b"\x34\x12" * 16000
    with wave.open(str(wav_path), "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        output.writeframes(samples)

    class Model:
        calls: list[int] = []

        def generate(self, paths, **kwargs):
            self.calls.append(len(paths))
            assert kwargs == GENERATE_KWARGS
            for path in paths:
                assert Path(path).read_bytes() == wav_path.read_bytes()
            if len(paths) > 1:
                raise RuntimeError("exercise the per-segment retry")
            return [{"text": "こんにちは。", "timestamps": TIMESTAMPS}]

    model = Model()
    token = "unit-test-token"
    monkeypatch.setenv("SUBGEN_ASR_API_KEY", token)
    app = create_app(model, revision=REVISION, api_key=token, engine="funasr")
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            start_deadline = monotonic() + 5
            while (
                not server.started
                and thread.is_alive()
                and monotonic() < start_deadline
            ):
                sleep(0.01)
            assert server.started
            yield (
                f"http://127.0.0.1:{listener.getsockname()[1]}",
                model,
                wav_path,
                token,
            )
        finally:
            server.should_exit = True
            thread.join(timeout=5)
            assert not thread.is_alive()


def test_remote_retry_keeps_segment_order_and_timestamps(http_asr):
    endpoint, model, wav_path, _ = http_asr
    client = RemoteAsrModel(RemoteAsrSettings(endpoint, REVISION))
    rows = generate_with_retries(client, [("first", wav_path), ("second", wav_path)])
    assert [row.segment_id for row in rows] == ["first", "second"]
    assert model.calls == [2, 1, 1]
    assert all(
        row.error is None and row.raw["timestamps"] == TIMESTAMPS for row in rows
    )
    segment = SpeechSegment("first", 0, 0, 1000, 0, 1000)
    recovered = alignment_from_funasr_timestamps(
        AlignmentTask(segment, wav_path, rows[0].text, 2000),
        rows[0].raw["timestamps"],
    )
    assert [(cue.start_ms, cue.end_ms) for cue in recovered.cues] == [(2160, 2651)]


def test_auth_validation_and_checkpoint_mismatch(http_asr):
    endpoint, model, wav_path, token = http_asr
    uri = endpoint + ASR_TRANSCRIBE_PATH
    with pytest.raises(HTTPError) as auth:
        urlopen(Request(uri, data=b"{}"), timeout=5)
    assert auth.value.code == 401
    auth.value.close()
    with pytest.raises(HTTPError) as invalid_audio:
        urlopen(
            Request(
                uri,
                data=json.dumps(
                    {"audio": [base64.b64encode(b"garbage").decode()]}
                ).encode(),
                headers={"Authorization": f"Bearer {token}"},
            ),
            timeout=5,
        )
    assert invalid_audio.value.code == 400
    invalid_audio.value.close()
    assert model.calls == []

    settings = RemoteAsrSettings(endpoint, REVISION)
    stale = RemoteAsrModel(replace(settings, revision="b" * 40))
    with pytest.raises(RemoteAsrError, match="revision does not match"):
        stale.generate([str(wav_path)], **GENERATE_KWARGS)
