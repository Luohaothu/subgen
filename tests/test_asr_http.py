from __future__ import annotations

import asyncio
import base64
import json
import os
import unittest
import wave
from dataclasses import replace
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request

import soundfile as sf

from subtitle_pipeline.align_runner import (
    AlignmentResult,
    AlignmentTask,
    alignment_from_funasr_timestamps,
)
from subtitle_pipeline.alignment import JapaneseCue
from subtitle_pipeline.asr_http import (
    ASR_TRANSCRIBE_PATH,
    RemoteAsrError,
    RemoteAsrModel,
)
from subtitle_pipeline.asr_runner import GENERATE_KWARGS, generate_with_retries
from subtitle_pipeline.runtime_cli import _MODEL_DIRECTORIES, _runtime_config
from subtitle_pipeline.segments import SpeechSegment
from subtitle_pipeline.settings import RemoteAsrSettings, SettingsError, load_settings
from subtitle_pipeline.smoke_cli import _run_alignment, run_vad_asr

ENDPOINT = "http://localhost:8124"
REVISION = "a" * 40
TOKEN = "test-asr-token"
TIMESTAMPS = [
    {"token": "こんにちは", "start_time": 0.16, "end_time": 0.65},
    {"token": "。", "start_time": 0.65, "end_time": 0.65},
]


class RemoteAsrSettingsTests(unittest.TestCase):
    def test_remote_config_without_local_asr_weights(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        source, work, models = (root / name for name in ("source", "work", "models"))
        for path in (source, work, models):
            path.mkdir()
        for stage in ("vad", "aligner"):
            local_model = models / _MODEL_DIRECTORIES[stage]
            local_model.mkdir()
            (local_model / "config.json").write_text("{}", encoding="utf-8")
        config_file = root / "subgen.toml"
        config_file.write_text(
            f'[paths]\nsource_root = "{source}"\nwork_root = "{work}"\nmodel_root = "{models}"\n'
            '[runtime]\nasr_engine = "remote"\ndevice = "cpu"\n'
            f'[asr]\nendpoint = "{ENDPOINT}"\nrevision = "{REVISION}"\n'
            '[translation]\nendpoint = "http://localhost:3425/v1"\nmodel = "primary"\nrevision = "v1"\n',
            encoding="utf-8",
        )
        settings = load_settings(
            {"SUBGEN_ASR_TIMEOUT_SECONDS": "45"}, config_path=config_file
        )
        self.assertEqual(
            settings.remote_asr,
            RemoteAsrSettings(ENDPOINT, REVISION, timeout_seconds=45),
        )
        config = _runtime_config(settings)
        self.assertEqual(config.stage_settings.asr.engine, "remote")
        self.assertEqual(config.asr_model.revision, REVISION)
        self.assertFalse(config.asr_model.local_path.exists())

    def test_remote_config_requires_an_endpoint_and_revision(self):
        with self.assertRaisesRegex(SettingsError, "remote ASR requires"):
            load_settings(environ={"SUBGEN_ASR_ENGINE": "remote"})
        with self.assertRaisesRegex(SettingsError, "ASR revision"):
            RemoteAsrSettings(ENDPOINT, "unversioned")


@unittest.skipUnless(find_spec("fastapi"), "requires the asr-server extra")
class RemoteAsrHttpTests(unittest.TestCase):
    def setUp(self):
        from subtitle_pipeline.asr_serve_cli import create_app

        directory = Path(self.enterContext(TemporaryDirectory()))
        self.wavs = [directory / "first.wav", directory / "second.wav"]
        for path, sample in zip(self.wavs, (b"\x34\x12", b"\x78\x56"), strict=True):
            with wave.open(str(path), "wb") as output:
                output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                output.writeframes(sample * 16000)
        self.generate_calls = []
        self.app = create_app(self, revision=REVISION, api_key=TOKEN, engine="funasr")
        self.enterContext(patch.dict(os.environ, {"SUBGEN_ASR_API_KEY": TOKEN}))
        opener = self.enterContext(patch("subtitle_pipeline.asr_http.build_opener"))
        opener.return_value.open.side_effect = self._open

    def generate(self, paths, **kwargs):
        self.assertEqual(kwargs, GENERATE_KWARGS)
        source_wavs = {path.read_bytes(): path.stem for path in self.wavs}
        names = [source_wavs[Path(path).read_bytes()] for path in paths]
        self.generate_calls.append(names)
        if len(paths) > 1:
            raise RuntimeError("exercise the per-segment retry")
        text = "こんにちは。" if names == ["first"] else "こんばんは。"
        timestamps = [{**TIMESTAMPS[0], "token": text[:-1]}, TIMESTAMPS[1]]
        return [{"text": text, "timestamps": timestamps}]

    def _open(self, request, *, timeout):
        self.assertEqual(request.host, "localhost:8124")
        self.assertEqual(timeout, 120)

        async def dispatch():
            scope = {
                "type": "http",
                "method": request.get_method(),
                "path": request.selector,
                "headers": [
                    (name.lower().encode("ascii"), value.encode("ascii"))
                    for name, value in request.header_items()
                ],
                "query_string": b"",
            }
            messages = []

            async def receive():
                return {"type": "http.request", "body": request.data}

            async def send(message):
                messages.append(message)

            async with self.app.router.lifespan_context(self.app):
                await self.app(scope, receive, send)
            return messages

        start, *chunks = asyncio.run(dispatch())
        status = start["status"]
        body = BytesIO(b"".join(chunk["body"] for chunk in chunks))
        if status >= 400:
            raise HTTPError(request.full_url, status, "ASR response", None, body)
        return body

    def test_remote_retry_keeps_segment_order_and_timestamps(self):
        client = RemoteAsrModel(RemoteAsrSettings(ENDPOINT, REVISION))
        rows = generate_with_retries(
            client, list(zip(("first", "second"), self.wavs, strict=True))
        )
        self.assertEqual([row.segment_id for row in rows], ["first", "second"])
        self.assertEqual([row.text for row in rows], ["こんにちは。", "こんばんは。"])
        self.assertEqual(
            self.generate_calls, [["first", "second"], ["first"], ["second"]]
        )
        self.assertTrue(all(row.error is None for row in rows))
        self.assertEqual(rows[0].raw["timestamps"], TIMESTAMPS)
        self.assertEqual(rows[1].raw["timestamps"][0]["token"], "こんばんは")
        segment = SpeechSegment("first", 0, 0, 1000, 0, 1000)
        recovered = alignment_from_funasr_timestamps(
            AlignmentTask(segment, self.wavs[0], rows[0].text, 2000),
            rows[0].raw["timestamps"],
        )
        self.assertEqual(
            [(cue.start_ms, cue.end_ms) for cue in recovered.cues], [(2160, 2651)]
        )

    def test_auth_validation_and_checkpoint_mismatch(self):
        uri = ENDPOINT + ASR_TRANSCRIBE_PATH
        wav = json.dumps({"audio": [base64.b64encode(b"garbage").decode()]})
        for data, headers, status in (
            (b"{}", {}, 401),
            (wav.encode(), {"Authorization": f"Bearer {TOKEN}"}, 400),
        ):
            with self.subTest(status=status):
                with self.assertRaises(HTTPError) as caught:
                    self._open(Request(uri, data=data, headers=headers), timeout=120)
                with caught.exception as response:
                    self.assertEqual(response.code, status)
        self.assertEqual(self.generate_calls, [])

        settings = RemoteAsrSettings(ENDPOINT, REVISION)
        stale = RemoteAsrModel(replace(settings, revision="b" * 40))
        with self.assertRaisesRegex(RemoteAsrError, "revision does not match"):
            stale.generate([str(self.wavs[0])], **GENERATE_KWARGS)


class SmokeRemoteAsrTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.flac = self.root / "source.flac"
        with sf.SoundFile(
            self.flac, "w", samplerate=16000, channels=1, subtype="PCM_16"
        ) as audio:
            audio.buffer_write(b"\x34\x12" * 16000, dtype="int16")

    def test_rerun_retries_transient_remote_failure(self):
        settings = load_settings(
            environ={
                "SUBGEN_ASR_ENGINE": "remote",
                "SUBGEN_ASR_ENDPOINT": ENDPOINT,
                "SUBGEN_ASR_REVISION": REVISION,
            }
        )
        model = Mock()
        model.generate.side_effect = [
            RemoteAsrError("ASR service returned HTTP 500"),
            RemoteAsrError("ASR service returned HTTP 500"),
            [{"text": "こんにちは。", "timestamps": TIMESTAMPS}],
        ]
        with (
            patch("subtitle_pipeline.smoke_cli.load_settings", return_value=settings),
            patch("subtitle_pipeline.smoke_cli.run_vad", return_value=[[0, 1000]]),
            patch(
                "subtitle_pipeline.smoke_cli.create_model", return_value=model
            ) as create,
        ):
            args = {
                "video_id": "sample",
                "vad_model": self.root,
                "output_dir": self.root / "out",
                "batch_size": 1,
            }
            with self.assertRaisesRegex(
                RuntimeError, "ASR quality/generation failures: 1"
            ):
                run_vad_asr(self.flac, **args)
            recovered = run_vad_asr(self.flac, **args)
            self.assertEqual(run_vad_asr(self.flac, **args), recovered)
        self.assertEqual(model.generate.call_count, 3)
        self.assertEqual(create.call_count, 2)
        self.assertIs(create.call_args.kwargs["remote_asr"], settings.remote_asr)
        payload = json.loads(recovered.read_text(encoding="utf-8"))
        self.assertEqual(payload["failure_count"], 0)
        self.assertEqual(payload["results"][0]["text"], "こんにちは。")
        trace = recovered.parent / f"asr-trace-remote-{REVISION}.jsonl"
        failed, succeeded = [
            json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(failed["error"]["type"], "generation_exception")
        self.assertIsNone(succeeded["error"])

    def test_alignment_trace_reuses_only_matching_transcript_and_accepted_results(self):
        alignment_error = {"type": "alignment_validation"}
        samples = (
            ("current", "はい", "はい", None),
            ("changed", "会話", "日本語", None),
            ("failed", "続き", "続き", alignment_error),
            ("omitted", "あ", "あ", alignment_error),
            ("changed-omission", "あ", "発言", alignment_error),
        )
        trace = self.root / "alignment-trace.jsonl"
        segments = []
        asr_rows = []
        with trace.open("w", encoding="utf-8") as output:
            for index, (segment_id, previous, current, error) in enumerate(samples):
                start = index * 200
                end = start + 200
                segments.append(
                    SpeechSegment(segment_id, index, start, end, start, end)
                )
                asr_rows.append({"segment_id": segment_id, "text": current})
                row = {
                    "segment_id": segment_id,
                    "transcript": previous,
                    "cues": []
                    if error
                    else [
                        {
                            "cue_id": segment_id,
                            "start_ms": start,
                            "end_ms": end,
                            "text": previous,
                        }
                    ],
                    "error": error,
                }
                output.write(json.dumps(row) + "\n")

        def align(_processor, _model, tasks):
            rows = []
            for task in tasks:
                segment = task.segment
                cue = JapaneseCue(
                    segment.segment_id,
                    segment.owner_start_ms,
                    segment.owner_end_ms,
                    task.transcript,
                )
                rows.append(
                    AlignmentResult(
                        segment.segment_id, task.transcript, (), (cue,), {}, None
                    )
                )
            return rows

        with (
            patch(
                "subtitle_pipeline.smoke_cli.create_aligner", return_value=(None, None)
            ),
            patch(
                "subtitle_pipeline.smoke_cli.align_with_retries", side_effect=align
            ) as mocked,
            patch.dict(
                "subtitle_pipeline.smoke_cli._REVIEWED_NONLEXICAL_ALIGNMENT_OMISSIONS",
                {"omitted": "あ", "changed-omission": "あ"},
            ),
        ):
            artifact = _run_alignment(
                self.flac,
                segments,
                asr_rows,
                model_dir=self.root,
                output_dir=self.root,
                batch_size=8,
                audio_offset_ms=0,
            )
        mocked.assert_called_once()
        self.assertEqual(
            [task.segment.segment_id for task in mocked.call_args.args[2]],
            ["changed", "failed", "changed-omission"],
        )
        payload = json.loads(artifact.read_text(encoding="utf-8"))
        self.assertEqual(payload["nonlexical_omission_count"], 1)
        self.assertEqual(payload["failure_count"], 0)
        self.assertEqual(
            [cue["text"] for cue in payload["cues"]], ["はい", "日本語", "続き", "発言"]
        )
