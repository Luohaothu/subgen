import sys
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from subtitle_pipeline import asr_serve_cli

REVISION = "a" * 40


class VllmStartupTests(unittest.TestCase):
    def setUp(self):
        self.model_path = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.export = self.model_path / "Qwen3-0.6B-vllm"
        self.marker = self.export / ".subgen-asr-revision"
        self.weights = self.export / "model.safetensors"
        self.backend = SimpleNamespace(
            ctc_decoder=object(), ctc=object(), ctc_tokenizer=object()
        )
        self.loads = []
        self.starts = []

        self.enterContext(patch.dict("os.environ", {"SUBGEN_ASR_API_KEY": "test-key"}))
        self.enterContext(
            patch.multiple(
                asr_serve_cli,
                find_spec=lambda _name: object(),
                resolve_device=lambda _device: "cuda",
                create_model=self._create_model,
                create_app=lambda *_args, **_kwargs: object(),
            )
        )
        self.enterContext(
            patch.dict(sys.modules, {"uvicorn": SimpleNamespace(run=self._serve)})
        )

    def _create_model(self, *, model_path, device, engine):
        self.assertEqual(model_path, self.model_path)
        self.assertEqual((device, engine), ("cuda", "vllm"))
        self.assertTrue(self.export.is_dir())
        self.loads.append(model_path)
        if not self.weights.exists():
            self.weights.write_bytes(b"decoder")
        return SimpleNamespace(_engine=self.backend)

    def _serve(self, _app, **_kwargs):
        self.starts.append(self.marker.read_text(encoding="ascii"))

    def _start(self, revision=REVISION, *, model_path=None):
        return asr_serve_cli.main(
            ["--model-path", str(model_path or self.model_path), "--revision", revision]
        )

    def _assert_startup_error(self, message, **kwargs):
        stderr = StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as exc:
            self._start(**kwargs)
        self.assertEqual(exc.exception.code, 2)
        self.assertIn(message, stderr.getvalue())
        self.assertEqual(self.starts, [])

    def test_export_records_revision_and_can_restart(self):
        self.assertEqual(self._start(), 0)
        self.assertEqual(self._start(), 0)
        self.assertEqual(self.marker.read_text(encoding="ascii"), f"{REVISION}\n")
        self.assertEqual(len(self.loads), 2)
        self.assertEqual(self.starts, [f"{REVISION}\n"] * 2)

    def test_rejects_exports_without_matching_revision_and_weights(self):
        for index, cached_revision in enumerate((None, "b" * 40, REVISION)):
            with self.subTest(cached_revision=cached_revision):
                model_path = self.model_path / str(index)
                export = model_path / self.export.name
                export.mkdir(parents=True)
                if cached_revision is not None:
                    (export / self.marker.name).write_text(
                        f"{cached_revision}\n", encoding="ascii"
                    )
                if cached_revision != REVISION:
                    (export / self.weights.name).write_bytes(b"unverified decoder")

                self._assert_startup_error(
                    "fresh revision-specific checkpoint directory",
                    model_path=model_path,
                )
                self.assertEqual(self.loads, [])

    def test_leaves_failed_export_unverified(self):
        self.backend.ctc = None
        self._assert_startup_error("missing CTC components")
        self.assertTrue(self.weights.is_file())
        self.assertFalse(self.marker.exists())
        self.assertEqual(len(self.loads), 1)

    def test_rejects_invalid_revision_before_reserving_export(self):
        self._assert_startup_error("40 lowercase hex digits", revision="invalid")
        self.assertFalse(self.export.exists())
        self.assertEqual(self.loads, [])

    def test_reports_missing_runtime_before_reserving_export(self):
        for missing in ("vllm", "funasr"):
            with (
                self.subTest(missing=missing),
                patch.object(
                    asr_serve_cli,
                    "find_spec",
                    side_effect=lambda name: None if name == missing else object(),
                ),
            ):
                self._assert_startup_error("requires vllm and funasr to be installed")
                self.assertFalse(self.export.exists())
                self.assertEqual(self.loads, [])
