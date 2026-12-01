"""Serve raw FunASR results from a single local model over HTTP."""

import argparse
import asyncio
import base64
import hmac
import json
import logging
import os
import re
import wave
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from .asr_http import (
    ASR_TRANSCRIBE_PATH,
    MAX_REQUEST_BYTES,
    MAX_SEGMENTS,
    MAX_WAV_BYTES,
    valid_api_key,
)
from .asr_runner import GENERATE_KWARGS, create_model
from .settings import DEFAULT_ASR_API_KEY_ENV, resolve_device

if TYPE_CHECKING:
    from fastapi import FastAPI

LOGGER = logging.getLogger(__name__)
_REVISION = re.compile(r"[0-9a-f]{40}")
_MAX_ENCODED_WAV_BYTES = 4 * ((MAX_WAV_BYTES + 2) // 3)
_MAX_IN_FLIGHT = 4
_VLLM_EXPORT_DIR = "Qwen3-0.6B-vllm"
_VLLM_REVISION_MARKER = ".subgen-asr-revision"


class _InvalidRequest(ValueError):
    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _is_pcm16_wav(wav: bytes) -> bool:
    if len(wav) < 12 or wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
        return False
    if int.from_bytes(wav[4:8], "little") != len(wav) - 8:
        return False

    try:
        with wave.open(BytesIO(wav), "rb") as audio:
            frames = audio.getnframes()
            return (
                (audio.getnchannels(), audio.getsampwidth(), audio.getframerate())
                == (1, 2, 16000)
                and 0 < frames <= (len(wav) - 12) // 2
                and len(audio.readframes(frames)) == frames * 2
            )
    except (EOFError, RuntimeError, wave.Error):
        return False


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _write_wavs(body: bytearray, directory: Path) -> list[str]:
    try:
        payload = json.loads(body.decode("utf-8"), object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        raise _InvalidRequest("invalid JSON payload") from None
    if not isinstance(payload, dict) or payload.keys() != {"audio"}:
        raise _InvalidRequest("expected an object containing only audio")
    audio = payload["audio"]
    if not isinstance(audio, list) or not audio:
        raise _InvalidRequest("audio must be a nonempty list")
    if len(audio) > MAX_SEGMENTS:
        raise _InvalidRequest("too many audio segments", status_code=413)

    paths = []
    for index, encoded in enumerate(audio):
        if not isinstance(encoded, str):
            raise _InvalidRequest("audio entries must be base64 strings")
        if len(encoded) > _MAX_ENCODED_WAV_BYTES:
            raise _InvalidRequest("audio segment is too large", status_code=413)
        try:
            wav = base64.b64decode(encoded, validate=True)
        except ValueError:
            raise _InvalidRequest("invalid base64 audio") from None
        if len(wav) > MAX_WAV_BYTES:
            raise _InvalidRequest("audio segment is too large", status_code=413)
        if not _is_pcm16_wav(wav):
            raise _InvalidRequest("audio must be a nonempty 16 kHz mono PCM16 WAV")
        path = directory / f"{index:04d}.wav"
        path.write_bytes(wav)
        paths.append(str(path))
    return paths


def create_app(model: Any, *, revision: str, api_key: str, engine: str) -> "FastAPI":
    """Build the ASGI application around an initialized model."""
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse
    from starlette.requests import ClientDisconnect

    if _REVISION.fullmatch(revision) is None:
        raise ValueError("revision must contain 40 lowercase hex digits")
    if not valid_api_key(api_key):
        raise ValueError("API key must be nonempty and contain only visible ASCII")
    expected_token = api_key.encode("ascii")
    in_flight = 0

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # A cancelled HTTP task cannot free the worker until its model call completes.
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="subgen-asr")
        app.state.inference_executor = executor
        try:
            yield
        finally:
            await asyncio.to_thread(executor.shutdown, cancel_futures=True)

    app = FastAPI(lifespan=lifespan, openapi_url=None, docs_url=None, redoc_url=None)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"revision": revision, "engine": engine}

    def run_request(body: bytearray) -> JSONResponse:
        with TemporaryDirectory(prefix="subgen-asr-") as temporary:
            paths = _write_wavs(body, Path(temporary))
            results = model.generate(paths, **GENERATE_KWARGS)
            if isinstance(results, dict):
                results = [results]
            if (
                not isinstance(results, list)
                or len(results) != len(paths)
                or any(not isinstance(row, dict) for row in results)
            ):
                raise RuntimeError("model did not return one result object per segment")
            return JSONResponse({"revision": revision, "results": results})

    @app.post(ASR_TRANSCRIBE_PATH)
    async def transcribe(request: Request) -> JSONResponse:
        nonlocal in_flight
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(
            token.lstrip(" ").encode("latin-1"), expected_token
        ):
            raise HTTPException(
                401, "invalid bearer token", headers={"WWW-Authenticate": "Bearer"}
            )
        if in_flight >= _MAX_IN_FLIGHT:
            raise HTTPException(503, "ASR server is busy")
        in_flight += 1
        try:
            body = bytearray()
            async for chunk in request.stream():
                if len(body) + len(chunk) > MAX_REQUEST_BYTES:
                    raise HTTPException(413, "request body is too large")
                body.extend(chunk)
            try:
                return await asyncio.get_running_loop().run_in_executor(
                    app.state.inference_executor, run_request, body
                )
            except _InvalidRequest as exc:
                raise HTTPException(exc.status_code, str(exc)) from None
            except Exception as exc:
                LOGGER.error("ASR request processing failed (%s)", type(exc).__name__)
                raise HTTPException(500, "ASR inference failed") from None
        except ClientDisconnect:
            raise HTTPException(400, "incomplete request body") from None
        finally:
            in_flight -= 1

    return app


def _has_vllm_export_weights(directory: Path) -> bool:
    return any(
        path.is_file()
        for pattern in ("*.safetensors", "model*.bin")
        for path in directory.glob(pattern)
    )


def _reserve_vllm_export(model_path: Path, revision: str) -> Path | None:
    directory = model_path / _VLLM_EXPORT_DIR
    marker = directory / _VLLM_REVISION_MARKER
    try:
        directory.mkdir()
    except FileExistsError:
        try:
            if (
                not directory.is_symlink()
                and not marker.is_symlink()
                and marker.is_file()
                and marker.read_text(encoding="ascii") == f"{revision}\n"
                and _has_vllm_export_weights(directory)
            ):
                return None
        except (OSError, UnicodeError):
            pass
        raise ValueError(
            f"cannot verify the vLLM export at {directory} for revision {revision}; "
            "use a fresh revision-specific checkpoint directory"
        ) from None
    return marker


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="subgen serve-asr")
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--revision", required=True, help="40 lowercase hex digits")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8124)
    parser.add_argument("--api-key-env", default=DEFAULT_ASR_API_KEY_ENV)
    parser.add_argument("--engine", choices=("vllm", "funasr"), default="vllm")
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    args = parser.parse_args(argv)

    model_path = args.model_path.expanduser().resolve()
    if not model_path.is_dir():
        parser.error("--model-path must be a local directory")
    if _REVISION.fullmatch(args.revision) is None:
        parser.error("--revision must contain 40 lowercase hex digits")
    api_key = os.environ.get(args.api_key_env, "")
    if not valid_api_key(api_key):
        parser.error(f"set {args.api_key_env} to a nonempty visible ASCII token")
    if find_spec("fastapi") is None or find_spec("uvicorn") is None:
        parser.error("serve-asr requires the subgen[asr-server] extra")

    device = args.device
    marker = None
    if args.engine == "vllm":
        if device not in ("auto", "cuda") or resolve_device("auto") != "cuda":
            parser.error("the vllm engine requires an available CUDA device")
        if find_spec("vllm") is None or find_spec("funasr") is None:
            parser.error("the vllm engine requires vllm and funasr to be installed")
        device = "cuda"
        try:
            marker = _reserve_vllm_export(model_path, args.revision)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    model = create_model(model_path=model_path, device=device, engine=args.engine)
    if args.engine == "vllm":
        backend = getattr(model, "_engine", None)
        if any(
            getattr(backend, attribute, None) is None
            for attribute in ("ctc_decoder", "ctc", "ctc_tokenizer")
        ):
            parser.error("the vllm model is missing CTC components for timestamps")
    if marker is not None:
        if not _has_vllm_export_weights(marker.parent):
            parser.error(
                f"the vllm model did not export decoder weights to {marker.parent}"
            )
        try:
            with marker.open("x", encoding="ascii") as handle:
                handle.write(f"{args.revision}\n")
        except OSError as exc:
            parser.error(f"could not record the vllm export revision: {exc}")

    import uvicorn

    app = create_app(model, revision=args.revision, api_key=api_key, engine=args.engine)
    uvicorn.run(app, host=args.host, port=args.port, workers=1, access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
