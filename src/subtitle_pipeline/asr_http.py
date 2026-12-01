"""Transport for batched FunASR inference with raw token timestamps."""

from __future__ import annotations

import base64
import json
import os
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .asr import GENERATE_KWARGS
from .settings import RemoteAsrSettings

ASR_TRANSCRIBE_PATH = "/v1/asr/transcribe"
MAX_REQUEST_BYTES = 48 * 1024**2
MAX_WAV_BYTES = 2 * 1024**2
MAX_SEGMENTS = 32


class RemoteAsrError(RuntimeError):
    pass


class RemoteAsrRequestError(RemoteAsrError):
    """A service failure that retrying each audio segment cannot repair."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def valid_api_key(value: str) -> bool:
    return bool(value) and all("!" <= character <= "~" for character in value)


class RemoteAsrModel:
    def __init__(self, settings: RemoteAsrSettings) -> None:
        api_key = os.environ.get(settings.api_key_env, "")
        if not valid_api_key(api_key):
            raise RemoteAsrError(
                f"set {settings.api_key_env} to the ASR service bearer token"
            )
        self._settings = settings
        self._authorization = f"Bearer {api_key}"
        handlers = [_NoRedirect()]
        if settings.endpoint.lower().startswith("http://"):
            handlers.append(ProxyHandler({}))
        self._opener = build_opener(*handlers)

    def generate(self, paths: list[str], **kwargs: object) -> list[dict[str, object]]:
        if kwargs != GENERATE_KWARGS:
            raise RemoteAsrError("remote ASR requires the corpus decoding settings")
        rows: list[dict[str, object]] = []
        encoded: list[str] = []
        encoded_size = 0
        for path in paths:
            with Path(path).open("rb") as audio:
                data = audio.read(MAX_WAV_BYTES + 1)
            if not 0 < len(data) <= MAX_WAV_BYTES:
                raise RemoteAsrError("ASR WAV exceeds the size limit or is empty")
            wav = base64.b64encode(data).decode("ascii")
            # Base64 uses JSON-safe characters. Budget for the quotes and separators.
            field_size = len(wav) + 4
            if (
                len(encoded) == MAX_SEGMENTS
                or encoded_size + field_size + 16 > MAX_REQUEST_BYTES
            ):
                rows.extend(self._transcribe(encoded))
                encoded = []
                encoded_size = 0
            encoded.append(wav)
            encoded_size += field_size
        if encoded:
            rows.extend(self._transcribe(encoded))
        return rows

    def _transcribe(self, encoded: list[str]) -> list[dict[str, object]]:
        request = Request(
            self._settings.endpoint.rstrip("/") + ASR_TRANSCRIBE_PATH,
            data=json.dumps({"audio": encoded}, separators=(",", ":")).encode("ascii"),
            headers={
                "Authorization": self._authorization,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with self._opener.open(
                request, timeout=self._settings.timeout_seconds
            ) as response:
                body = response.read(MAX_REQUEST_BYTES + 1)
        except HTTPError as exc:
            exc.close()
            if exc.code in {400, 413, 500}:
                raise RemoteAsrError(f"ASR service returned HTTP {exc.code}") from exc
            raise RemoteAsrRequestError(
                f"ASR service returned HTTP {exc.code}"
            ) from exc
        except (URLError, OSError, HTTPException) as exc:
            raise RemoteAsrRequestError(f"ASR request failed: {exc}") from exc
        if len(body) > MAX_REQUEST_BYTES:
            raise RemoteAsrRequestError("ASR service response exceeds the size limit")
        try:
            result = json.loads(body)
        except (UnicodeDecodeError, ValueError) as exc:
            raise RemoteAsrRequestError("ASR service returned invalid JSON") from exc
        if (
            not isinstance(result, dict)
            or result.get("revision") != self._settings.revision
        ):
            raise RemoteAsrRequestError(
                "ASR service checkpoint revision does not match configuration"
            )
        rows = result.get("results")
        if (
            not isinstance(rows, list)
            or len(rows) != len(encoded)
            or any(
                not isinstance(row, dict)
                or not isinstance(row.get("text"), str)
                or ("timestamps" in row and not isinstance(row["timestamps"], list))
                for row in rows
            )
        ):
            raise RemoteAsrRequestError(
                "ASR service returned invalid or incomplete results"
            )
        return rows
