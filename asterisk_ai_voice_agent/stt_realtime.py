"""
Streaming STT: ElevenLabs Scribe v2 Realtime over a WebSocket.

The buffered providers in stt.py wait for the caller to stop, then upload the
whole utterance and wait for the transcript, which measured 2.0-3.2 s with
Whisper on a real call. Here the utterance is streamed while the caller is
still talking, so when our VAD decides they have stopped only a commit is left
to send, and the transcript comes back in a few hundred milliseconds.

Our VAD stays in charge. It opens and closes utterances exactly as it does for
the other providers (lookback, MIN_SILENCE_MS, barge-in are unchanged), audio
goes to ElevenLabs only while an utterance is open, and the end of an utterance
is a manual commit. ElevenLabs' own VAD defaults to 1.5 s of silence, which is
the wait we are trying to remove.

Audio is 8 kHz 16-bit mono (`audio_format=pcm_8000`), sent in 100 ms chunks,
the smallest size the API recommends. Commits are answered in order, so each
one gets a future that the next committed transcript resolves.

Derived from ICTContact (https://www.ictcontact.com).
ICT Innovations (https://www.ictinnovations.com) - ICT Vision (https://ict.vision)
"""

import asyncio
import base64
import json
import logging
import time
from typing import List, Optional
from urllib.parse import urlencode

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

log = logging.getLogger("ai.stt.realtime")

ELEVEN_RT_URL = "wss://api.elevenlabs.io/v1/speech-to-text/realtime"
ELEVEN_RT_MODEL = "scribe_v2_realtime"
SAMPLE_RATE = 8000
CHUNK_BYTES = 1600            # 100 ms of 8 kHz 16-bit mono
CONNECT_TIMEOUT_SEC = 5.0
_ERRORS = ("error", "auth_error", "quota_exceeded", "rate_limited", "input_error",
           "transcriber_error", "session_time_limit_exceeded", "resource_exhausted")


class RealtimeError(Exception):
    def __init__(self, msg: str, auth: bool = False):
        super().__init__(msg)
        self.auth = auth


class ElevenRealtime:
    """One realtime transcription session. Reconnectable: call connect() again."""

    def __init__(self, api_key: str, language: str = "", model: str = "",
                 url: Optional[str] = None):
        self.api_key = api_key
        self.language = (language or "").split("-")[0].lower()
        self.model = model if (model or "").startswith("scribe") and "realtime" in model else ELEVEN_RT_MODEL
        self.url = url or ELEVEN_RT_URL
        self.auth_failed = False
        self._ws = None
        self._reader: Optional[asyncio.Task] = None
        self._buf = bytearray()
        self._send_lock = asyncio.Lock()
        self._pending: List[asyncio.Future] = []   # one per commit, in order
        self._connecting: Optional[asyncio.Task] = None

    @property
    def connected(self) -> bool:
        return self._ws is not None

    def _query(self) -> str:
        q = {"model_id": self.model, "audio_format": "pcm_8000", "commit_strategy": "manual"}
        if self.language and self.language != "auto":
            q["language_code"] = self.language
        return urlencode(q)

    async def connect(self) -> None:
        """Open the session and wait for session_started. Raises RealtimeError."""
        url = f"{self.url}?{self._query()}"
        try:
            ws = await asyncio.wait_for(
                connect(url, additional_headers={"xi-api-key": self.api_key},
                        max_size=2 ** 20, open_timeout=CONNECT_TIMEOUT_SEC),
                CONNECT_TIMEOUT_SEC)
        except InvalidStatus as e:
            status = e.response.status_code
            if status in (401, 403):
                self.auth_failed = True
            raise RealtimeError(f"handshake refused (HTTP {status})", auth=self.auth_failed)
        except (OSError, asyncio.TimeoutError) as e:
            raise RealtimeError(f"cannot connect: {e!r}")
        try:
            first = json.loads(await asyncio.wait_for(ws.recv(), CONNECT_TIMEOUT_SEC))
        except (ConnectionClosed, asyncio.TimeoutError, ValueError) as e:
            await ws.close()
            raise RealtimeError(f"no session_started: {e!r}")
        kind = first.get("message_type")
        if kind != "session_started":
            await ws.close()
            if kind == "auth_error":
                self.auth_failed = True
            raise RealtimeError(f"session refused: {kind} {first.get('error') or first.get('message') or ''}",
                                auth=self.auth_failed)
        self._ws = ws
        self._reader = asyncio.create_task(self._read(ws))
        log.info("realtime STT session open: model=%s language=%s", self.model, self.language or "auto")
        async with self._send_lock:
            await self._drain(final=False)

    def ensure_connected(self) -> None:
        """Start reconnecting in the background if the session has dropped."""
        if self.connected or self.auth_failed:
            return
        if self._connecting is None or self._connecting.done():
            self._connecting = asyncio.create_task(self._reconnect())

    async def _reconnect(self) -> None:
        try:
            await self.connect()
        except RealtimeError as e:
            log.warning("realtime STT reconnect failed: %s", e)

    async def send(self, pcm: bytes) -> None:
        """Queue caller audio; whole 100 ms chunks go out once connected."""
        self._buf.extend(pcm)
        if self.connected and len(self._buf) >= CHUNK_BYTES:
            async with self._send_lock:
                await self._drain(final=False)

    async def _drain(self, final: bool) -> None:
        """Send buffered audio in order. Caller holds _send_lock."""
        while self._ws is not None and (len(self._buf) >= CHUNK_BYTES or (final and self._buf)):
            chunk = bytes(self._buf[:CHUNK_BYTES])
            del self._buf[:CHUNK_BYTES]
            last = final and not self._buf
            await self._send_chunk(chunk, commit=last)

    async def _send_chunk(self, pcm: bytes, commit: bool) -> None:
        msg = {"message_type": "input_audio_chunk", "audio_base_64": base64.b64encode(pcm).decode(),
               "commit": commit, "sample_rate": SAMPLE_RATE}
        try:
            await self._ws.send(json.dumps(msg))
        except (ConnectionClosed, AttributeError):
            self._lost("connection closed while sending")

    async def commit(self) -> Optional[asyncio.Future]:
        """End the utterance. Returns a future for its transcript, or None if the
        session is down (the caller then transcribes another way)."""
        async with self._send_lock:
            if not self.connected:
                self._buf.clear()
                return None
            if not self._buf:
                self._buf.extend(b"\x00" * 320)    # a commit must carry audio
            fut = asyncio.get_running_loop().create_future()
            fut.sent_at = time.monotonic()
            self._pending.append(fut)
            await self._drain(final=True)
            return fut

    def discard(self) -> None:
        """Drop the session: used after a commit timed out, since a late answer
        would otherwise be paired with the next utterance's commit."""
        if self._ws is not None:
            ws, self._ws = self._ws, None
            asyncio.ensure_future(ws.close())
        self._lost("discarded")

    def _lost(self, why: str) -> None:
        self._ws = None
        self._buf.clear()
        for fut in self._pending:
            if not fut.done():
                fut.set_exception(RealtimeError(why))
                fut.exception()           # retrieved: whoever awaits it still gets it
        self._pending.clear()

    async def _read(self, ws) -> None:
        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                kind = msg.get("message_type")
                if kind == "committed_transcript":
                    text = (msg.get("text") or "").strip()
                    if self._pending:
                        fut = self._pending.pop(0)
                        if not fut.done():
                            fut.set_result(text)
                    else:
                        log.debug("committed transcript nobody asked for: %r", text)
                elif kind in _ERRORS:
                    if kind == "auth_error":
                        self.auth_failed = True
                    log.error("realtime STT %s: %s", kind, msg.get("error") or msg.get("message") or msg)
                    if kind in ("auth_error", "quota_exceeded", "session_time_limit_exceeded"):
                        break
        except ConnectionClosed:
            pass
        finally:
            if self._ws is ws:
                self._lost("session ended")

    async def close(self) -> None:
        if self._connecting is not None and not self._connecting.done():
            self._connecting.cancel()
        ws = self._ws
        self._lost("closed")
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass
        if self._reader is not None:
            self._reader.cancel()
            try:
                await self._reader
            except (asyncio.CancelledError, Exception):
                pass
