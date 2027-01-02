"""
Streaming STT: OpenAI realtime transcription over a WebSocket.

The buffered providers in stt.py wait for the caller to stop, then upload the
whole utterance and wait for the transcript, which measured 2.2-3.6 s with
Whisper on a real call. Here the utterance is streamed while the caller is
still talking, so when our VAD decides they have stopped only a commit is left
to send, and the transcript comes back in a few hundred milliseconds.

Our VAD stays in charge. It opens and closes utterances exactly as it does for
the other providers (lookback, MIN_SILENCE_MS, barge-in are unchanged), audio
goes to the service only while an utterance is open, and the end of an
utterance is a manual commit. The service's own turn detection is switched off.

RealtimeSession holds what any such service needs: connect and reconnect,
100 ms audio chunks sent in order, one future per commit, and failing those
futures when the session drops so stt.py can fall back to Whisper. A provider
subclass supplies the handshake, the audio message and the reply parsing.

OpenAIRealtime: `wss://api.openai.com/v1/realtime?intent=transcription`, a
transcription session with `turn_detection: null`. Audio is sent as G.711
mu-law at 8 kHz (`audio/pcmu`), the one 8 kHz format the API takes, so phone
audio needs no resampling. Each commit is acknowledged with the item id its
transcript will carry, and transcripts are matched to commits by that id.

Derived from ICTContact (https://www.ictcontact.com).
ICT Innovations (https://www.ictinnovations.com) - ICT Vision (https://ict.vision)
"""

import asyncio
import base64
import json
import logging
import time
from typing import Dict, List, Optional

import numpy as np
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

log = logging.getLogger("ai.stt.realtime")

CHUNK_BYTES = 1600            # 100 ms of 8 kHz 16-bit mono
CONNECT_TIMEOUT_SEC = 5.0

OPENAI_RT_URL = "wss://api.openai.com/v1/realtime?intent=transcription"
OPENAI_RT_MODEL = "gpt-4o-transcribe"
OPENAI_MIN_COMMIT_BYTES = 800  # the API refuses a commit of under 100 ms (800 mu-law bytes)


class RealtimeError(Exception):
    def __init__(self, msg: str, auth: bool = False):
        super().__init__(msg)
        self.auth = auth


def pcm16_to_ulaw(pcm: bytes) -> bytes:
    """G.711 mu-law encode 16-bit little-endian PCM, byte for byte what
    audioop.lin2ulaw gives (audioop is gone from Python 3.13)."""
    x = np.frombuffer(pcm, dtype="<i2").astype(np.int32) >> 2      # 14-bit
    neg = x < 0
    mag = np.minimum(np.where(neg, -x, x), 8159) + 0x21
    seg = np.floor(np.log2(mag)).astype(np.int32) - 5
    u = np.where(seg >= 8, 0x7F, (np.minimum(seg, 7) << 4) | ((mag >> (np.minimum(seg, 7) + 1)) & 0x0F))
    return (u ^ np.where(neg, 0x7F, 0xFF)).astype(np.uint8).tobytes()


class RealtimeSession:
    """One realtime transcription session. Reconnectable: call connect() again.

    Subclasses implement _open(), _audio_message(), _commit_messages() and
    _handle(); everything else is shared."""

    name = "realtime"

    def __init__(self, api_key: str, language: str = "", model: str = "",
                 url: Optional[str] = None):
        self.api_key = api_key
        self.language = (language or "").split("-")[0].lower()
        self.model = model
        self.url = url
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

    # ---- provider hooks -----------------------------------------------------
    async def _open(self):
        """Open and configure a websocket; return it ready for audio."""
        raise NotImplementedError

    def _audio_message(self, pcm: bytes) -> dict:
        raise NotImplementedError

    def _commit_messages(self) -> List[dict]:
        """Messages that end the utterance, sent after its last audio."""
        raise NotImplementedError

    def _handle(self, msg: dict) -> bool:
        """Act on one server message; return False to end the session."""
        raise NotImplementedError

    def _pad_before_commit(self) -> None:
        """Make sure the utterance is long enough to commit. Caller holds _send_lock."""

    # ---- shared -------------------------------------------------------------
    async def _ws_connect(self, url: str, headers: dict):
        try:
            return await asyncio.wait_for(
                connect(url, additional_headers=headers, max_size=2 ** 20,
                        open_timeout=CONNECT_TIMEOUT_SEC),
                CONNECT_TIMEOUT_SEC)
        except InvalidStatus as e:
            status = e.response.status_code
            if status in (401, 403):
                self.auth_failed = True
            raise RealtimeError(f"handshake refused (HTTP {status})", auth=self.auth_failed)
        except (OSError, asyncio.TimeoutError) as e:
            raise RealtimeError(f"cannot connect: {e!r}")

    async def connect(self) -> None:
        """Open the session. Raises RealtimeError."""
        ws = await self._open()
        self._ws = ws
        self._reader = asyncio.create_task(self._read(ws))
        log.info("realtime STT session open: %s model=%s language=%s",
                 self.name, self.model, self.language or "auto")
        async with self._send_lock:
            await self._drain()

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
                await self._drain()

    async def _drain(self, final: bool = False) -> None:
        """Send buffered audio in order. Caller holds _send_lock."""
        while self._ws is not None and (len(self._buf) >= CHUNK_BYTES or (final and self._buf)):
            chunk = bytes(self._buf[:CHUNK_BYTES])
            del self._buf[:CHUNK_BYTES]
            await self._send_json(self._audio_message(chunk))

    async def _send_json(self, msg: dict) -> None:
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
            self._pad_before_commit()
            fut = asyncio.get_running_loop().create_future()
            fut.sent_at = time.monotonic()
            self._pending.append(fut)
            await self._drain(final=True)
            for msg in self._commit_messages():
                if self._ws is None:
                    break
                await self._send_json(msg)
            return fut

    def discard(self) -> None:
        """Drop the session: used after a commit timed out, since a late answer
        would otherwise be paired with the next utterance's commit."""
        if self._ws is not None:
            ws, self._ws = self._ws, None
            asyncio.ensure_future(ws.close())
        self._lost("discarded")

    def _fail(self, fut: asyncio.Future, why: str) -> None:
        if not fut.done():
            fut.set_exception(RealtimeError(why))
            fut.exception()           # retrieved: whoever awaits it still gets it

    def _lost(self, why: str) -> None:
        self._ws = None
        self._buf.clear()
        for fut in self._pending:
            self._fail(fut, why)
        self._pending.clear()
        self._reset()

    def _reset(self) -> None:
        """Forget per-session provider state."""

    async def _read(self, ws) -> None:
        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if not self._handle(msg):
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


class OpenAIRealtime(RealtimeSession):
    """OpenAI realtime transcription (gpt-4o-transcribe family), manual commits."""

    name = "openai_realtime"

    def __init__(self, api_key: str, language: str = "", model: str = "",
                 url: Optional[str] = None):
        model = model if "transcribe" in (model or "") else OPENAI_RT_MODEL
        super().__init__(api_key, language, model, url or OPENAI_RT_URL)
        self._uncommitted = 0                          # mu-law bytes since the last commit
        self._awaiting_ack: List[asyncio.Future] = []  # sent commits not yet given an item id
        self._by_item: Dict[str, asyncio.Future] = {}

    def _reset(self) -> None:
        self._uncommitted = 0
        self._awaiting_ack.clear()
        self._by_item.clear()

    async def _open(self):
        ws = await self._ws_connect(self.url, {"Authorization": f"Bearer {self.api_key}"})
        transcription = {"model": self.model}
        if self.language and self.language != "auto":
            transcription["language"] = self.language
        try:
            await self._expect(ws, "session.created")
            await ws.send(json.dumps({"type": "session.update", "session": {
                "type": "transcription",
                "audio": {"input": {"format": {"type": "audio/pcmu"},
                                    "transcription": transcription,
                                    "turn_detection": None}}}}))
            await self._expect(ws, "session.updated")
        except RealtimeError:
            await ws.close()
            raise
        except (ConnectionClosed, asyncio.TimeoutError, ValueError) as e:
            await ws.close()
            raise RealtimeError(f"session setup failed: {e!r}")
        return ws

    async def _expect(self, ws, kind: str) -> dict:
        """Read until `kind`; an error event first raises RealtimeError."""
        deadline = time.monotonic() + CONNECT_TIMEOUT_SEC
        while True:
            msg = json.loads(await asyncio.wait_for(ws.recv(), max(0.1, deadline - time.monotonic())))
            t = msg.get("type", "")
            if t == kind or t == "transcription_" + kind:
                return msg
            if t == "error":
                err = msg.get("error") or {}
                auth = err.get("code") in ("invalid_api_key", "insufficient_quota") \
                    or err.get("type") == "authentication_error"
                if auth:
                    self.auth_failed = True
                raise RealtimeError(f"session refused: {err.get('code')} {err.get('message', '')}",
                                    auth=auth)

    def _audio_message(self, pcm: bytes) -> dict:
        ulaw = pcm16_to_ulaw(pcm)
        self._uncommitted += len(ulaw)
        return {"type": "input_audio_buffer.append", "audio": base64.b64encode(ulaw).decode()}

    def _pad_before_commit(self) -> None:
        short = OPENAI_MIN_COMMIT_BYTES - self._uncommitted - len(self._buf) // 2
        if short > 0:
            self._buf.extend(b"\x00\x00" * short)

    def _commit_messages(self) -> List[dict]:
        self._awaiting_ack.append(self._pending[-1])
        self._uncommitted = 0
        return [{"type": "input_audio_buffer.commit"}]

    def _resolve(self, fut: asyncio.Future, text: Optional[str], why: str = "") -> None:
        if fut in self._pending:
            self._pending.remove(fut)
        if text is None:
            self._fail(fut, why)
        elif not fut.done():
            fut.set_result(text)

    def _handle(self, msg: dict) -> bool:
        t = msg.get("type", "")
        if t == "input_audio_buffer.committed":
            if self._awaiting_ack:
                self._by_item[msg.get("item_id")] = self._awaiting_ack.pop(0)
        elif t == "conversation.item.input_audio_transcription.completed":
            fut = self._by_item.pop(msg.get("item_id"), None)
            text = (msg.get("transcript") or "").strip()
            if fut is not None:
                self._resolve(fut, text)
            else:
                log.debug("transcript nobody asked for: %r", text)
        elif t == "conversation.item.input_audio_transcription.failed":
            fut = self._by_item.pop(msg.get("item_id"), None)
            err = msg.get("error") or {}
            log.warning("realtime STT transcription failed: %s", err.get("message") or err)
            if fut is not None:
                self._resolve(fut, None, "transcription failed")
        elif t == "error":
            err = msg.get("error") or {}
            code = err.get("code") or ""
            log.error("realtime STT error: %s %s", code, err.get("message", ""))
            if code in ("invalid_api_key", "insufficient_quota"):
                self.auth_failed = True
                return False
            if "commit" in code and self._awaiting_ack:
                # The commit that was refused is the oldest one not yet acknowledged.
                self._resolve(self._awaiting_ack.pop(0), None, f"commit refused: {code}")
        return True
