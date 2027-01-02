"""
FreeSWITCH transport.

Caller audio arrives over mod_audio_stream, which dials a WebSocket out to us
and sends raw 16-bit 8 kHz frames. The public edition of mod_audio_stream is
one-way, so audio goes back another way: one `uuid_broadcast` per agent turn,
of a named pipe we write into.

Why a pipe and not a file per sentence: FreeSWITCH 1.10.12 leaves a 100 ms gap
between queued broadcasts (worst 120 ms, at every file boundary, measured on the
far leg of a loopback call). One playback of a pipe has none. The pipe carries a
`.L16` name so mod_native_file reads it 20 ms at a time; through libsndfile
(`.r8`, `.wav`) FreeSWITCH reads ~64 KB blocks and stalls, and `.PCMU` was
choppy. Measured: playback starts ~0.14 s after the broadcast, no gaps while
frames arrive, and `uuid_break <uuid> all` cuts it within ~50 ms.

The rules that keep that safe:

* A fresh pipe per turn. After a barge-in the pipe still holds unread audio, and
  reusing it would play the end of the interrupted answer into the next turn.
  Nothing is written after the break.
* Writes never block. Every call shares one asyncio loop, and because we hold
  the pipe read-write a full pipe never raises EPIPE, it just waits. So the pipe
  is O_NONBLOCK and a full one is waited on with a writer callback, while
  CHANNEL_HANGUP and PLAYBACK_STOP from the event socket end the turn.
* FreeSWITCH must never find the pipe empty mid-turn: its read would block the
  channel thread, which also stops caller audio reaching mod_audio_stream and so
  kills barge-in. When synthesis stalls we top the pipe up with silence.
* Finish time is counted from PLAYBACK_START, not from the broadcast, and the
  two frames of silence that flush the pipe at the end are not counted, so
  play() returns when the last real word has been heard.

The pipe needs FreeSWITCH and the engine on the same host, or sharing a bind
mount or tmpfs between containers. NFS does not carry FIFOs.

Derived from ICTContact (https://www.ictcontact.com).
ICT Innovations (https://www.ictinnovations.com) - ICT Vision (https://ict.vision)
"""

import asyncio
import errno
import itertools
import logging
import os
import re
import time
from typing import AsyncIterator, Callable, Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlsplit

from websockets.exceptions import ConnectionClosed

from .audiosocket import FRAME_BYTES, FRAME_SEC, SILENCE_FRAME
from .transport import LOOKAHEAD_SEC, Transport

log = logging.getLogger("ai.freeswitch")

BYTE_RATE = FRAME_BYTES / FRAME_SEC      # 16000 B/s: 8 kHz, 16-bit, mono

# Keep at least this much queued in the pipe once playback is running. Below it,
# silence is written so FreeSWITCH's read never finds the pipe empty.
LOW_WATER_SEC = 0.06

# Silence after the last real frame. mod_native_file holds the final frame until
# the pipe is closed; two frames push it out, and they are not counted as speech.
TAIL_PAD_FRAMES = 2

# Give up on a turn if FreeSWITCH has not started reading the pipe by then.
START_TIMEOUT_SEC = 3.0

_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_EVENTS = "CHANNEL_HANGUP PLAYBACK_START PLAYBACK_STOP"


class EslError(Exception):
    pass


class EslConnection:
    """A minimal inbound event-socket client, one per call.

    It is filtered to the call's own Unique-ID, so a busy switch does not flood
    it with other channels' events. Replies to `api` and to commands arrive in
    the order they were sent, so each send queues a future for the next one.
    """

    def __init__(self, host: str, port: int, password: str,
                 on_event: Callable[[Dict[str, str]], None]):
        self.host, self.port, self.password = host, port, password
        self.on_event = on_event
        self.closed = asyncio.Event()
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None
        self._replies: List[asyncio.Future] = []
        self._task: Optional[asyncio.Task] = None

    async def connect(self, uuid: str) -> None:
        self._reader, self._writer = await asyncio.wait_for(
            asyncio.open_connection(self.host, self.port), timeout=5.0)
        head, _ = await self._read_message()
        if head.get("Content-Type") != "auth/request":
            raise EslError(f"unexpected greeting {head}")
        self._task = asyncio.create_task(self._pump())
        reply = await self._command(f"auth {self.password}")
        if not reply.startswith("+OK"):
            raise EslError("event socket refused the password")
        # Filter before subscribing, so no other channel's event ever arrives.
        await self._command(f"filter Unique-ID {uuid}")
        await self._command(f"event plain {_EVENTS}")

    async def api(self, cmd: str) -> str:
        return (await self._send(f"api {cmd}")).strip()

    async def _command(self, cmd: str) -> str:
        return await self._send(cmd)

    def _send(self, line: str) -> "asyncio.Future[str]":
        fut = asyncio.get_running_loop().create_future()
        if self.closed.is_set() or self._writer is None:
            fut.set_exception(EslError("event socket closed"))
            return fut
        # No await between queueing the future and writing, so replies pair up
        # with requests even when several coroutines send at once.
        self._replies.append(fut)
        self._writer.write(line.encode() + b"\n\n")
        return fut

    async def _read_message(self):
        head: Dict[str, str] = {}
        while True:
            line = await self._reader.readline()
            if not line:
                raise EslError("event socket closed")
            line = line.decode(errors="replace").rstrip("\n")
            if not line:
                if head:
                    break
                continue
            k, _, v = line.partition(":")
            head[k.strip()] = v.strip()
        body = b""
        n = int(head.get("Content-Length", "0") or 0)
        if n:
            body = await self._reader.readexactly(n)
        return head, body.decode(errors="replace")

    async def _pump(self) -> None:
        try:
            while True:
                head, body = await self._read_message()
                ctype = head.get("Content-Type", "")
                if ctype == "command/reply":
                    self._resolve(head.get("Reply-Text", ""))
                elif ctype == "api/response":
                    self._resolve(body)
                elif ctype == "text/event-plain":
                    self._dispatch(body)
                elif ctype in ("text/disconnect-notice", "text/rude-rejection"):
                    break
        except (EslError, asyncio.IncompleteReadError, ConnectionError):
            pass
        except asyncio.CancelledError:
            raise
        finally:
            self.closed.set()
            for fut in self._replies:
                if not fut.done():
                    fut.set_exception(EslError("event socket closed"))
            self._replies.clear()

    def _resolve(self, text: str) -> None:
        while self._replies:
            fut = self._replies.pop(0)
            if not fut.done():
                fut.set_result(text)
                return

    def _dispatch(self, body: str) -> None:
        ev: Dict[str, str] = {}
        for line in body.split("\n"):
            if not line:
                break                          # event body (if any) follows
            k, _, v = line.partition(":")
            ev[k.strip()] = unquote(v.strip())
        try:
            self.on_event(ev)
        except Exception:
            log.exception("event handler failed")

    async def close(self) -> None:
        if self._writer is not None:
            try:
                self._writer.write(b"exit\n\n")
                self._writer.close()
            except Exception:
                pass
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self.closed.set()


class _Turn:
    """One playback: one pipe, one broadcast, and what the event socket says about it."""

    def __init__(self, path: str):
        self.path = path
        self.fd = -1
        self.started = asyncio.Event()
        self.stopped = asyncio.Event()
        self.start_mono: Optional[float] = None
        self.sent_at = 0.0                  # when uuid_broadcast was accepted


class FreeSwitchTransport(Transport):
    """FreeSWITCH over mod_audio_stream (in) and a per-turn `.L16` pipe (out).

    The dialplan sets `ai_persona`, answers, starts mod_audio_stream towards us
    with `?uuid=${uuid}` on the URL, and parks the call. The switch itself vouches
    for the call: a connection is accepted only if that channel exists on our
    FreeSWITCH and carries `ai_persona`, so no /register step is needed.
    """

    _active: set = set()                   # one conversation per channel
    _turn_ids = itertools.count(1)

    def __init__(self, ws, esl_host: str = "127.0.0.1", esl_port: int = 8021,
                 esl_password: str = "ClueCon", pipe_dir: str = "/dev/shm/ai-voice-agent"):
        self.ws = ws
        self.esl = EslConnection(esl_host, esl_port, esl_password, self._on_event)
        self.pipe_dir = pipe_dir
        self.uuid = ""
        self._ctx: dict = {}
        self._turn: Optional[_Turn] = None
        self._hungup = asyncio.Event()
        self._inbuf = bytearray()
        self._claimed = False
        self._accepted = False

    # ---- identity ---------------------------------------------------------
    async def handshake(self) -> str:
        query = parse_qs(urlsplit(self.ws.request.path).query)
        uuid = (query.get("uuid") or [""])[0]
        if not _UUID_RE.match(uuid):
            log.warning("mod_audio_stream connection carried no valid ?uuid=; start "
                        "it with ws://host:port/?uuid=${uuid}")
            return ""
        if uuid in self._active:
            log.warning("rejecting a second stream for %s", uuid)
            return ""
        self._active.add(uuid)
        self._claimed = True
        self.uuid = uuid
        try:
            await self.esl.connect(uuid)
            persona = await self.esl.api(f"uuid_getvar {uuid} ai_persona")
        except (EslError, OSError, asyncio.TimeoutError) as e:
            log.error("event socket %s:%s unavailable: %s", self.esl.host, self.esl.port, e)
            return ""
        if persona.startswith("-ERR") or persona in ("", "_undef_"):
            log.warning("rejecting %s: no such channel, or no ai_persona set on it", uuid)
            return ""
        caller = await self.esl.api(f"uuid_getvar {uuid} caller_id_number")
        self._ctx = {"uuid": uuid, "persona": persona,
                     "caller": "" if caller.startswith("-ERR") or caller == "_undef_" else caller}
        try:
            os.makedirs(self.pipe_dir, mode=0o755, exist_ok=True)
        except OSError as e:
            log.error("cannot create pipe_dir %s: %s", self.pipe_dir, e)
            return ""
        self._accepted = True
        return uuid

    def call_context(self) -> dict:
        return dict(self._ctx)

    # ---- events -----------------------------------------------------------
    def _on_event(self, ev: Dict[str, str]) -> None:
        name = ev.get("Event-Name")
        if name == "CHANNEL_HANGUP":
            self._hungup.set()
            return
        turn = self._turn
        if turn is None or ev.get("Playback-File-Path") != turn.path:
            return
        if name == "PLAYBACK_START":
            # The event carries FreeSWITCH's own clock; map it onto ours rather
            # than trusting when it happened to reach us.
            try:
                ts = int(ev["Event-Date-Timestamp"]) / 1e6
                turn.start_mono = time.monotonic() - max(0.0, time.time() - ts)
            except (KeyError, ValueError):
                turn.start_mono = time.monotonic()
            turn.started.set()
        elif name == "PLAYBACK_STOP":
            turn.stopped.set()

    # ---- caller audio -----------------------------------------------------
    async def read_audio(self) -> Optional[bytes]:
        while len(self._inbuf) < FRAME_BYTES:
            if self._hungup.is_set() and not self._inbuf:
                return None
            try:
                msg = await self.ws.recv()
            except ConnectionClosed:
                return None
            if isinstance(msg, str):
                return b""                     # metadata / text, not audio
            if not self._inbuf and len(msg) == FRAME_BYTES:
                return msg
            self._inbuf.extend(msg)
        # STREAM_BUFFER_SIZE above 20 ms sends several frames per message;
        # the STT wants them one at a time.
        frame = bytes(self._inbuf[:FRAME_BYTES])
        del self._inbuf[:FRAME_BYTES]
        return frame

    # ---- agent audio ------------------------------------------------------
    async def play(self, pcm: AsyncIterator[bytes], should_stop: Callable[[], bool]) -> None:
        if self._hungup.is_set() or self.esl.closed.is_set():
            raise ConnectionResetError("call is over")
        turn = _Turn(os.path.join(self.pipe_dir, f"{self.uuid}-{next(self._turn_ids)}.L16"))
        os.mkfifo(turn.path, 0o644)
        os.chmod(turn.path, 0o644)             # FreeSWITCH only reads it
        # Read-write so neither side blocks on open, non-blocking so a write can
        # never stall the loop every call shares.
        turn.fd = os.open(turn.path, os.O_RDWR | os.O_NONBLOCK)
        self._turn = turn
        frames = pcm.__aiter__()
        pending: Optional[asyncio.Task] = None
        written = 0          # bytes in the pipe so far, speech and filler
        heard_upto = 0       # bytes up to the end of the last real frame
        broken = False
        try:
            while True:
                if self._gone(turn):
                    break
                if should_stop():
                    broken = True
                    break
                if pending is None:
                    pending = asyncio.ensure_future(frames.__anext__())
                now = time.monotonic()
                start = turn.start_mono or turn.sent_at or now
                ahead = written / BYTE_RATE - (now - start)
                if self._late(turn):
                    log.error("FreeSWITCH never started reading %s", turn.path)
                    broken = True
                    break
                if ahead > LOOKAHEAD_SEC:
                    await asyncio.sleep(min(ahead - LOOKAHEAD_SEC, FRAME_SEC))
                    continue
                # Wait for the next frame, but not past the low-water mark once
                # FreeSWITCH is reading, so the pipe never runs dry.
                wait = FRAME_SEC if not turn.sent_at else max(0.0, ahead - LOW_WATER_SEC)
                done, _ = await asyncio.wait({pending}, timeout=min(wait, FRAME_SEC))
                if not done:
                    if turn.sent_at and ahead < LOW_WATER_SEC:
                        if not await self._write(turn, SILENCE_FRAME, should_stop):
                            broken = True
                            break
                        written += FRAME_BYTES
                    continue
                task, pending = pending, None
                try:
                    chunk = task.result()
                except StopAsyncIteration:
                    break
                if should_stop():
                    broken = True
                    break
                if len(chunk) < FRAME_BYTES:
                    chunk = chunk + b"\x00" * (FRAME_BYTES - len(chunk))
                for off in range(0, len(chunk) - FRAME_BYTES + 1, FRAME_BYTES):
                    if not await self._write(turn, chunk[off:off + FRAME_BYTES], should_stop):
                        broken = True
                        break
                    written += FRAME_BYTES
                if broken:
                    break
                heard_upto = written
                if not turn.sent_at:
                    # Broadcast only once there is audio in the pipe, so
                    # FreeSWITCH's first read has something to return.
                    reply = await self.esl.api(f"uuid_broadcast {self.uuid} {turn.path} aleg")
                    if not reply.startswith("+OK"):
                        log.error("uuid_broadcast failed: %s", reply)
                        broken = True
                        break
                    turn.sent_at = time.monotonic()

            if self._hungup.is_set():
                raise ConnectionResetError("caller hung up during playback")
            if broken or self._gone(turn) or not turn.sent_at:
                return                          # stopped, or nothing to say
            for _ in range(TAIL_PAD_FRAMES):
                if not await self._write(turn, SILENCE_FRAME, should_stop):
                    if self._hungup.is_set():
                        raise ConnectionResetError("caller hung up during playback")
                    broken = True
                    return
            # Keep our end open until FreeSWITCH has opened its own. Opening a
            # FIFO for reading blocks until there is a writer, so closing first
            # would hang the channel thread in open().
            if not await self._wait_event(turn.started, turn.sent_at + START_TIMEOUT_SEC, should_stop, turn):
                if self._hungup.is_set():
                    raise ConnectionResetError("caller hung up during playback")
                if not turn.stopped.is_set():
                    if not should_stop():
                        log.error("FreeSWITCH never started reading %s", turn.path)
                    broken = True               # drop the broadcast if still queued
                return
            self._finish(turn)
            self._close_fd(turn)                # EOF ends the playback after the pad
            # Return once the caller has heard the last real frame.
            end = turn.start_mono + heard_upto / BYTE_RATE
            while time.monotonic() < end:
                if should_stop():
                    broken = True
                    return
                if self._hungup.is_set():
                    raise ConnectionResetError("caller hung up during playback")
                if turn.stopped.is_set():
                    return
                await asyncio.sleep(min(end - time.monotonic(), FRAME_SEC))
        finally:
            if pending is not None:
                pending.cancel()
            if broken and turn.sent_at and not self._gone(turn):
                # Stop FreeSWITCH first: closing the pipe would only give it EOF
                # after playing out everything still buffered.
                try:
                    await self.esl.api(f"uuid_break {self.uuid} all")
                except EslError:
                    pass
            # Name first, then descriptor: once the name is gone nothing can
            # open the pipe after our end closes and block there for a writer.
            self._finish(turn)
            self._close_fd(turn)
            if self._turn is turn:
                self._turn = None

    def _gone(self, turn: _Turn) -> bool:
        return self._hungup.is_set() or self.esl.closed.is_set() or turn.stopped.is_set()

    @staticmethod
    def _late(turn: _Turn) -> bool:
        """Broadcast accepted, but FreeSWITCH has not started reading in time."""
        return (bool(turn.sent_at) and not turn.started.is_set()
                and time.monotonic() - turn.sent_at > START_TIMEOUT_SEC)

    async def _write(self, turn: _Turn, frame: bytes, should_stop: Callable[[], bool]) -> bool:
        """Write one frame without blocking. False if the turn ended first."""
        loop = asyncio.get_running_loop()
        while True:
            try:
                os.write(turn.fd, frame)        # 320 B < PIPE_BUF: all or nothing
                return True
            except BlockingIOError:
                pass
            except OSError as e:
                if e.errno == errno.EINTR:
                    continue
                raise
            # Pipe full: FreeSWITCH is not reading. Wait for room, but keep
            # checking whether the turn is over, since it may never read again.
            ready = loop.create_future()
            loop.add_writer(turn.fd, lambda: ready.done() or ready.set_result(None))
            try:
                await asyncio.wait_for(ready, timeout=FRAME_SEC)
            except asyncio.TimeoutError:
                pass
            finally:
                loop.remove_writer(turn.fd)
            if should_stop() or self._gone(turn) or self._late(turn):
                return False

    async def _wait_event(self, ev: asyncio.Event, deadline: float,
                          should_stop: Callable[[], bool], turn: _Turn) -> bool:
        while not ev.is_set():
            if should_stop() or self._gone(turn) or time.monotonic() > deadline:
                return False
            await asyncio.sleep(FRAME_SEC)
        return True

    @staticmethod
    def _close_fd(turn: _Turn) -> None:
        if turn.fd >= 0:
            try:
                os.close(turn.fd)
            except OSError:
                pass
            turn.fd = -1

    @staticmethod
    def _finish(turn: _Turn) -> None:
        # FreeSWITCH keeps its own descriptor, so the name can go once it has
        # opened the pipe. A fresh pipe is made for the next turn. The turn stays
        # current until play() returns so its PLAYBACK_STOP is still recognised.
        try:
            os.unlink(turn.path)
        except FileNotFoundError:
            pass

    # ---- teardown ---------------------------------------------------------
    async def close(self) -> None:
        """Safe to call more than once, and after a rejected handshake.

        A rejected connection never touches the channel it named: that call is
        not ours, and hanging it up would let anyone who can reach the port
        drop calls.
        """
        if self._accepted and not self._hungup.is_set() and not self.esl.closed.is_set():
            try:
                await self.esl.api(f"uuid_audio_stream {self.uuid} stop")
                # Hang up only if the call is still parked on us. If a tool
                # transferred it somewhere else, leave it alone.
                app = await self.esl.api(f"uuid_getvar {self.uuid} current_application")
                if app == "park":
                    await self.esl.api(f"uuid_kill {self.uuid}")
            except EslError:
                pass
        await self.esl.close()
        try:
            await self.ws.close()
        except Exception:
            pass
        self._accepted = False
        if self._claimed:
            try:
                for name in os.listdir(self.pipe_dir):
                    if name.startswith(self.uuid + "-"):
                        os.unlink(os.path.join(self.pipe_dir, name))
            except OSError:
                pass
        if self._claimed:
            self._active.discard(self.uuid)
            self._claimed = False
