"""Drives FreeSwitchTransport against a fake FreeSWITCH.

The fake speaks the event socket protocol and, on uuid_broadcast, reads the
named pipe the way mod_native_file does: one 320-byte frame every 20 ms from a
blocking read, in its own thread, firing PLAYBACK_START and PLAYBACK_STOP.

Covers what would be silent if wrong: the switch vouches for the call, each
turn gets its own pipe, play() returns when the last real frame is heard and
not before, a TTS stall never leaves the pipe empty, barge-in breaks the
playback, and no write can stall the event loop when FreeSWITCH stops reading.

Linux only (named pipes). Run: python tests/test_freeswitch_transport.py
"""

import asyncio
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from asterisk_ai_voice_agent import freeswitch as fsmod
from asterisk_ai_voice_agent.freeswitch import FreeSwitchTransport

CALL = "11111111-2222-3333-4444-555555555555"
OTHER = "99999999-8888-7777-6666-555555555555"
FRAME = 320
START_DELAY = 0.14            # measured on 1.10.12: broadcast to first read


class FakeFreeSwitch:
    """Event socket + a pipe reader that behaves like a channel playing a file."""

    def __init__(self, channels, reads=True, stop_reading_after=None, hangup_after=None):
        self.channels = channels            # uuid -> {var: value}
        self.reads = reads
        self.stop_reading_after = stop_reading_after
        self.hangup_after = hangup_after
        self.commands = []
        self.played = []                    # per broadcast: dict(path, frames, pad, max_wait)
        self.port = 0
        self._writers = []
        self._break = threading.Event()
        self._server = None
        self._loop = None

    async def start(self):
        self._loop = asyncio.get_running_loop()
        self._server = await asyncio.start_server(self._conn, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]

    async def stop(self):
        self._break.set()
        self._server.close()

    def _send(self, w, text):
        if not w.is_closing():
            w.write(text.encode())

    def event(self, name, uuid, **headers):
        body = f"Event-Name: {name}\nUnique-ID: {uuid}\n"
        body += f"Event-Date-Timestamp: {int(time.time() * 1e6)}\n"
        for k, v in headers.items():
            body += f"{k.replace('_', '-')}: {quote(v)}\n"
        body += "\n"
        msg = f"Content-Length: {len(body)}\nContent-Type: text/event-plain\n\n{body}"
        for w in self._writers:
            self._loop.call_soon_threadsafe(self._send, w, msg)

    async def _conn(self, reader, writer):
        self._writers.append(writer)
        writer.write(b"Content-Type: auth/request\n\n")
        buf = b""
        try:
            while True:
                data = await reader.read(4096)
                if not data:
                    return
                buf += data
                while b"\n\n" in buf:
                    raw, buf = buf.split(b"\n\n", 1)
                    self._handle(writer, raw.decode().strip())
        finally:
            self._writers.remove(writer)

    def _reply(self, w, text):
        w.write(f"Content-Type: command/reply\nReply-Text: {text}\n\n".encode())

    def _api(self, w, text):
        w.write(f"Content-Type: api/response\nContent-Length: {len(text)}\n\n{text}".encode())

    def _handle(self, w, cmd):
        self.commands.append(cmd)
        if cmd.startswith("auth "):
            return self._reply(w, "+OK accepted" if cmd == "auth ClueCon" else "-ERR invalid")
        if cmd.startswith(("filter ", "event ")):
            return self._reply(w, "+OK")
        if cmd == "exit":
            return self._reply(w, "+OK bye")
        if not cmd.startswith("api "):
            return self._reply(w, "-ERR command not found")
        args = cmd[4:].split(" ")
        name, uuid = args[0], args[1] if len(args) > 1 else ""
        chan = self.channels.get(uuid)
        if chan is None:
            return self._api(w, "-ERR No such channel!\n")
        if name == "uuid_getvar":
            return self._api(w, chan.get(args[2], "_undef_"))
        if name == "uuid_broadcast":
            self._break.clear()
            threading.Thread(target=self._play, args=(uuid, args[2]), daemon=True).start()
            return self._api(w, "+OK Message sent\n")
        if name == "uuid_break":
            self._break.set()
            return self._api(w, "+OK\n")
        if name == "uuid_kill":
            self.channels.pop(uuid, None)
            self.event("CHANNEL_HANGUP", uuid)
            return self._api(w, "+OK\n")
        return self._api(w, "+OK\n")

    def _play(self, uuid, path):
        rec = {"path": path, "frames": 0, "pad": 0, "max_wait": 0.0, "bytes_after_break": 0}
        self.played.append(rec)
        time.sleep(START_DELAY)
        if not self.reads:
            return
        fd = os.open(path, os.O_RDONLY)     # blocking, like FreeSWITCH
        self.event("PLAYBACK_START", uuid, Playback_File_Path=path)
        t0 = time.monotonic()
        nxt = t0
        try:
            while not self._break.is_set():
                if self.stop_reading_after is not None and time.monotonic() - t0 > self.stop_reading_after:
                    if self.hangup_after is not None:
                        time.sleep(max(0, t0 + self.hangup_after - time.monotonic()))
                        self.channels.pop(uuid, None)
                        self.event("CHANNEL_HANGUP", uuid)
                    return                   # stopped reading, said nothing
                before = time.monotonic()
                data = os.read(fd, FRAME)
                waited = time.monotonic() - before
                if not data:
                    break                    # EOF: writer closed the pipe
                if rec["frames"] > 2:        # ignore the wait for the first frames
                    rec["max_wait"] = max(rec["max_wait"], waited)
                if data == b"\x00" * FRAME:
                    rec["pad"] += 1
                else:
                    rec["frames"] += 1
                    rec["pad"] = 0           # only trailing silence counts as pad
                nxt += 0.02
                time.sleep(max(0, nxt - time.monotonic()))
        finally:
            os.close(fd)
        self.event("PLAYBACK_STOP", uuid, Playback_File_Path=path)


class _Request:
    def __init__(self, path):
        self.path = path


class FakeWS:
    def __init__(self, path, inbound=()):
        self.request = _Request(path)
        self._inbound = list(inbound)
        self.closed = False

    async def recv(self):
        if not self._inbound:
            await asyncio.sleep(3600)
        return self._inbound.pop(0)

    async def close(self):
        self.closed = True


class LoopWatch:
    """Measures the worst event-loop stall while it runs."""

    def __init__(self):
        self.worst = 0.0
        self._task = None

    async def _run(self):
        while True:
            t = time.monotonic()
            await asyncio.sleep(0.01)
            self.worst = max(self.worst, time.monotonic() - t - 0.01)

    def __enter__(self):
        self._task = asyncio.ensure_future(self._run())
        return self

    def __exit__(self, *a):
        self._task.cancel()


async def speech(seconds, stall_at=None, stall=0.0):
    n = int(seconds / 0.02)
    for i in range(n):
        if stall_at is not None and i == int(stall_at / 0.02):
            await asyncio.sleep(stall)
        yield b"\x01\x02" * (FRAME // 2)


async def setup(pipe_dir, **kw):
    channels = {CALL: {"ai_persona": "sales", "caller_id_number": "1001",
                       "current_application": "park"},
                OTHER: {"caller_id_number": "2002", "current_application": "park"}}
    fake = FakeFreeSwitch(channels, **kw)
    await fake.start()
    return fake


def transport(fake, pipe_dir, uuid=CALL, inbound=()):
    return FreeSwitchTransport(FakeWS(f"/?uuid={uuid}", inbound), esl_port=fake.port,
                               pipe_dir=pipe_dir)


async def test_the_switch_vouches_for_the_call(d):
    fake = await setup(d)
    t = transport(fake, d)
    assert await t.handshake() == CALL
    assert t.call_context() == {"uuid": CALL, "persona": "sales", "caller": "1001"}
    subs = [c for c in fake.commands if c.startswith(("filter", "event"))]
    assert subs[0] == f"filter Unique-ID {CALL}" and subs[1].startswith("event plain"), subs
    dup = transport(fake, d)
    assert await dup.handshake() == "", "a second stream for one channel must be refused"
    await dup.close()
    await t.close()
    assert f"api uuid_kill {CALL}" in fake.commands, "a parked call is hung up at the end"
    await fake.stop()
    print("ok: persona and caller come from the channel; one stream per call; parked call hung up on close")


async def test_rejections_touch_nothing(d):
    fake = await setup(d)
    for path in ("/", "/?uuid=not-a-uuid", f"/?uuid={OTHER}",
                 "/?uuid=00000000-0000-0000-0000-000000000000"):
        t = FreeSwitchTransport(FakeWS(path), esl_port=fake.port, pipe_dir=d)
        assert await t.handshake() == "", path
        await t.close()
    assert not any(c.startswith(("api uuid_kill", "api uuid_audio_stream")) for c in fake.commands), \
        fake.commands
    await fake.stop()
    print("ok: no uuid, a bad uuid, a channel without ai_persona and an unknown channel are refused, "
          "and the named call is left alone")


async def test_play_returns_when_the_last_frame_is_heard(d):
    fake = await setup(d)
    t = transport(fake, d)
    await t.handshake()
    t0 = time.monotonic()
    with LoopWatch() as lw:
        await t.play(speech(1.5), lambda: False)
        await t.play(speech(0.4), lambda: False)
    elapsed = time.monotonic() - t0
    await asyncio.sleep(0.2)
    first, second = fake.played
    assert first["path"] != second["path"], "each turn needs a fresh pipe"
    assert first["frames"] == 75 and second["frames"] == 20, (first, second)
    assert first["pad"] <= fsmod.TAIL_PAD_FRAMES, first
    # 1.5 s + 0.4 s of speech, each turn starting 0.14 s after its broadcast.
    expect = 1.9 + 2 * START_DELAY
    assert expect - 0.05 < elapsed < expect + 0.25, f"play() returned after {elapsed:.2f}s, expected ~{expect:.2f}s"
    assert first["max_wait"] < 0.03, f"FreeSWITCH waited {first['max_wait']*1000:.0f} ms on the pipe"
    assert not os.listdir(d), os.listdir(d)
    assert lw.worst < 0.05, f"event loop stalled {lw.worst*1000:.0f} ms"
    await t.close()
    await fake.stop()
    print(f"ok: two turns, two pipes, every frame played, returned at {elapsed:.2f}s (expected {expect:.2f}s), "
          f"pad {first['pad']} frames, pipes removed")


async def test_tts_stall_never_empties_the_pipe(d):
    fake = await setup(d)
    t = transport(fake, d)
    await t.handshake()
    await t.play(speech(1.0, stall_at=0.5, stall=0.6), lambda: False)
    await asyncio.sleep(0.2)
    rec = fake.played[0]
    assert rec["frames"] == 50, rec
    assert rec["max_wait"] < 0.05, f"FreeSWITCH blocked {rec['max_wait']*1000:.0f} ms on an empty pipe"
    await t.close()
    await fake.stop()
    print(f"ok: a 0.6 s synthesis stall was filled with silence; worst read wait {rec['max_wait']*1000:.0f} ms")


async def test_bargein_breaks_the_playback(d):
    fake = await setup(d)
    t = transport(fake, d)
    await t.handshake()
    stop = {"v": False}
    asyncio.get_running_loop().call_later(1.0, lambda: stop.__setitem__("v", True))
    t0 = time.monotonic()
    await t.play(speech(10.0), lambda: stop["v"])
    elapsed = time.monotonic() - t0
    assert elapsed < 1.15, f"barge-in took {elapsed:.2f}s"
    assert f"api uuid_break {CALL} all" in fake.commands, fake.commands
    assert not os.listdir(d), "the interrupted turn's pipe must not survive into the next turn"
    await asyncio.sleep(0.1)
    assert fake.played[0]["frames"] < 60, fake.played[0]
    await t.close()
    await fake.stop()
    print(f"ok: barge-in returned at {elapsed:.2f}s, sent uuid_break all, dropped the pipe")


async def test_switch_never_reads(d):
    fake = await setup(d, reads=False)
    t = transport(fake, d)
    await t.handshake()
    t0 = time.monotonic()
    with LoopWatch() as lw:
        await t.play(speech(10.0), lambda: False)
    elapsed = time.monotonic() - t0
    assert elapsed < fsmod.START_TIMEOUT_SEC + 0.5, elapsed
    assert lw.worst < 0.05, f"event loop stalled {lw.worst*1000:.0f} ms"
    assert f"api uuid_break {CALL} all" in fake.commands
    await t.close()
    await fake.stop()
    print(f"ok: no PLAYBACK_START, turn abandoned at {elapsed:.2f}s, loop never stalled")


async def test_switch_stops_reading_then_hangs_up(d):
    # FreeSWITCH reads 0.3 s, then stops without a word and hangs up at 6 s.
    # The pipe fills (64 KB is ~4 s), so writes hit EAGAIN: they must wait on the
    # loop, not in it, and the hangup must end the turn.
    fake = await setup(d, stop_reading_after=0.3, hangup_after=6.0)
    t = transport(fake, d)
    await t.handshake()
    t0 = time.monotonic()
    with LoopWatch() as lw:
        try:
            await t.play(speech(20.0), lambda: False)
            raise AssertionError("a hangup during playback must raise ConnectionResetError")
        except ConnectionResetError:
            pass
    elapsed = time.monotonic() - t0
    assert 5.9 < elapsed < 6.6, elapsed
    assert lw.worst < 0.05, f"event loop stalled {lw.worst*1000:.0f} ms"
    await t.close()
    await fake.stop()
    print(f"ok: pipe filled with no reader, loop worst stall {lw.worst*1000:.0f} ms, hangup ended the turn at {elapsed:.2f}s")


async def test_read_audio_reframes(d):
    fake = await setup(d)
    t = transport(fake, d, inbound=['{"uuid":"x"}', b"\x05" * 640, b"\x06" * 320])
    await t.handshake()
    assert await t.read_audio() == b""           # metadata text frame
    assert await t.read_audio() == b"\x05" * 320
    assert await t.read_audio() == b"\x05" * 320
    assert await t.read_audio() == b"\x06" * 320
    await t.close()
    await fake.stop()
    print("ok: metadata skipped, 40 ms messages split into 20 ms frames")


async def test_call_needs_no_register(d):
    from asterisk_ai_voice_agent import agent as ag

    class _ReachedPipeline(Exception):
        pass

    def _boom(**_kw):
        raise _ReachedPipeline()

    real_stt, ag.StreamingSTT = ag.StreamingSTT, _boom
    fake = await setup(d)
    try:
        personas = {"demo": {"greeting": "hi"}, "sales": {"greeting": "hello"}}
        t = transport(fake, d)
        call = ag.Call(t, {}, personas, ag.Registry())
        try:
            await call.run()
            raise AssertionError("a call the switch vouches for never reached the pipeline")
        except _ReachedPipeline:
            pass
        assert call.persona.get("greeting") == "hello" and call.persona.get("_caller") == "1001", call.persona
        await t.close()
    finally:
        ag.StreamingSTT = real_stt
        await fake.stop()
    print("ok: Call.run() takes persona and caller from the channel, no /register needed")


async def main():
    tests = [test_the_switch_vouches_for_the_call, test_rejections_touch_nothing, test_call_needs_no_register,
             test_play_returns_when_the_last_frame_is_heard, test_tts_stall_never_empties_the_pipe,
             test_bargein_breaks_the_playback, test_switch_never_reads,
             test_switch_stops_reading_then_hangs_up, test_read_audio_reframes]
    for test in tests:
        with tempfile.TemporaryDirectory() as d:
            pipes = os.path.join(d, "pipes")
            await test(pipes)


if __name__ == "__main__":
    asyncio.run(main())
