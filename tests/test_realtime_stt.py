"""Drives the openai_realtime STT path against a fake OpenAI realtime server.

The fake speaks the transcription protocol: session.created on connect, a
session.update that must switch turn detection off and ask for audio/pcmu,
base64 input_audio_buffer.append messages in, and for each
input_audio_buffer.commit an input_audio_buffer.committed carrying an item id
followed by a transcription.completed for that item. The VAD is stubbed so
utterance boundaries are exact.

Covers what would be silent if wrong: the audio streamed is exactly the
utterance whisper would have been given (lookback included), mu-law encoded,
in 100 ms chunks with one commit at the end; the transcript arrives without
feed() waiting for it, so caller audio keeps flowing; transcripts are matched
to commits by item id even when they come back out of order; a slow, refused
or failed commit falls back to whisper on the same audio; a dropped session
reconnects for the next utterance.

Run: python tests/test_realtime_stt.py
"""

import asyncio
import base64
import json
import sys
import time
from pathlib import Path

from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.http11 import Response

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from asterisk_ai_voice_agent import stt as sttmod
from asterisk_ai_voice_agent import stt_realtime as rtmod
from asterisk_ai_voice_agent.stt import FRAME_BYTES, LOOKBACK_FRAMES, MIN_SILENCE_MS, StreamingSTT
from asterisk_ai_voice_agent.stt_realtime import OpenAIRealtime, RealtimeError, pcm16_to_ulaw

CLOSING = -(-MIN_SILENCE_MS // 20)          # silent frames that end an utterance


class FakeOpenAI:
    def __init__(self, mode="ok", delay=0.05):
        self.mode, self.delay = mode, delay
        self.connections = 0
        self.sessions = []                   # per connection: list of ("audio", bytes) / ("commit",)
        self.updates = []

    async def start(self):
        self.server = await serve(self._conn, "127.0.0.1", 0, process_request=self._check)
        port = self.server.sockets[0].getsockname()[1]
        rtmod.OPENAI_RT_URL = f"ws://127.0.0.1:{port}/v1/realtime?intent=transcription"

    def _check(self, conn, request):
        if self.mode == "auth" or request.headers.get("Authorization") != "Bearer test":
            return Response(401, "Unauthorized", Headers(), b"invalid api key")
        assert "intent=transcription" in request.path, request.path
        return None

    async def _conn(self, ws):
        self.connections += 1
        events = []
        self.sessions.append(events)
        await ws.send(json.dumps({"type": "session.created", "session": {"type": "transcription"}}))
        update = json.loads(await ws.recv())
        self.updates.append(update)
        await ws.send(json.dumps({"type": "session.updated", "session": update["session"]}))
        commits = 0
        async for raw in ws:
            msg = json.loads(raw)
            if msg["type"] == "input_audio_buffer.append":
                events.append(("audio", base64.b64decode(msg["audio"])))
                continue
            assert msg["type"] == "input_audio_buffer.commit", msg
            events.append(("commit",))
            commits += 1
            item = f"item_{self.connections}_{commits}"
            if self.mode == "refuse":
                await ws.send(json.dumps({"type": "error", "error": {
                    "type": "invalid_request_error", "code": "input_audio_buffer_commit_empty",
                    "message": "buffer too small"}}))
                continue
            await ws.send(json.dumps({"type": "input_audio_buffer.committed",
                                      "item_id": item, "previous_item_id": None}))
            if self.mode == "silent":
                continue
            await asyncio.sleep(self.delay)
            if self.mode == "fail":
                await ws.send(json.dumps({"type": "conversation.item.input_audio_transcription.failed",
                                          "item_id": item, "error": {"message": "nope"}}))
                continue
            await ws.send(json.dumps({"type": "conversation.item.input_audio_transcription.completed",
                                      "item_id": item, "transcript": f"u{self.connections}x{commits}"}))
            if self.mode == "drop":
                await ws.close()
                return

    async def stop(self):
        self.server.close()


class ScriptedVad:
    def __init__(self, script):
        self.script, self.i = list(script), 0

    def is_speech(self, _f, _r):
        v = self.script[self.i] if self.i < len(self.script) else False
        self.i += 1
        return v


def frame(n):
    return bytes([n % 251]) * FRAME_BYTES


def utterance(quiet=20, voiced=30):
    return [False] * quiet + [True] * voiced + [False] * (CLOSING + 3)


def expected_audio(quiet=20, voiced=30):
    return b"".join(frame(i) for i in range(quiet - LOOKBACK_FRAMES, quiet + voiced + CLOSING))


async def make_stt(script):
    stt = StreamingSTT(provider="openai_realtime", model="whisper-1", language="en", api_key="test")
    await stt.start()
    stt._vad = ScriptedVad(script)
    whisper = []

    async def fake_whisper(pcm, voice_ms):
        whisper.append(pcm)
        return "from whisper"
    stt._transcribe = fake_whisper
    return stt, whisper


async def feed_all(stt, script, start=0):
    """Feed at real time; return the slowest single feed() call."""
    worst = 0.0
    for i in range(start, start + len(script)):
        t = time.monotonic()
        await stt.feed(frame(i))
        worst = max(worst, time.monotonic() - t)
        await asyncio.sleep(0.02)
    return worst


async def transcripts(stt, n, timeout=3.0):
    out = []
    end = time.monotonic() + timeout
    while len(out) < n and time.monotonic() < end:
        out += [x["text"] for x in stt.drain_pending()]
        await asyncio.sleep(0.02)
    return out


def test_ulaw_matches_g711():
    # Reference points of the G.711 mu-law table (what audioop.lin2ulaw gives).
    pcm = b"".join(v.to_bytes(2, "little", signed=True)
                   for v in (0, 1, -1, 100, -100, 1000, -1000, 8000, -8000, 32767, -32768))
    want = bytes.fromhex("ffff7ef272ce4ea0208000")
    assert pcm16_to_ulaw(pcm) == want, pcm16_to_ulaw(pcm).hex()
    try:
        import audioop                              # gone in 3.13; check every value where present
        allpcm = b"".join(v.to_bytes(2, "little", signed=True) for v in range(-32768, 32768))
        assert pcm16_to_ulaw(allpcm) == audioop.lin2ulaw(allpcm, 2)
        print("ok: mu-law encoder matches audioop.lin2ulaw for all 65536 values")
    except ImportError:
        print("ok: mu-law encoder matches the G.711 reference points")


async def test_streams_the_utterance_and_commits_once():
    fake = FakeOpenAI(delay=0.3)
    await fake.start()
    script = utterance()
    stt, whisper = await make_stt(script)
    worst = await feed_all(stt, script)
    got = await transcripts(stt, 1)
    assert got == ["u1x1"], got
    assert not whisper, "whisper must not run when the realtime transcript arrives"
    audio_in = fake.updates[0]["session"]["audio"]["input"]
    assert fake.updates[0]["session"]["type"] == "transcription", fake.updates[0]
    assert audio_in["turn_detection"] is None and audio_in["format"] == {"type": "audio/pcmu"}, audio_in
    assert audio_in["transcription"] == {"model": "gpt-4o-transcribe", "language": "en"}, audio_in
    events = fake.sessions[0]
    chunks = [e[1] for e in events if e[0] == "audio"]
    assert b"".join(chunks) == pcm16_to_ulaw(expected_audio()), "streamed audio is not the utterance"
    assert all(len(c) == 800 for c in chunks[:-1]), [len(c) for c in chunks]
    assert [e[0] for e in events] == ["audio"] * len(chunks) + ["commit"], [e[0] for e in events]
    # The commit's transcript took 0.3 s; feed() must not have waited for it.
    assert worst < 0.05, f"feed() blocked {worst*1000:.0f} ms"
    await stt.close()
    await fake.stop()
    print(f"ok: lookback + utterance streamed as mu-law in {len(chunks)} chunks of 100 ms, one commit, "
          f"transcript without blocking feed() (worst {worst*1000:.0f} ms)")


async def test_two_utterances_keep_their_order():
    fake = FakeOpenAI(delay=0.2)
    await fake.start()
    script = utterance(quiet=20, voiced=15) + utterance(quiet=5, voiced=15)
    stt, whisper = await make_stt(script)
    await feed_all(stt, script)
    got = await transcripts(stt, 2)
    assert got == ["u1x1", "u1x2"], got
    assert fake.connections == 1 and not whisper
    await stt.close()
    await fake.stop()
    print("ok: two utterances, one session, transcripts in order")


async def test_transcripts_match_commits_by_item_id():
    rt = OpenAIRealtime("test")
    rt._ws = object()                                   # pretend connected; nothing is sent
    loop = asyncio.get_running_loop()
    futs = []
    for _ in range(2):
        fut = loop.create_future()
        rt._pending.append(fut)
        rt._commit_messages()
        futs.append(fut)
    rt._handle({"type": "input_audio_buffer.committed", "item_id": "a"})
    rt._handle({"type": "input_audio_buffer.committed", "item_id": "b"})
    rt._handle({"type": "conversation.item.input_audio_transcription.completed",
                "item_id": "b", "transcript": "second"})
    rt._handle({"type": "conversation.item.input_audio_transcription.completed",
                "item_id": "a", "transcript": " first "})
    assert [f.result() for f in futs] == ["first", "second"]
    assert not rt._pending and not rt._by_item
    print("ok: transcripts that come back out of order go to the commit they belong to")


async def test_short_utterance_is_padded_to_100ms():
    rt = OpenAIRealtime("test")
    rt._buf.extend(b"\x01\x00" * 300)                   # 37.5 ms
    rt._pad_before_commit()
    assert len(rt._buf) == 1600, len(rt._buf)
    print("ok: a commit always carries the 100 ms the API requires")


async def fallback_case(mode, label):
    fake = FakeOpenAI(mode=mode)
    await fake.start()
    saved = sttmod.RT_COMMIT_TIMEOUT_SEC
    sttmod.RT_COMMIT_TIMEOUT_SEC = 0.3
    try:
        script = utterance() + utterance(quiet=5)
        stt, whisper = await make_stt(script)
        await feed_all(stt, script[:len(utterance())])
        got = await transcripts(stt, 1)
        assert got == ["from whisper"], got
        assert whisper[0] == expected_audio(), "whisper must get the same audio that was streamed"
        fake.mode = "ok"
        await feed_all(stt, script[len(utterance()):], start=len(utterance()))
        got = await transcripts(stt, 1)
        assert len(got) == 1 and got[0].endswith("x1" if mode == "silent" else "x2"), got
        assert len(whisper) == 1, len(whisper)
        await stt.close()
    finally:
        sttmod.RT_COMMIT_TIMEOUT_SEC = saved
        await fake.stop()
    print(f"ok: {label} -> whisper on the same audio, realtime again for the next utterance")


async def test_slow_commit_falls_back_to_whisper_and_reconnects():
    await fallback_case("silent", "no transcript in time (new session)")


async def test_failed_transcription_falls_back_to_whisper():
    await fallback_case("fail", "transcription.failed")


async def test_refused_commit_falls_back_to_whisper():
    await fallback_case("refuse", "commit refused with an error event")


async def test_refused_key_uses_whisper():
    fake = FakeOpenAI(mode="auth")
    await fake.start()
    script = utterance()
    stt, whisper = await make_stt(script)
    assert stt._rt is None, "a refused key must not be retried every utterance"
    await feed_all(stt, script)
    got = await transcripts(stt, 1)
    assert got == ["from whisper"] and len(whisper) == 1, (got, whisper)
    await stt.close()
    await fake.stop()
    print("ok: HTTP 401 at call start -> whisper for the call, no retries")


async def test_dropped_session_reconnects():
    fake = FakeOpenAI(mode="drop")
    await fake.start()
    script = utterance(quiet=20, voiced=15) + utterance(quiet=25, voiced=15)
    stt, whisper = await make_stt(script)
    await feed_all(stt, script)
    got = await transcripts(stt, 2)
    assert got == ["u1x1", "u2x1"], got
    assert fake.connections == 2 and not whisper, (fake.connections, whisper)
    await stt.close()
    await fake.stop()
    print("ok: server closed after a transcript; the next utterance reconnected and streamed")


async def main():
    test_ulaw_matches_g711()
    await test_streams_the_utterance_and_commits_once()
    await test_two_utterances_keep_their_order()
    await test_transcripts_match_commits_by_item_id()
    await test_short_utterance_is_padded_to_100ms()
    await test_slow_commit_falls_back_to_whisper_and_reconnects()
    await test_failed_transcription_falls_back_to_whisper()
    await test_refused_commit_falls_back_to_whisper()
    await test_refused_key_uses_whisper()
    await test_dropped_session_reconnects()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except RealtimeError as e:
        sys.exit(f"realtime error: {e}")
