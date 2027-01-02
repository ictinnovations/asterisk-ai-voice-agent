"""Drives the elevenlabs_realtime STT path against a fake ElevenLabs server.

The fake speaks the realtime protocol: session_started on connect, base64
input_audio_chunk messages in, a committed_transcript for each commit. The VAD
is stubbed so utterance boundaries are exact.

Covers what would be silent if wrong: the audio streamed is exactly the
utterance whisper would have been given (lookback included) in 100 ms chunks
with one commit at the end; the transcript arrives without feed() waiting for
it, so caller audio keeps flowing; a slow or refused session falls back to
whisper on the same audio; a dropped session reconnects for the next utterance.

Run: python tests/test_realtime_stt.py
"""

import asyncio
import base64
import json
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.http11 import Response

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from asterisk_ai_voice_agent import stt as sttmod
from asterisk_ai_voice_agent import stt_realtime as rtmod
from asterisk_ai_voice_agent.stt import FRAME_BYTES, LOOKBACK_FRAMES, MIN_SILENCE_MS, StreamingSTT

CLOSING = -(-MIN_SILENCE_MS // 20)          # silent frames that end an utterance


class FakeEleven:
    def __init__(self, mode="ok", delay=0.05):
        self.mode, self.delay = mode, delay
        self.connections = 0
        self.sessions = []                   # per connection: list of (bytes, commit)
        self.queries = []

    async def start(self):
        self.server = await serve(self._conn, "127.0.0.1", 0, process_request=self._check)
        port = self.server.sockets[0].getsockname()[1]
        rtmod.ELEVEN_RT_URL = f"ws://127.0.0.1:{port}/v1/speech-to-text/realtime"

    def _check(self, conn, request):
        if self.mode == "auth" or request.headers.get("xi-api-key") != "test":
            return Response(401, "Unauthorized", Headers(), b"invalid api key")
        self.queries.append(parse_qs(urlsplit(request.path).query))
        return None

    async def _conn(self, ws):
        self.connections += 1
        chunks = []
        self.sessions.append(chunks)
        await ws.send(json.dumps({"message_type": "session_started", "session_id": "s1"}))
        commits = 0
        async for raw in ws:
            msg = json.loads(raw)
            chunks.append((base64.b64decode(msg["audio_base_64"]), msg["commit"]))
            assert msg["message_type"] == "input_audio_chunk" and msg["sample_rate"] == 8000
            if msg["commit"]:
                commits += 1
                if self.mode == "silent":
                    continue
                await asyncio.sleep(self.delay)
                await ws.send(json.dumps({"message_type": "committed_transcript",
                                          "text": f"u{self.connections}x{commits}"}))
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


async def make_stt(script):
    stt = StreamingSTT(provider="elevenlabs_realtime", model="", language="en",
                       api_key="openai-test", elevenlabs_api_key="test")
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


async def test_streams_the_utterance_and_commits_once():
    fake = FakeEleven(delay=0.3)
    await fake.start()
    script = utterance()
    stt, whisper = await make_stt(script)
    worst = await feed_all(stt, script)
    got = await transcripts(stt, 1)
    assert got == ["u1x1"], got
    assert not whisper, "whisper must not run when the realtime transcript arrives"
    q = fake.queries[0]
    assert q["audio_format"] == ["pcm_8000"] and q["commit_strategy"] == ["manual"], q
    assert q["model_id"] == ["scribe_v2_realtime"] and q["language_code"] == ["en"], q
    chunks = fake.sessions[0]
    sent = b"".join(c for c, _ in chunks)
    quiet, voiced = 20, 30
    expect = b"".join(frame(i) for i in range(quiet - LOOKBACK_FRAMES, quiet + voiced + CLOSING))
    assert sent == expect, f"streamed {len(sent)} bytes, expected the {len(expect)}-byte utterance"
    assert all(len(c) == 1600 for c, _ in chunks[:-1]), [len(c) for c, _ in chunks]
    assert [commit for _, commit in chunks] == [False] * (len(chunks) - 1) + [True]
    # The commit's transcript took 0.3 s; feed() must not have waited for it.
    assert worst < 0.05, f"feed() blocked {worst*1000:.0f} ms"
    await stt.close()
    await fake.stop()
    print(f"ok: lookback + utterance streamed in {len(chunks)} chunks of 100 ms, one commit, "
          f"transcript without blocking feed() (worst {worst*1000:.0f} ms)")


async def test_two_utterances_keep_their_order():
    fake = FakeEleven(delay=0.2)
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


async def test_slow_commit_falls_back_to_whisper_and_reconnects():
    fake = FakeEleven(mode="silent")
    await fake.start()
    saved = sttmod.RT_COMMIT_TIMEOUT_SEC
    sttmod.RT_COMMIT_TIMEOUT_SEC = 0.3
    try:
        script = utterance() + utterance(quiet=5)
        stt, whisper = await make_stt(script)
        await feed_all(stt, script[:len(utterance())])
        got = await transcripts(stt, 1)
        assert got == ["from whisper"], got
        quiet, voiced = 20, 30
        expect = b"".join(frame(i) for i in range(quiet - LOOKBACK_FRAMES, quiet + voiced + CLOSING))
        assert whisper[0] == expect, "whisper must get the same audio that was streamed"
        fake.mode = "ok"
        await feed_all(stt, script[len(utterance()):], start=len(utterance()))
        got = await transcripts(stt, 1)
        assert got == ["u2x1"], got
        assert fake.connections == 2, fake.connections
        await stt.close()
    finally:
        sttmod.RT_COMMIT_TIMEOUT_SEC = saved
        await fake.stop()
    print("ok: no transcript in time -> whisper on the same audio, fresh session for the next utterance")


async def test_refused_key_uses_whisper():
    fake = FakeEleven(mode="auth")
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
    fake = FakeEleven(mode="drop")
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
    await test_streams_the_utterance_and_commits_once()
    await test_two_utterances_keep_their_order()
    await test_slow_commit_falls_back_to_whisper_and_reconnects()
    await test_refused_key_uses_whisper()
    await test_dropped_session_reconnects()


if __name__ == "__main__":
    asyncio.run(main())
