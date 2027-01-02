"""
STT: OpenAI Whisper + OpenAI realtime + ElevenLabs Scribe + 60db.

Receives 8 kHz slin frames from AudioSocket, runs WebRTC VAD to detect
end-of-utterance, then POSTs the buffered audio to the transcription API.
Yields a final transcript per utterance (via stream() / drain_pending()).

Providers (persona.stt_provider):
  whisper / openai  - OpenAI audio.transcriptions.create (whisper-1).
  elevenlabs        - ElevenLabs Scribe (/v1/speech-to-text, scribe_v1);
                      needs an ElevenLabs API key. Any failure falls back to
                      Whisper for that utterance; a 401/403 disables Scribe
                      for the rest of the call.
  sixtydb / 60db     - 60db POST /stt with a workspace API key; same optional
                      Whisper fallback and per-call auth failure handling.
  openai_realtime   - OpenAI realtime transcription (gpt-4o-transcribe) over a
                      WebSocket (stt_realtime.py), with the OpenAI key. Audio
                      streams while the caller talks and our VAD commits at end
                      of speech, so only the commit round trip is left. Whisper
                      transcribes the same buffered audio if the session is
                      down, refuses us, or is slow.

Design notes
- The buffered providers are not streaming; we VAD-gate instead. The realtime
  provider streams, but the same VAD decides where an utterance ends.
- VAD frames are 20 ms (320 bytes) - matches the AudioSocket frame size.
- An utterance "ends" after MIN_SILENCE_MS of silence following speech.
- A LOOKBACK_MS ring buffer of pre-onset frames is prepended to each utterance
  so the VAD's detection lag does not clip the first word.
- All providers accept WAV; we wrap the buffered PCM as a single WAV.

Derived from ICTContact (https://www.ictcontact.com).
ICT Innovations (https://www.ictinnovations.com) - ICT Vision (https://ict.vision)
Author: Tahir Almas. MIT licensed.
"""

import asyncio
import io
import json
import logging
import re
import time
import wave
from collections import deque
from typing import AsyncIterator, Deque, List, Optional

import webrtcvad
from openai import AsyncOpenAI

from .stt_realtime import OpenAIRealtime, RealtimeError, RealtimeSession

log = logging.getLogger("ai.stt")

ELEVEN_STT_URL       = "https://api.elevenlabs.io/v1/speech-to-text"
ELEVEN_DEFAULT_MODEL = "scribe_v1"
SIXTYDB_STT_URL = "https://api.60db.ai/stt"
MAX_TRANSCRIPT_BYTES = 1024 * 1024

SAMPLE_RATE     = 8000   # slin (16-bit, 8 kHz) / AudioSocket
FRAME_BYTES     = 320    # 20 ms @ 8 kHz mono 16-bit
MIN_VOICE_MS    = 200    # need at least this much voiced audio to count as an utterance
MIN_SILENCE_MS  = 550    # silence after voice that triggers end-of-utterance
MAX_UTTERANCE_MS = 30000 # hard cap (Whisper API per-request limit ~25 MB)
# Barge-in signal: this many CONSECUTIVE voiced frames (240 ms) before we
# report the caller as actively speaking. The sustained-run requirement filters
# out clicks/coughs so the agent isn't cut off by noise.
BARGE_VOICE_RUN_FRAMES = 12
# The VAD only calls a frame voiced once the talk-spurt carries enough energy,
# so a quiet word onset - a leading fricative, the closure before a plosive - is
# already discarded by the time the utterance opens and the transcript starts
# mid-word. Most audible after barge-in, where the caller's first word competes
# with the agent still speaking. Hold the most recent unvoiced frames and
# prepend them at onset. One ring buffer per call, drained at each talk-spurt,
# so the cost stays at LOOKBACK_FRAMES * FRAME_BYTES (4.8 kB) however long the
# call runs.
LOOKBACK_MS     = 300
LOOKBACK_FRAMES = LOOKBACK_MS // 20
# Whisper hallucinates short pleasantries ("Thank you.", ". .") on near-silence.
# Real speech can't pack more than ~8 words into each second of VOICED audio;
# transcripts denser than that are junk and get dropped.
MAX_WORDS_PER_VOICED_SEC = 8.0
# Whisper's well-known silence/noise hallucinations: broadcast/end-credit
# boilerplate a real caller never says. Grammatically valid (so the density
# check misses them) but must be dropped or the agent "replies" to phantoms.
HALLUCINATION_PHRASES = (
    "thankyouforwatching",
    "thanksforwatching",
    "pleasesubscribe",
    "pleaselikeandsubscribe",
)
# Far-end DTX / silence suppression: some endpoints stop sending RTP entirely
# during silence, so Asterisk delivers NO AudioSocket frames and the
# frame-driven silence counter freezes - the utterance never closes and caller
# speech is only transcribed at hangup. Any wall-clock gap between frames
# longer than this is itself treated as silence. Nominal cadence is one frame
# per 20 ms; 120 ms = 5+ consecutive missing frames.
FRAME_GAP_MS = 120
# Realtime STT: how long a commit may take before the buffered audio goes to
# whisper instead. Measured commits take a few hundred ms; this is the failure case.
RT_COMMIT_TIMEOUT_SEC = 2.0


class StreamingSTT:
    def __init__(self, provider: str, model: str, language: str,
                 api_key: Optional[str] = None,
                 elevenlabs_api_key: Optional[str] = None,
                 min_silence_ms: Optional[int] = None,
                 sixtydb_api_key: Optional[str] = None):
        self.provider = (provider or "whisper").strip().lower()
        self.model    = model
        self.language = language
        self.api_key  = api_key
        self.elevenlabs_api_key = elevenlabs_api_key or ""
        self.sixtydb_api_key = sixtydb_api_key or ""
        self._sixtydb = False
        self._sixtydb_disabled = False
        self.min_silence_ms = int(min_silence_ms) if min_silence_ms else MIN_SILENCE_MS
        self._vad     = None
        self._client  = None
        # ElevenLabs Scribe state (per call)
        self._eleven          = False   # provider active for this call
        self._eleven_disabled = False   # tripped on auth failure; whisper thereafter
        self._http            = None    # httpx.AsyncClient, created in start()
        # State
        self._buf       = bytearray()
        self._voice_ms  = 0
        self._silence_ms = 0
        self._voice_run = 0          # consecutive voiced frames (barge-in signal)
        # Pre-onset frames, kept only while no utterance is open.
        self._lookback: Deque[bytes] = deque(maxlen=LOOKBACK_FRAMES)
        self._utterance_started = False
        self._out_queue: asyncio.Queue = asyncio.Queue()
        # Wall-clock arrival time of the last frame (loop.time()); drives DTX
        # gap detection in feed() and _gap_watchdog().
        self._last_frame_t: Optional[float] = None
        self._gap_task: Optional[asyncio.Task] = None
        # Realtime STT state (per call)
        self._rt: Optional[RealtimeSession] = None
        self._rt_utt = False          # the open utterance is being streamed
        self._rt_tasks: set = set()   # commits waiting for their transcript

    @property
    def voice_active(self) -> bool:
        """True while the caller is in a sustained talk-spurt (>=240 ms of
        consecutive voiced frames). Used by the orchestrator for barge-in."""
        return self._voice_run >= BARGE_VOICE_RUN_FRAMES

    def has_pending(self) -> bool:
        """True if finished transcripts are waiting in the output queue."""
        return self._out_queue.qsize() > 0

    def drain_pending(self) -> List[dict]:
        """Pop every transcript currently queued, without waiting. Lets the
        consumer coalesce a backlog into one LLM turn instead of replying to
        each stale utterance in sequence."""
        out: List[dict] = []
        while True:
            try:
                item = self._out_queue.get_nowait()
            except asyncio.QueueEmpty:
                return out
            if item is None:
                self._out_queue.put_nowait(None)  # close() sentinel - keep it
                return out
            out.append(item)

    async def start(self) -> None:
        if self.provider in ("sixtydb", "60db"):
            if not isinstance(self.sixtydb_api_key, str) or not self.sixtydb_api_key.strip():
                raise RuntimeError("60db API key not configured (providers.sixtydb.api_key)")
            import httpx
            self._http = httpx.AsyncClient(timeout=httpx.Timeout(15.0, connect=5.0),
                                          follow_redirects=False)
            self._sixtydb = True
        elif self.provider in ("elevenlabs", "scribe"):
            if self.elevenlabs_api_key:
                import httpx  # lazy: only needed for cloud Scribe
                self._http = httpx.AsyncClient(timeout=httpx.Timeout(15.0, connect=5.0))
                self._eleven = True
            else:
                log.warning("stt provider=elevenlabs but api_key missing; using whisper")
        elif self.provider == "openai_realtime":
            # Same OpenAI key as Whisper; without one the check below refuses the call.
            if self.api_key:
                self._rt = OpenAIRealtime(self.api_key, self.language, self.model)
                try:
                    await self._rt.connect()
                except RealtimeError as e:
                    if e.auth:
                        log.error("realtime STT refused the key (%s); whisper for this call", e)
                        self._rt = None
                    else:
                        # Keep the session object: the next utterance retries.
                        log.warning("realtime STT unavailable at call start (%s); "
                                    "whisper until it connects", e)
        elif self.provider not in ("whisper", "openai"):
            log.warning("stt provider=%s not implemented; using openai/whisper", self.provider)
        if not self.api_key:
            if not self._eleven and not self._sixtydb:
                raise RuntimeError("OpenAI API key not configured (providers.openai.api_key)")
            log.warning("no OpenAI key - cloud STT active without whisper fallback")
        # WebRTC VAD: 0=least aggressive, 3=most. 2 is good for phone audio.
        self._vad = webrtcvad.Vad(2)
        if self.api_key:
            self._client = AsyncOpenAI(api_key=self.api_key)
        self._gap_task = asyncio.create_task(self._gap_watchdog())
        log.info("STT ready: provider=%s model=%s language=%s",
                 "sixtydb" if self._sixtydb else "elevenlabs" if self._eleven
                 else self._rt.name if self._rt is not None else "whisper",
                 self._rt.model if self._rt is not None else self.model, self.language)

    async def feed(self, samples: bytes) -> None:
        """Called for every 20 ms inbound audio frame. Drives VAD state."""
        now = asyncio.get_running_loop().time()
        if self._last_frame_t is not None and self._utterance_started:
            gap_ms = (now - self._last_frame_t) * 1000.0
            if gap_ms >= FRAME_GAP_MS:
                # Frames stopped flowing (DTX / sparse comfort noise): the
                # missing interval was silence the VAD never got to see.
                self._voice_run = 0
                self._silence_ms += int(gap_ms - 20)
                if self._voice_ms >= MIN_VOICE_MS and self._silence_ms >= self.min_silence_ms:
                    # Close the stalled utterance before this frame starts a new
                    # one, so post-gap speech isn't merged into it.
                    await self._flush()
        self._last_frame_t = now
        if len(samples) != FRAME_BYTES:
            if len(samples) < FRAME_BYTES:
                samples = samples + b"\x00" * (FRAME_BYTES - len(samples))
            else:
                samples = samples[:FRAME_BYTES]

        is_voice = False
        try:
            is_voice = self._vad.is_speech(samples, SAMPLE_RATE)
        except Exception as e:
            log.debug("vad error: %s", e)

        if is_voice:
            if not self._utterance_started:
                head = b"".join(self._lookback)
                self._buf.extend(head)
                self._lookback.clear()
                await self._rt_open(head)
            self._utterance_started = True
            self._voice_ms += 20
            self._voice_run += 1
            self._silence_ms = 0
            self._buf.extend(samples)
            await self._rt_send(samples)
        elif self._utterance_started:
            self._voice_run = 0
            self._silence_ms += 20
            self._buf.extend(samples)   # keep trailing silence for a natural cutoff
            await self._rt_send(samples)
            if self._voice_ms >= MIN_VOICE_MS and self._silence_ms >= self.min_silence_ms:
                await self._flush()
        else:
            self._lookback.append(samples)

        # Hard cap so memory stays bounded if VAD never sees an end.
        if len(self._buf) > MAX_UTTERANCE_MS * SAMPLE_RATE * 2 // 1000:
            log.warning("MAX_UTTERANCE reached, flushing")
            await self._flush()

    def _take_buffer(self) -> tuple:
        """Grab the current utterance buffer and reset VAD state."""
        pcm = bytes(self._buf)
        voice_ms = self._voice_ms
        self._buf       = bytearray()
        self._voice_ms  = 0
        self._silence_ms = 0
        self._voice_run = 0
        self._utterance_started = False
        return pcm, voice_ms

    @staticmethod
    def _plausible(text: str, voice_ms: int) -> bool:
        """Reject Whisper hallucinations: punctuation-only output, or more words
        than a human can utter in the voiced audio we actually saw."""
        words = re.findall(r"[\w']+", text)
        if not words:
            return False
        squashed = re.sub(r"\s+", "", text).lower()
        for bad in HALLUCINATION_PHRASES:
            if bad in squashed:
                return False
        max_words = max(1.0, voice_ms / 1000.0 * MAX_WORDS_PER_VOICED_SEC)
        return len(words) <= max_words

    @staticmethod
    def _wrap_wav(pcm: bytes) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm)
        return buf.getvalue()

    async def _transcribe_eleven(self, wav_bytes: bytes) -> str:
        """POST WAV to ElevenLabs Scribe; return raw text (may raise)."""
        model = self.model if (self.model or "").startswith("scribe") else ELEVEN_DEFAULT_MODEL
        data = {"model_id": model}
        if self.language:
            data["language_code"] = self.language.split("-")[0]
        resp = await self._http.post(
            ELEVEN_STT_URL,
            headers={"xi-api-key": self.elevenlabs_api_key},
            data=data,
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
        )
        resp.raise_for_status()
        return (resp.json().get("text") or "").strip()

    async def _transcribe_sixtydb(self, wav_bytes: bytes) -> str:
        """POST the existing 8 kHz WAV; validate the final transcript response."""
        data = {}
        if self.language and self.language.lower() != "auto":
            data["language"] = self.language.split("-")[0].lower()
        async with self._http.stream(
            "POST", SIXTYDB_STT_URL,
            headers={"Authorization": "Bearer " + self.sixtydb_api_key},
            data=data,
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
        ) as resp:
            resp.raise_for_status()
            body = bytearray()
            async for chunk in resp.aiter_bytes():
                body.extend(chunk)
                if len(body) > MAX_TRANSCRIPT_BYTES:
                    raise ValueError("60db transcript response exceeds 1 MiB")
            result = json.loads(body)
        if not isinstance(result, dict):
            raise ValueError("60db returned an invalid response object")
        if result.get("success") is False or result.get("error") or result.get("error_code"):
            raise ValueError("60db reported a transcription error")
        text = result.get("text")
        if not isinstance(text, str):
            raise ValueError("60db response must contain text")
        return text.strip()

    async def _transcribe_whisper(self, wav_bytes: bytes) -> str:
        """POST WAV to OpenAI Whisper; return raw text or '' on error."""
        wav_buf = io.BytesIO(wav_bytes)
        wav_buf.name = "audio.wav"   # OpenAI SDK reads .name to set the MIME type
        try:
            resp = await self._client.audio.transcriptions.create(
                model=self.model if (self.model or "").startswith("whisper") else "whisper-1",
                file=wav_buf,
                language=(self.language.split("-")[0]
                          if self.language and self.language.lower() != "auto" else None),
                response_format="json",
            )
            return (resp.text or "").strip()
        except Exception as e:
            log.error("Whisper API error: %s", e)
            return ""

    async def _transcribe(self, pcm: bytes, voice_ms: int) -> str:
        """Transcribe buffered PCM; return plausible text or ''."""
        wav_bytes = self._wrap_wav(pcm)
        log.debug("STT submit: %d bytes (%d ms voice)", len(pcm), voice_ms)

        text = None
        if self._sixtydb and not self._sixtydb_disabled:
            try:
                text = await self._transcribe_sixtydb(wav_bytes)
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status in (401, 403):
                    self._sixtydb_disabled = True
                    log.error("60db STT auth failed (%s); disabled for this call", status)
                else:
                    log.warning("60db STT failed (%s%s); trying configured Whisper fallback",
                                type(exc).__name__, f", HTTP {status}" if status else "")
        elif self._eleven and not self._eleven_disabled:
            try:
                text = await self._transcribe_eleven(wav_bytes)
            except Exception as e:
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status in (401, 403):
                    self._eleven_disabled = True
                    log.error("elevenlabs STT auth failed (%s); whisper fallback "
                              "for the rest of this call", status)
                else:
                    log.warning("elevenlabs STT failed (%s); whisper fallback "
                                "for this utterance", e)

        if text is None:
            if self._client is None:
                return ""
            text = await self._transcribe_whisper(wav_bytes)

        if text and not self._plausible(text, voice_ms):
            log.info("STT dropped implausible transcript (%d ms voice): %r", voice_ms, text)
            return ""
        return text

    # ---- realtime STT ------------------------------------------------------
    async def _rt_open(self, head: bytes) -> None:
        """An utterance opened: stream it, starting with the lookback frames."""
        self._rt_utt = False
        if self._rt is None or self._rt.auth_failed:
            return
        self._rt.ensure_connected()
        self._rt_utt = True
        await self._rt.send(head)

    async def _rt_send(self, frame: bytes) -> None:
        if self._rt_utt and self._rt is not None:
            await self._rt.send(frame)

    async def _rt_commit(self):
        """Commit the streamed utterance; None if it must go to whisper instead."""
        streamed, self._rt_utt = self._rt_utt, False
        if not streamed or self._rt is None:
            return None
        return await self._rt.commit()

    async def _rt_finish(self, fut, pcm: bytes, voice_ms: int) -> None:
        """Wait for a committed transcript off the audio path, falling back to
        whisper on the buffered audio if the session fails or is slow."""
        text = None
        try:
            text = await asyncio.wait_for(fut, RT_COMMIT_TIMEOUT_SEC)
            log.info("realtime STT: transcript %.0f ms after commit",
                     (time.monotonic() - fut.sent_at) * 1000)
        except asyncio.TimeoutError:
            log.warning("realtime STT: no transcript %.1f s after commit; whisper for this "
                        "utterance, new session for the next", RT_COMMIT_TIMEOUT_SEC)
            self._rt.discard()
        except RealtimeError as e:
            log.warning("realtime STT failed (%s); whisper for this utterance", e)
        if text is None:
            text = await self._transcribe(pcm, voice_ms)
        elif text and not self._plausible(text, voice_ms):
            log.info("STT dropped implausible transcript (%d ms voice): %r", voice_ms, text)
            text = ""
        if text:
            await self._out_queue.put({"text": text, "is_final": True, "confidence": None})

    async def _flush(self) -> None:
        if not self._buf:
            return
        fut = await self._rt_commit()
        pcm, voice_ms = self._take_buffer()
        if fut is not None:
            # Not awaited here: feed() is on the caller-audio path, and barge-in
            # needs the next frames read while the transcript is on its way.
            task = asyncio.create_task(self._rt_finish(fut, pcm, voice_ms))
            self._rt_tasks.add(task)
            task.add_done_callback(self._rt_tasks.discard)
            return
        text = await self._transcribe(pcm, voice_ms)
        if text:
            await self._out_queue.put({"text": text, "is_final": True, "confidence": None})

    async def finalize_text(self) -> str:
        """Hangup-time flush: transcribe whatever utterance was in progress when
        the call ended (VAD never saw its trailing silence). Returns the text
        instead of queueing it - the consumer task is being torn down."""
        if not self._buf or self._voice_ms < MIN_VOICE_MS:
            self._rt_utt = False
            self._take_buffer()
            return ""
        fut = await self._rt_commit()
        pcm, voice_ms = self._take_buffer()
        if fut is not None:
            try:
                text = await asyncio.wait_for(fut, RT_COMMIT_TIMEOUT_SEC)
                return text if text and self._plausible(text, voice_ms) else ""
            except (asyncio.TimeoutError, RealtimeError):
                pass
        return await self._transcribe(pcm, voice_ms)

    async def _gap_watchdog(self):
        """Close utterances by wall clock when frames stop arriving.

        With full far-end DTX there may be NO further frames after the caller
        stops talking, so even the gap credit in feed() never runs (it needs a
        next frame to trigger). Poll: if an utterance is open and no frame has
        arrived for longer than the remaining silence budget, flush it. Also
        unsticks voice_active so barge-in doesn't read a vanished caller as
        still talking."""
        try:
            loop = asyncio.get_running_loop()
            while True:
                await asyncio.sleep(0.1)
                if not self._utterance_started or self._last_frame_t is None:
                    continue
                gap_ms = (loop.time() - self._last_frame_t) * 1000.0
                if gap_ms < FRAME_GAP_MS:
                    continue          # frames still flowing; feed() handles it
                self._voice_run = 0   # caller is not talking now
                if self._voice_ms >= MIN_VOICE_MS and self._silence_ms + gap_ms >= self.min_silence_ms:
                    log.info("frame gap %.0f ms - closing utterance "
                             "(far-end DTX/silence suppression)", gap_ms)
                    await self._flush()
        except asyncio.CancelledError:
            pass

    async def stream(self) -> AsyncIterator[dict]:
        """Yield final transcripts as they arrive. Terminates on close()."""
        while True:
            item = await self._out_queue.get()
            if item is None:
                break
            yield item

    async def close(self) -> None:
        if self._gap_task:
            self._gap_task.cancel()
        if self._rt_tasks:
            # Let transcripts already on their way land before the sentinel.
            await asyncio.wait(set(self._rt_tasks), timeout=RT_COMMIT_TIMEOUT_SEC + 1)
        if self._rt is not None:
            await self._rt.close()
        await self._out_queue.put(None)
        if self._client:
            await self._client.close()
        if self._http is not None:
            try:
                await self._http.aclose()
            except Exception:
                pass
            self._http = None
