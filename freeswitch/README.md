# FreeSWITCH

The agent runs on FreeSWITCH too. Caller audio reaches it through
[mod_audio_stream](https://github.com/amigniter/mod_audio_stream), and replies
are played back over the event socket.

```
  ┌────────┐  RTP  ┌────────────┐  mod_audio_stream (WS, 8 kHz)  ┌────────────────┐
  │ Caller │◀────▶│ FreeSWITCH │ ─────────────────────────────▶ │ ai-voice-agent │
  └────────┘       │            │ ◀───── event socket ────────── │                │
                   │            │ ◀── reply pipe (.L16, tmpfs) ─ │                │
                   └────────────┘                                └────────────────┘
```

## What you need

- FreeSWITCH 1.10 with `mod_event_socket` and `mod_lua` (both are loaded by default).
- mod_audio_stream, public edition 1.2.0 or later. It is AGPL-3.0 with a linking exception for FreeSWITCH, so build it from [its source](https://github.com/amigniter/mod_audio_stream). The agent only needs the public, one-way edition. The two-way edition is a separate closed-source build under its own licence, and nothing here uses it.
- The agent on the same host as FreeSWITCH, or in a container that shares the reply-pipe directory with it (see [Containers](#containers)).

## Set up

1. Build and load mod_audio_stream, following its README, then add `<load module="mod_audio_stream"/>` to `modules.conf.xml`.
2. In the agent's `config.yaml`, enable the listener and give it the event socket password:
   ```yaml
   listen:
     freeswitch_port: 9094
   freeswitch:
     esl_password: <the password from event_socket.conf.xml>
   ```
3. Install the dialplan example and the Lua helper, then reload:
   ```bash
   cp freeswitch/ai-voice-agent.xml /etc/freeswitch/dialplan/default/
   cp freeswitch/ai_voice_agent.lua /usr/share/freeswitch/scripts/
   fs_cli -x reloadxml
   ```
4. Ring your phone and drop into the demo persona:
   ```bash
   fs_cli -x 'originate user/1000 ai-demo XML default'
   ```

To route real calls, set `ai_persona` and run the same three actions from any extension, DID or IVR option:

```xml
<action application="set" data="ai_persona=support"/>
<action application="lua" data="ai_voice_agent.lua"/>
<action application="park"/>
```

There is no `/register` step. The agent accepts a stream only if the channel it names exists on your FreeSWITCH and carries `ai_persona`, and it reads the persona and caller ID from the channel over the event socket. Keep the listener on 127.0.0.1 (the default).

When the conversation ends, the agent hangs the call up if it is still parked. If a tool has moved it elsewhere (for example with `uuid_transfer` from your webhook), it is left alone.

## How replies are played

mod_audio_stream's public edition only streams audio in one direction, so each agent turn is played with one `uuid_broadcast` of a named pipe that the agent writes into.

Queuing a file per sentence does not work: FreeSWITCH 1.10.12 leaves a 100 ms gap between queued broadcasts (worst 120 ms), at every boundary. One playback of a pipe has none. The measurements below were taken from the far leg of a loopback call, so they are what a caller would hear:

| Reply path | Start after broadcast | Gaps | Barge-in cut |
|---|---|---|---|
| Queued `uuid_broadcast` WAV files, 0.5 s or 1 s each | | 100 ms at every file boundary (worst 120 ms) | |
| Pipe named `.r8` (read through libsndfile) | ~1 s | 1.4 s hole: FreeSWITCH reads ~64 KB blocks | |
| Pipe named `.PCMU` | | repeated 240 ms gaps | |
| **Pipe named `.L16` (mod_native_file, what the agent uses)** | **~0.14 s** | **none while audio arrives** | **~50 ms** (`uuid_break all`) |

The transport itself, on the same FreeSWITCH 1.10.12 over a loopback call, with mod_audio_stream public 1.2.0 and a 1 kHz tone standing in for speech synthesis (recorded on the far leg):

| Turn | Playback start after broadcast | Heard | `play()` returned |
|---|---|---|---|
| 2.0 s of audio | 0.105 s | 2.00 s, no gap | at the last frame (+1 ms) |
| 1.0 s, a 2.5 s synthesis stall, 1.0 s | 0.094 s | 1.00 s, 1.48 s silence (the stall less what was buffered), 1.00 s | at the last frame (+1 ms) |
| 5.0 s, interrupted after 1.5 s | 0.103 s | 1.40 s, cut 17 ms after the interrupt | 19 ms after the interrupt |

Caller audio kept flowing through the stall (worst gap between frames 22 ms), so FreeSWITCH never waited on the pipe. All 561 inbound messages were 320 bytes.

What the transport does with that:

- Every turn gets a new pipe. After a barge-in the old one still holds unread audio, and reusing it would play the end of the interrupted answer.
- Writes never block. The pipe is non-blocking, and a full pipe is waited on without holding up other calls. A hangup or PLAYBACK_STOP ends the turn.
- The pipe never runs dry mid-turn. If speech synthesis stalls, silence is written, because FreeSWITCH reading from an empty pipe would freeze the channel, and with it the caller audio that barge-in listens to.
- The finish time is counted from PLAYBACK_START, not from the broadcast, and the two silent frames that flush the end of the pipe are not counted.
- Barge-in sends `uuid_break <uuid> all` and stops writing.

## Containers

FreeSWITCH opens each reply pipe by its path, so the pipe directory (`freeswitch.pipe_dir`, default `/dev/shm/ai-voice-agent`) must be visible at the same path to both. Use a tmpfs volume or a bind mount shared by both containers. NFS and other network filesystems do not carry named pipes.

The agent creates the pipes with mode 0644 and the directory with mode 0755. FreeSWITCH only needs to read them.

## Troubleshooting

- **The caller hears nothing and the log says "never started reading".** FreeSWITCH could not open the pipe. Check that both see `pipe_dir` at the same path, and that the FreeSWITCH user can read it.
- **"no such channel, or no ai_persona set on it".** The dialplan did not set `ai_persona` before the Lua helper ran, or the event socket points at a different FreeSWITCH.
- **The call hangs up straight away and the FreeSWITCH log says "mod_audio_stream did not start".** The agent is not listening on `freeswitch_port`, or mod_audio_stream is not loaded (`fs_cli -x 'module_exists mod_audio_stream'`).
- **Barge-in triggers late.** Keep `STREAM_BUFFER_SIZE` at 20 (the Lua helper sets it). Larger buffers deliver audio in bursts, which upsets the speech detector's timing.
