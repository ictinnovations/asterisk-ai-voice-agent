--[[
  asterisk-ai-voice-agent - FreeSWITCH entry point.

  Starts mod_audio_stream towards the agent and returns, so the dialplan can
  park the call while the agent talks. Hangs up if the stream cannot start,
  rather than leaving the caller parked in silence.

    <action application="set" data="ai_persona=demo"/>
    <action application="lua" data="ai_voice_agent.lua"/>
    <action application="park"/>

  Optional second argument: the agent's URL (default ws://127.0.0.1:9094/).

  Derived from ICTContact (https://www.ictcontact.com).
  ICT Innovations (https://www.ictinnovations.com) - ICT Vision (https://ict.vision)
]]

local url = argv[1] or "ws://127.0.0.1:9094/"

if not session:ready() then return end
if (session:getVariable("ai_persona") or "") == "" then
  session:setVariable("ai_persona", "demo")
end
session:answer()

local uuid = session:get_uuid()
-- 20 ms per message, which is what the agent's VAD clock expects.
session:setVariable("STREAM_BUFFER_SIZE", "20")
local reply = freeswitch.API():executeString(
  "uuid_audio_stream " .. uuid .. " start " .. url .. "?uuid=" .. uuid .. " mono 8k")

if not reply or not reply:find("^%+OK") then
  freeswitch.consoleLog("ERR", "ai-voice-agent: mod_audio_stream did not start: "
    .. tostring(reply) .. "\n")
  session:hangup("DESTINATION_OUT_OF_ORDER")
end
