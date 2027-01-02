"""Drives LLM.stream_reply() through the real Anthropic SDK against a canned stream.

The other LLM tests fake the client, so they accept any argument and parse no
wire format. That is how anthropic 1.0.0 removing `temperature` went unnoticed:
every real turn failed with "unexpected keyword argument" while the tests
passed. Here the installed SDK builds the request and parses the server-sent
events, with only the HTTP transport mocked, so an argument the SDK no longer
accepts or an event shape it no longer produces fails this test.

Run: python tests/test_llm_sdk.py
"""

import asyncio
import json
import sys
import types
from pathlib import Path

import anthropic._base_client as _base_client
from anthropic import AsyncAnthropic

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from asterisk_ai_voice_agent.llm import LLM
from asterisk_ai_voice_agent.tools import TOOL_SPECS

APOLOGY = "I'm sorry, I had a problem"

# anthropic 1.0 moved from httpx to httpx2; mock whichever the installed SDK uses.
httpx = next(m for m in vars(_base_client).values()
             if isinstance(m, types.ModuleType) and m.__name__ in ("httpx", "httpx2"))


def _sse(events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def _message(blocks, stop_reason):
    events = [{"type": "message_start", "message": {
        "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-sonnet-4-6",
        "content": [], "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 1}}}]
    for i, (kind, value) in enumerate(blocks):
        if kind == "text":
            events += [
                {"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": value}},
            ]
        else:
            name, args = value
            events += [
                {"type": "content_block_start", "index": i, "content_block": {
                    "type": "tool_use", "id": "toolu_test", "name": name, "input": {}}},
                {"type": "content_block_delta", "index": i, "delta": {
                    "type": "input_json_delta", "partial_json": json.dumps(args)}},
            ]
        events.append({"type": "content_block_stop", "index": i})
    events += [{"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": 5}},
               {"type": "message_stop"}]
    return _sse(events)


def _client(body, requests):
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)
    return AsyncAnthropic(api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


async def _turn(llm):
    return [ev async for ev in llm.stream_reply()]


async def test_text_turn_through_the_real_sdk():
    requests = []
    llm = LLM("anthropic", "claude-sonnet-4-6", 0.4, "Be brief.", api_key="test")
    llm._client = _client(_message([("text", "We open at ten on Saturday.")], "end_turn"), requests)
    await llm.add_user("When do you open on Saturday?")
    events = await _turn(llm)
    text = "".join(e["text"] for e in events if e["kind"] == "text")
    assert APOLOGY not in text, f"the SDK rejected the request or the stream: {text!r}"
    assert text == "We open at ten on Saturday.", text
    assert events[-1]["kind"] == "end" and events[-1]["stop_reason"] == "end_turn", events[-1]
    sent = requests[0]
    assert "temperature" not in sent, "temperature must not be sent; anthropic 1.0.0 removed it"
    assert sent["model"] == "claude-sonnet-4-6" and sent["system"] == "Be brief." and sent["stream"] is True
    print("ok: text turn parsed by the installed SDK, no temperature in the request")


async def test_tool_turn_through_the_real_sdk():
    requests = []
    llm = LLM("anthropic", "claude-sonnet-4-6", None, "", tool_specs=TOOL_SPECS,
              tools_enabled=["transfer"], api_key="test")
    body = _message([("text", "Putting you through."), ("tool", ("transfer", {"target": "queue:support"}))],
                    "tool_use")
    llm._client = _client(body, requests)
    await llm.add_user("Can I talk to support?")
    events = await _turn(llm)
    tools = [e for e in events if e["kind"] == "tool"]
    assert tools and tools[0]["name"] == "transfer" and tools[0]["args"] == {"target": "queue:support"}, events
    assert events[-1]["stop_reason"] == "tool_use", events[-1]
    assert [t["name"] for t in requests[0]["tools"]] == ["transfer"], requests[0].get("tools")
    print("ok: tool_use streamed as a tool event with its arguments")


async def main():
    import anthropic
    print("anthropic", anthropic.__version__)
    await test_text_turn_through_the_real_sdk()
    await test_tool_turn_through_the_real_sdk()


if __name__ == "__main__":
    asyncio.run(main())
