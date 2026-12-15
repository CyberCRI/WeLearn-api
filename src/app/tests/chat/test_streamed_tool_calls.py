"""Streamed tool calls through the chat model, as the agent receives them.

DeepSeek served through Mistral's API sends a tool call over several deltas: the
id and the name first, then the arguments in pieces, at index 0 and with no id.
langchain-mistralai before 1.2.1 gave each of those pieces a random id, so they
never merged and the agent looped. Mistral's own models send a whole call in one
delta, and must stay unchanged.
"""

import asyncio
import json
import unittest

import httpx
from langchain_core.messages import HumanMessage
from pydantic import SecretStr

from src.app.shared.infra.llm_impact import ImpactTrackedChatMistralAI

NAME = "get_resources_about_sustainability"


def _delta(*tool_calls: dict) -> dict:
    return {
        "model": "deepseek-v4-1-flash-1017",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": "", "tool_calls": tool_calls},
            }
        ],
    }


_END = {
    "model": "deepseek-v4-1-flash-1017",
    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
}


def _model(chunks: list[dict]) -> ImpactTrackedChatMistralAI:
    def transport(request: httpx.Request) -> httpx.Response:
        events = "".join(f"data: {json.dumps(c)}\n\n" for c in [*chunks, _END])
        return httpx.Response(
            200,
            text=events + "data: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    return ImpactTrackedChatMistralAI(
        model_name="deepseek-v4-1-flash-1017",
        api_key=SecretStr("test-key"),
        async_client=httpx.AsyncClient(
            base_url="https://example.invalid",
            transport=httpx.MockTransport(transport),
        ),
    )


def _stream(chunks: list[dict]):
    async def run():
        merged = None
        async for chunk in _model(chunks).astream([HumanMessage("buses?")]):
            merged = chunk if merged is None else merged + chunk
        return merged

    return asyncio.run(run())


class StreamedToolCallTests(unittest.TestCase):
    def test_tool_call_split_over_deltas_is_assembled_once(self):
        merged = _stream(
            [
                _delta(
                    {
                        "id": "chatcmpl-tool-1",
                        "type": "function",
                        "function": {"name": NAME, "arguments": ""},
                        "index": 0,
                    }
                ),
                _delta(
                    {
                        "function": {"name": "", "arguments": '{"rag_query": "Port'},
                        "index": 0,
                    }
                ),
                _delta(
                    {
                        "function": {"name": "", "arguments": ' Velan buses"}'},
                        "index": 0,
                    }
                ),
            ]
        )

        self.assertEqual(
            merged.tool_calls,
            [
                {
                    "name": NAME,
                    "args": {"rag_query": "Port Velan buses"},
                    "id": "chatcmpl-tool-1",
                    "type": "tool_call",
                }
            ],
        )
        self.assertEqual(merged.invalid_tool_calls, [])

    def test_whole_tool_call_in_one_delta_keeps_its_id(self):
        merged = _stream(
            [
                _delta(
                    {
                        "id": "pqpbrSPZk",
                        "type": "function",
                        "function": {"name": NAME, "arguments": '{"rag_query": "x"}'},
                        "index": 0,
                    }
                )
            ]
        )

        self.assertEqual(
            [(c["name"], c["args"], c["id"]) for c in merged.tool_calls],
            [(NAME, {"rag_query": "x"}, "pqpbrSPZk")],
        )

    def test_parallel_tool_calls_in_one_delta_stay_apart(self):
        merged = _stream(
            [
                _delta(
                    {
                        "id": "a1",
                        "function": {"name": NAME, "arguments": '{"rag_query": "x"}'},
                        "index": 0,
                    },
                    {
                        "id": "a2",
                        "function": {"name": NAME, "arguments": '{"rag_query": "y"}'},
                        "index": 1,
                    },
                )
            ]
        )

        self.assertEqual(
            [(c["args"], c["id"]) for c in merged.tool_calls],
            [({"rag_query": "x"}, "a1"), ({"rag_query": "y"}, "a2")],
        )

    def test_tool_call_without_an_id_gets_one(self):
        # the tool's answer must name the call it answers
        merged = _stream(
            [
                _delta(
                    {
                        "function": {"name": NAME, "arguments": '{"rag_query": "x"}'},
                        "index": 0,
                    }
                )
            ]
        )

        self.assertEqual(len(merged.tool_calls), 1)
        self.assertTrue(merged.tool_calls[0]["id"])


if __name__ == "__main__":
    unittest.main()
