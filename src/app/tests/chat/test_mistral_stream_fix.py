import unittest

import langchain_mistralai.chat_models as cm
from langchain_core.messages import AIMessageChunk

import src.app.chat.services.mistral_stream_fix  # noqa: F401


def _delta(tool_calls):
    return {
        "choices": [
            {"delta": {"role": "assistant", "content": "", "tool_calls": tool_calls}}
        ]
    }


def _merge(chunks):
    total = None
    for c in chunks:
        msg, _, _ = cm._convert_chunk_to_message_chunk(c, AIMessageChunk, 0, "", None)
        total = msg if total is None else total + msg
    return total


NAME = "get_resources_about_sustainability"


class TestStreamedToolCallFix(unittest.TestCase):
    def test_patch_is_installed(self):
        self.assertTrue(
            getattr(cm._convert_chunk_to_message_chunk, "_welearn_fixed", False)
        )

    def test_tool_call_split_over_deltas_is_assembled_once(self):
        # DeepSeek V4.1 Flash served by Mistral: id + name first, then the
        # arguments in pieces with index 0 and no id
        chunks = [
            _delta(
                [
                    {
                        "id": "chatcmpl-tool-1",
                        "type": "function",
                        "function": {"name": NAME, "arguments": ""},
                        "index": 0,
                    }
                ]
            ),
            _delta(
                [
                    {
                        "function": {"name": "", "arguments": '{"rag_query": "Port'},
                        "index": 0,
                    }
                ]
            ),
            _delta(
                [{"function": {"name": "", "arguments": ' Velan buses"}'}, "index": 0}]
            ),
        ]
        merged = _merge(chunks)
        self.assertEqual(len(merged.tool_calls), 1)
        self.assertEqual(merged.tool_calls[0]["name"], NAME)
        self.assertEqual(
            merged.tool_calls[0]["args"], {"rag_query": "Port Velan buses"}
        )
        self.assertEqual(merged.tool_calls[0]["id"], "chatcmpl-tool-1")
        self.assertEqual(merged.invalid_tool_calls, [])

    def test_mistral_single_delta_tool_call_is_unchanged(self):
        chunks = [
            _delta(
                [
                    {
                        "id": "pqpbrSPZk",
                        "type": "function",
                        "function": {
                            "name": NAME,
                            "arguments": '{"rag_query": "buses"}',
                        },
                        "index": 0,
                    }
                ]
            )
        ]
        merged = _merge(chunks)
        self.assertEqual(
            merged.tool_calls,
            [
                {
                    "name": NAME,
                    "args": {"rag_query": "buses"},
                    "id": "pqpbrSPZk",
                    "type": "tool_call",
                }
            ],
        )

    def test_text_chunks_are_unchanged(self):
        msg, _, _ = cm._convert_chunk_to_message_chunk(
            {"choices": [{"delta": {"role": "assistant", "content": "Hello"}}]},
            AIMessageChunk,
            0,
            "",
            None,
        )
        self.assertEqual(msg.content, "Hello")
        self.assertEqual(msg.tool_call_chunks, [])


if __name__ == "__main__":
    unittest.main()
