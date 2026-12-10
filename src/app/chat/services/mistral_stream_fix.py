"""Compatibility fix for streamed tool calls split over several deltas (DeepSeek V4.1 Flash served by Mistral).

langchain-mistralai 1.1.6 (`_convert_chunk_to_message_chunk`) tests `not raw_tool_call.get("index")`, which is true
for index 0, so every continuation delta of a tool call (index 0, no id) gets a fresh random id. LangChain then cannot
merge the deltas: the call splits into one call with a name but empty arguments and one with arguments but no name,
both fail, and the agent loops. Mistral's own models send the whole call in one delta, so they are unaffected.

This keeps the id the API actually sent (None on continuation deltas), so the deltas merge by index as intended.
Nothing else changes. Imported once by abst_chat.py.
"""

import langchain_mistralai.chat_models as _cm
from langchain_core.messages import AIMessageChunk

_original = _cm._convert_chunk_to_message_chunk


def _convert_keeping_api_ids(chunk, *args, **kwargs):
    message, index, index_type = _original(chunk, *args, **kwargs)
    raw = (((chunk.get("choices") or [{}])[0]).get("delta") or {}).get("tool_calls")
    if (
        raw
        and isinstance(message, AIMessageChunk)
        and len(message.tool_call_chunks) == len(raw)
    ):
        fixed = [
            dict(tc, id=r.get("id")) for tc, r in zip(message.tool_call_chunks, raw)
        ]
        if fixed != list(message.tool_call_chunks):
            message = AIMessageChunk(
                content=message.content,
                additional_kwargs=message.additional_kwargs,
                response_metadata=message.response_metadata,
                usage_metadata=message.usage_metadata,
                tool_call_chunks=fixed,
                id=message.id,
            )
    return message, index, index_type


if not getattr(_cm._convert_chunk_to_message_chunk, "_welearn_fixed", False):
    _convert_keeping_api_ids._welearn_fixed = True
    _cm._convert_chunk_to_message_chunk = _convert_keeping_api_ids
