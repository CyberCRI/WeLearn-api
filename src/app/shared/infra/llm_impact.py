"""Attach EcoLogits estimates to LangSmith's individual Mistral runs."""

import time
from collections.abc import AsyncGenerator, AsyncIterator, Generator, Iterator
from contextvars import ContextVar
from typing import Any, cast
from uuid import UUID, uuid4

from ecologits.estimations import text_impacts
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManager,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import ensure_config
from langchain_core.tracers.langchain import LangChainTracer
from langchain_mistralai import ChatMistralAI

from src.app.shared.utils.logger import logger as utils_logger

logger = utils_logger(__name__)

RunManager = CallbackManagerForLLMRun | AsyncCallbackManagerForLLMRun
# LangChain does not pass its run manager to the streaming implementation.
_stream_run: ContextVar[tuple[list[LangChainTracer], UUID] | None] = ContextVar(
    "ecologits_stream_run", default=None
)
_response_model: ContextVar[str | None] = ContextVar(
    "ecologits_response_model", default=None
)


def _record_impact(
    run_manager: RunManager | None,
    model: str,
    usage: dict[str, int] | None,
    latency: float,
) -> None:
    if run_manager is not None:
        tracers = [h for h in run_manager.handlers if isinstance(h, LangChainTracer)]
        run_id = run_manager.run_id
    elif context := _stream_run.get():
        tracers, run_id = context
    else:
        return
    runs = [run for tracer in tracers if (run := tracer.run_map.get(str(run_id)))]
    if not runs:
        return

    if usage is None or "input_tokens" not in usage or "output_tokens" not in usage:
        logger.warning("ecologits_missing_usage model=%s", model)
        payload: dict[str, Any] = {"error": "missing_token_usage"}
    else:
        try:
            impacts = text_impacts(
                model_name=f"mistralai/{model}",
                provider="mistralai",
                input_tokens=usage["input_tokens"],
                output_tokens=usage["output_tokens"],
                request_latency=latency,
            )
        except ValueError as exc:
            logger.warning("ecologits_invalid_input model=%s error=%s", model, exc)
            payload = {"error": "invalid_input"}
        else:
            payload = impacts.model_dump(mode="json", exclude_none=True)
            for warning in impacts.warnings or []:
                logger.warning(
                    "ecologits_warning model=%s code=%s", model, warning.code
                )
            for error in impacts.errors or []:
                logger.warning("ecologits_error model=%s code=%s", model, error.code)

    for run in runs:
        run.extra["metadata"] = {**run.metadata, "ecologits": payload}


def _usage(message: BaseMessage) -> dict[str, int] | None:
    if not isinstance(message, AIMessage) or message.usage_metadata is None:
        return None
    return {
        "input_tokens": message.usage_metadata["input_tokens"],
        "output_tokens": message.usage_metadata["output_tokens"],
    }


class ImpactTrackedChatMistralAI(ChatMistralAI):
    """Estimate impacts before LangChain closes each model trace."""

    def _create_chat_result(self, response: dict) -> ChatResult:
        model = response.get("model")
        if isinstance(model, str):
            _response_model.set(model)
        return super()._create_chat_result(response)

    def _stream_config(
        self, config: RunnableConfig | None
    ) -> tuple[RunnableConfig, tuple[list[LangChainTracer], UUID]]:
        config = ensure_config(config)
        callbacks = CallbackManager.configure(
            config.get("callbacks"), self.callbacks, self.verbose
        )
        run_id = config.get("run_id") or uuid4()
        config["run_id"] = run_id
        config["callbacks"] = callbacks
        return config, (
            [h for h in callbacks.handlers if isinstance(h, LangChainTracer)],
            run_id,
        )

    def stream(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> Iterator[AIMessageChunk]:
        config, context = self._stream_config(config)
        iterator = cast(
            Generator[AIMessageChunk, None, None],
            super().stream(input, config=config, stop=stop, **kwargs),
        )
        try:
            while True:
                token = _stream_run.set(context)
                try:
                    chunk = next(iterator)
                except StopIteration:
                    return
                finally:
                    _stream_run.reset(token)
                yield chunk
        finally:
            iterator.close()

    async def astream(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[AIMessageChunk]:
        config, context = self._stream_config(config)
        iterator = cast(
            AsyncGenerator[AIMessageChunk, None],
            super().astream(input, config=config, stop=stop, **kwargs),
        )
        try:
            while True:
                token = _stream_run.set(context)
                try:
                    chunk = await anext(iterator)
                except StopAsyncIteration:
                    return
                finally:
                    _stream_run.reset(token)
                yield chunk
        finally:
            await iterator.aclose()

    def _generate_with_cache(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        context = (
            (
                [h for h in run_manager.handlers if isinstance(h, LangChainTracer)],
                run_manager.run_id,
            )
            if run_manager
            else None
        )
        token = _stream_run.set(context)
        try:
            return super()._generate_with_cache(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )
        finally:
            _stream_run.reset(token)

    async def _agenerate_with_cache(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        context = (
            (
                [h for h in run_manager.handlers if isinstance(h, LangChainTracer)],
                run_manager.run_id,
            )
            if run_manager
            else None
        )
        token = _stream_run.set(context)
        try:
            return await super()._agenerate_with_cache(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )
        finally:
            _stream_run.reset(token)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        stream: bool | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        started = time.perf_counter()
        token = _response_model.set(None)
        try:
            result = super()._generate(
                messages, stop=stop, run_manager=run_manager, stream=stream, **kwargs
            )
            model = _response_model.get() or self.model
        finally:
            _response_model.reset(token)
        usage = _usage(result.generations[0].message) if result.generations else None
        _record_impact(run_manager, model, usage, time.perf_counter() - started)
        return result

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        stream: bool | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        started = time.perf_counter()
        token = _response_model.set(None)
        try:
            result = await super()._agenerate(
                messages, stop=stop, run_manager=run_manager, stream=stream, **kwargs
            )
            model = _response_model.get() or self.model
        finally:
            _response_model.reset(token)
        usage = _usage(result.generations[0].message) if result.generations else None
        _record_impact(run_manager, model, usage, time.perf_counter() - started)
        return result

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        started = time.perf_counter()
        completed: float | None = None
        usage: dict[str, int] | None = None
        model = self.model
        for chunk in super()._stream(
            messages, stop=stop, run_manager=run_manager, **kwargs
        ):
            chunk_usage = _usage(chunk.message)
            if chunk_usage is not None:
                if usage is None:
                    usage = chunk_usage
                else:
                    usage = {key: usage[key] + chunk_usage[key] for key in usage}
            model = chunk.message.response_metadata.get("model_name", model)
            if chunk.message.response_metadata.get("finish_reason") is not None:
                completed = time.perf_counter()
            yield chunk
        latency = (
            completed if completed is not None else time.perf_counter()
        ) - started
        _record_impact(run_manager, model, usage, latency)

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        started = time.perf_counter()
        completed: float | None = None
        usage: dict[str, int] | None = None
        model = self.model
        async for chunk in super()._astream(
            messages, stop=stop, run_manager=run_manager, **kwargs
        ):
            chunk_usage = _usage(chunk.message)
            if chunk_usage is not None:
                if usage is None:
                    usage = chunk_usage
                else:
                    usage = {key: usage[key] + chunk_usage[key] for key in usage}
            model = chunk.message.response_metadata.get("model_name", model)
            if chunk.message.response_metadata.get("finish_reason") is not None:
                completed = time.perf_counter()
            yield chunk
        latency = (
            completed if completed is not None else time.perf_counter()
        ) - started
        _record_impact(run_manager, model, usage, latency)
