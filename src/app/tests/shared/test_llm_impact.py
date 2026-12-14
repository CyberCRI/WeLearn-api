import asyncio
import json
import time
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import httpx
from ecologits.estimations import text_impacts
from langchain.agents import create_agent
from langchain_core.runnables import RunnableConfig
from langchain_core.tracers.langchain import LangChainTracer
from langgraph.checkpoint.memory import InMemorySaver
from langsmith.utils import get_env_var
from pydantic import BaseModel, SecretStr

from src.app.chat.services.abst_chat import AbstractChat
from src.app.shared.domain.impact_attribution import ImpactAttribution
from src.app.shared.infra.llm_impact import ImpactTrackedChatMistralAI
from src.app.tutor.services import llm as tutor_llm


def _transport(request):
    body = json.loads(request.content)
    if body.get("stream"):
        chunks = [
            {
                "model": "mistral-small-latest",
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": "hello"}}
                ],
            },
            {
                "model": "mistral-small-latest",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 3,
                    "total_tokens": 13,
                },
            },
        ]
        events = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        return httpx.Response(
            200,
            text=events + "data: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )
    return httpx.Response(
        200,
        json={
            "model": "mistral-small-latest",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "hello"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
        },
    )


class ImpactTrackedModelTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        transport = httpx.MockTransport(_transport)
        self.client = httpx.Client(
            base_url="https://example.invalid", transport=transport
        )
        self.async_client = httpx.AsyncClient(
            base_url="https://example.invalid", transport=transport
        )
        self.model = ImpactTrackedChatMistralAI(
            model_name="mistral-small-latest",
            api_key=SecretStr("test-key"),
            client=self.client,
            async_client=self.async_client,
        )
        self.tracer = LangChainTracer(client=Mock())
        self.config: RunnableConfig = {
            "callbacks": [self.tracer],
            "metadata": {"existing": "kept"},
        }
        self.start_patch = patch.object(LangChainTracer, "_persist_run_single")
        self.end_patch = patch.object(LangChainTracer, "_update_run_single")
        self.start_patch.start()
        self.end = self.end_patch.start()

    async def asyncTearDown(self):
        await self.async_client.aclose()
        self.client.close()
        self.end_patch.stop()
        self.start_patch.stop()

    def assert_estimate(self):
        run = self.end.call_args.args[0]
        self.assertEqual(run.metadata["existing"], "kept")
        impacts = run.metadata["ecologits"]
        self.assertGreater(impacts["energy"]["value"], 0)
        self.assertEqual(impacts["energy"]["unit"], "kWh")
        self.assertEqual(impacts["gwp"]["unit"], "kgCO2eq")

    def completed_model_updates(self):
        updates = [
            call.kwargs
            for call in self.tracer.client.update_run.call_args_list
            if call.kwargs["run_type"] == "llm"
        ]
        self.assertTrue(updates)
        self.assertEqual(len({update["run_id"] for update in updates}), len(updates))
        for update in updates:
            self.assertIsNotNone(update["end_time"])
            self.assertIsNone(update["error"])
            impacts = update["extra"]["metadata"]["ecologits"]
            self.assertGreater(impacts["energy"]["value"], 0)
            self.assertEqual(impacts["energy"]["unit"], "kWh")
            self.assertEqual(impacts["gwp"]["unit"], "kgCO2eq")
            self.assertNotIn("ecologits", update["outputs"])
        return updates

    def test_invoke_records_impact_on_model_run(self):
        response = self.model.invoke("hello", config=self.config)
        self.assertEqual(response.content, "hello")
        self.assert_estimate()

    async def test_chat_attribution_and_estimate_on_model_run(self):
        self.start_patch.stop()
        self.end_patch.stop()
        chat = AbstractChat()
        chat.agent_executor = create_agent(
            model=self.model, tools=[], checkpointer=InMemorySaver()
        ).with_config(callbacks=[self.tracer])
        owner = uuid4()
        thread_id = uuid4()
        for streamed in (False, True):
            for kind in ("account", "guest", "unattributed"):
                with self.subTest(streamed=streamed, kind=kind):
                    self.tracer.client.reset_mock()
                    attribution = ImpactAttribution(
                        principal_kind=kind,
                        welearn_user_id=uuid4() if kind != "unattributed" else None,
                    )
                    result = await chat.agent_message(
                        query="hello",
                        thread_id=thread_id,
                        streamed_ans=streamed,
                        owner_user_id=owner,
                        impact_attribution=attribution,
                        trace_context={
                            "existing": "kept",
                            "owner_user_id": "stale-owner",
                            "welearn_user_id": "stale-user",
                            "principal_kind": "account",
                        },
                    )
                    if streamed:
                        chunks = [chunk async for chunk in result]
                        self.assertEqual(
                            "".join(chunk.get("content", "") for chunk in chunks),
                            "hello",
                        )
                    else:
                        self.assertEqual(result["messages"][-1].content, "hello")

                    updates = self.completed_model_updates()
                    self.assertEqual(len(updates), 1)
                    metadata = updates[0]["extra"]["metadata"]
                    self.assertEqual(metadata["owner_user_id"], str(owner))
                    self.assertEqual(metadata["existing"], "kept")
                    self.assertEqual(metadata["principal_kind"], kind)
                    if attribution.welearn_user_id is None:
                        self.assertNotIn("welearn_user_id", metadata)
                    else:
                        self.assertEqual(
                            metadata["welearn_user_id"],
                            str(attribution.welearn_user_id),
                        )

    async def test_concurrent_chat_streams_keep_their_own_attribution(self):
        self.start_patch.stop()
        self.end_patch.stop()
        chat = AbstractChat()
        chat.agent_executor = create_agent(model=self.model, tools=[]).with_config(
            callbacks=[self.tracer]
        )
        users = [uuid4(), uuid4()]

        async def consume(user_id):
            stream = await chat.agent_message(
                query=f"hello {user_id}",
                streamed_ans=True,
                owner_user_id=user_id,
                impact_attribution=ImpactAttribution(
                    principal_kind="account", welearn_user_id=user_id
                ),
            )
            return [chunk async for chunk in stream]

        await asyncio.gather(*(consume(user_id) for user_id in users))

        runs = self.completed_model_updates()
        self.assertEqual(len(runs), 2)
        self.assertEqual(
            {run["extra"]["metadata"]["welearn_user_id"] for run in runs},
            {str(user_id) for user_id in users},
        )
        starts = {
            call.kwargs["id"]: call.kwargs
            for call in self.tracer.client.create_run.call_args_list
            if call.kwargs["run_type"] == "llm"
        }
        for run in runs:
            metadata = run["extra"]["metadata"]
            self.assertEqual(metadata["welearn_user_id"], metadata["owner_user_id"])
            self.assertIn(
                metadata["welearn_user_id"],
                json.dumps(starts[run["run_id"]]["inputs"]),
            )

    async def test_async_invoke_records_impact_on_model_run(self):
        response = await self.model.ainvoke("hello", config=self.config)
        self.assertEqual(response.content, "hello")
        self.assert_estimate()

    def test_stream_records_impact_without_changing_chunks(self):
        chunks = list(self.model.stream("hello", config=self.config))
        self.assertEqual("".join(chunk.text for chunk in chunks), "hello")
        self.assert_estimate()

    @patch(
        "src.app.shared.infra.llm_impact.text_impacts",
        wraps=text_impacts,
    )
    def test_stream_latency_excludes_consumer_delay_after_final_chunk(self, estimator):
        for chunk in self.model.stream("hello", config=self.config):
            if chunk.response_metadata.get("finish_reason") is not None:
                time.sleep(0.2)

        self.assertLess(estimator.call_args.kwargs["request_latency"], 0.1)

    async def test_async_stream_records_impact_without_changing_chunks(self):
        chunks = [
            chunk async for chunk in self.model.astream("hello", config=self.config)
        ]
        self.assertEqual("".join(chunk.text for chunk in chunks), "hello")
        self.assert_estimate()

    @patch(
        "src.app.shared.infra.llm_impact.text_impacts",
        wraps=text_impacts,
    )
    async def test_async_stream_latency_excludes_consumer_delay_after_final_chunk(
        self, estimator
    ):
        async for chunk in self.model.astream("hello", config=self.config):
            if chunk.response_metadata.get("finish_reason") is not None:
                await asyncio.sleep(0.2)

        self.assertLess(estimator.call_args.kwargs["request_latency"], 0.1)

    async def test_event_stream_records_model_run(self):
        events = [
            event
            async for event in self.model.astream_events(
                "hello", config=self.config, version="v2"
            )
        ]
        self.assertTrue(
            any(event["event"] == "on_chat_model_stream" for event in events)
        )
        runs = [call.args[0] for call in self.end.call_args_list]
        model_run = next(run for run in runs if run.run_type == "llm")
        self.assertIn("energy", model_run.metadata["ecologits"])

    async def test_streaming_agent_records_model_run(self):
        agent = create_agent(model=self.model, tools=[])
        chunks = [
            chunk
            async for chunk in agent.astream(
                {"messages": [{"role": "user", "content": "hello"}]},
                config=self.config,
                stream_mode="messages",
            )
        ]
        self.assertTrue(chunks)
        runs = [call.args[0] for call in self.end.call_args_list]
        model_run = next(run for run in runs if run.run_type == "llm")
        self.assertIn("energy", model_run.metadata["ecologits"])

    @patch("src.app.shared.infra.llm_impact.text_impacts")
    async def test_disabled_tracing_does_not_estimate(self, estimator):
        attribution = ImpactAttribution(
            principal_kind="account", welearn_user_id=uuid4()
        )
        chat = AbstractChat()
        chat.agent_executor = create_agent(model=self.model, tools=[])
        for streamed in (False, True):
            with self.subTest(streamed=streamed):
                result = await chat.agent_message(
                    query="hello",
                    streamed_ans=streamed,
                    impact_attribution=attribution,
                )
                if streamed:
                    chunks = [chunk async for chunk in result]
                    self.assertEqual(
                        "".join(chunk.get("content", "") for chunk in chunks), "hello"
                    )
                else:
                    self.assertEqual(result["messages"][-1].content, "hello")
        estimator.assert_not_called()
        self.end.assert_not_called()

    @patch.dict(
        "os.environ", {"LANGSMITH_TRACING": "true", "LANGSMITH_TRACING_V2": "true"}
    )
    @patch("langchain_core.tracers.langchain.get_client", return_value=Mock())
    async def test_automatically_configured_langsmith_tracer(self, _client):
        getattr(get_env_var, "cache_clear")()
        try:
            response = await self.model.ainvoke("hello")
            self.assertEqual(response.content, "hello")
            chunks = [chunk async for chunk in self.model.astream("hello")]
            self.assertEqual("".join(chunk.text for chunk in chunks), "hello")
            runs = [call.args[0] for call in self.end.call_args_list]
            self.assertEqual(len(runs), 2)
            self.assertTrue(all("energy" in run.metadata["ecologits"] for run in runs))
        finally:
            getattr(get_env_var, "cache_clear")()

    async def test_concurrent_streams_keep_estimates_on_their_own_runs(self):
        async def consume():
            return [chunk async for chunk in self.model.astream("hello", self.config)]

        await asyncio.gather(consume(), consume())
        runs = [call.args[0] for call in self.end.call_args_list]
        self.assertEqual(len(runs), 2)
        self.assertNotEqual(runs[0].id, runs[1].id)
        self.assertTrue(all("energy" in run.metadata["ecologits"] for run in runs))

    async def test_concurrent_tutor_retries_keep_attribution_on_every_completed_model_run(
        self,
    ):
        class Answer(BaseModel):
            answer: str

        attributions = {
            f"request-{kind}": ImpactAttribution(
                principal_kind=kind,
                welearn_user_id=uuid4() if kind != "unattributed" else None,
            )
            for kind in ("account", "guest", "unattributed")
        }
        attempts = dict.fromkeys(attributions, 0)
        all_started = asyncio.Event()

        async def tool_response(request):
            body = json.loads(request.content)
            marker = next(
                marker
                for marker in attributions
                if marker in body["messages"][-1]["content"]
            )
            attempts[marker] += 1
            if all(attempts.values()):
                all_started.set()
            await asyncio.wait_for(all_started.wait(), timeout=5)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "123456789",
                                        "type": "function",
                                        "function": {
                                            "name": "Answer",
                                            "arguments": json.dumps(
                                                {
                                                    "answer": (
                                                        marker
                                                        if attempts[marker] > 1
                                                        else None
                                                    )
                                                }
                                            ),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 3,
                        "total_tokens": 13,
                    },
                },
            )

        await self.async_client.aclose()
        self.async_client = httpx.AsyncClient(
            base_url="https://example.invalid",
            transport=httpx.MockTransport(tool_response),
        )
        self.model.async_client = self.async_client
        self.start_patch.stop()
        self.end_patch.stop()
        self.model.callbacks = [self.tracer]
        self.model.metadata = {"existing": "kept"}
        with patch.object(tutor_llm.tutor, "chat_model", self.model):
            responses = await asyncio.gather(
                *(
                    tutor_llm.structured_call(
                        "selection",
                        "en",
                        Answer,
                        {"resource": marker},
                        {"count": 1},
                        impact_attribution=attribution,
                    )
                    for marker, attribution in attributions.items()
                )
            )
        self.assertEqual(
            [response.answer for response in responses], list(attributions)
        )
        self.assertEqual(attempts, dict.fromkeys(attributions, 2))
        updates = self.completed_model_updates()
        self.assertEqual(len(updates), 6)
        starts = {
            call.kwargs["id"]: call.kwargs
            for call in self.tracer.client.create_run.call_args_list
            if call.kwargs["run_type"] == "llm"
        }
        for update in updates:
            inputs = json.dumps(starts[update["run_id"]]["inputs"])
            marker = next(marker for marker in attributions if marker in inputs)
            attribution = attributions[marker]
            metadata = update["extra"]["metadata"]
            self.assertEqual(metadata["existing"], "kept")
            self.assertEqual(metadata["principal_kind"], attribution.principal_kind)
            if attribution.welearn_user_id is None:
                self.assertNotIn("welearn_user_id", metadata)
            else:
                self.assertEqual(
                    metadata["welearn_user_id"], str(attribution.welearn_user_id)
                )
            self.assertEqual(metadata["prompt"], "selection")
            self.assertEqual(metadata["lang"], "en")
            self.assertEqual(metadata["schema"], "Answer")
            self.assertEqual(
                metadata["prompt_version"], tutor_llm.prompt_version("selection")
            )
        self.assertEqual(self.model.metadata, {"existing": "kept"})

    async def test_unknown_model_records_error_without_failing_call(self):
        attribution = ImpactAttribution(principal_kind="guest", welearn_user_id=uuid4())
        self.config["metadata"].update(attribution.trace_metadata())

        def unknown_model(request):
            response = _transport(request)
            body = json.loads(response.content)
            body["model"] = "not-a-registered-model"
            return httpx.Response(200, json=body)

        await self.async_client.aclose()
        self.async_client = httpx.AsyncClient(
            base_url="https://example.invalid",
            transport=httpx.MockTransport(unknown_model),
        )
        self.model.async_client = self.async_client
        response = await self.model.ainvoke("hello", config=self.config)
        self.assertEqual(response.content, "hello")
        run = self.end.call_args.args[0]
        self.assertEqual(
            run.metadata["ecologits"]["errors"][0]["code"], "model-not-registered"
        )
        self.assertEqual(
            run.metadata["welearn_user_id"], str(attribution.welearn_user_id)
        )
        self.assertEqual(run.metadata["principal_kind"], "guest")

    async def test_estimate_uses_returned_model_instead_of_requested_alias(self):
        self.model.model = "not-a-registered-alias"
        response = await self.model.ainvoke("hello", config=self.config)
        self.assertEqual(response.content, "hello")
        self.assert_estimate()

    async def test_missing_usage_is_reported_without_failing_call(self):
        self.config["metadata"].update(
            ImpactAttribution(principal_kind="unattributed").trace_metadata()
        )

        def no_usage(_request):
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "hello"}}]
                },
            )

        await self.async_client.aclose()
        self.async_client = httpx.AsyncClient(
            base_url="https://example.invalid", transport=httpx.MockTransport(no_usage)
        )
        self.model.async_client = self.async_client
        response = await self.model.ainvoke("hello", config=self.config)
        self.assertEqual(response.content, "hello")
        run = self.end.call_args.args[0]
        self.assertEqual(run.metadata["ecologits"]["error"], "missing_token_usage")
        self.assertEqual(run.metadata["principal_kind"], "unattributed")
        self.assertNotIn("welearn_user_id", run.metadata)
