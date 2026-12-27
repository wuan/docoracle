"""Tests for StructuredLLMClient, native structured output, and the Q&A engine.

The structured-answer path is provider-native (pydantic-ai ``Agent`` with
``output_type``), so these tests stub the ``Agent`` rather than a text response
parser.
"""

import asyncio
from decimal import Decimal
from json import dumps
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import requests
from pydantic import BaseModel, Field
from pydantic_ai.usage import RequestUsage

from docoracle.api.structured_llm_client import StructuredLLMClient, _event_to_text
from docoracle.core.config import resolve_api_key
from docoracle.core.llm_outputs import AnswerResponse
from docoracle.core.usage import UsageCollector

# =============================================================================
# FIXTURES / HELPERS
# =============================================================================


@pytest.fixture
def mock_config():
    from docoracle.core.config import Config

    return Config(
        generation={"model": "mistral-small-latest", "temperature": 0.3},
        embedding={"api_key": None},
        llm={"api_url": "https://api.example.com", "timeout": 120, "api_key": None},
        retrieval={"top_k": 5},
    )


def _make_client(config):
    """Construct a client without running ``__init__`` (skips env/config resolution)."""
    client = StructuredLLMClient.__new__(StructuredLLMClient)
    client.config = config
    client.api_key = "test-key"
    client.chat_api_key = "test-key"
    client.api_url = config.llm.api_url
    client.timeout = config.llm.timeout
    client.embedding_model = config.embedding.model
    client.rate_limit_delay = config.embedding.rate_limit_delay
    client._cached_model_key = None
    client._cached_model = None
    client._cached_agent_key = None
    client._cached_agent = None
    return client


class FakeStream:
    """Sync context manager that yields events, mimicking ``model_request_stream_sync``."""

    def __init__(self, events, usage=None):
        self._events = events
        self.usage = usage

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __iter__(self):
        return iter(self._events)


class FakeAsyncStream:
    """Async context manager that yields events, mimicking ``model_request_stream``."""

    def __init__(self, events, usage=None):
        self._events = events
        self.usage = usage

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def _aiter(self):
        for event in self._events:
            yield event

    def __aiter__(self):
        return self._aiter()


class FakeHTTPResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class CustomResponse(BaseModel):
    summary: str = Field(..., description="Concise summary")
    tags: list[str] = Field(default_factory=list)


class FakeAgent:
    """Stand-in for pydantic-ai's ``Agent`` recording construction and run args."""

    last_init: dict = {}
    last_run: dict = {}
    output: BaseModel | None = None
    usage: object | None = None
    error: Exception | None = None

    def __init__(self, **kwargs) -> None:
        FakeAgent.last_init = kwargs

    def run_sync(self, prompt: str, model_settings=None):
        FakeAgent.last_run = {"prompt": prompt, "model_settings": model_settings}
        if FakeAgent.error is not None:
            raise FakeAgent.error
        return SimpleNamespace(output=FakeAgent.output, usage=FakeAgent.usage)

    async def run(self, prompt: str, model_settings=None):
        return self.run_sync(prompt, model_settings)


# =============================================================================
# CONFIG / API-KEY TESTS
# =============================================================================


class TestAPIKeyResolution:
    """Direct tests of the shared ``resolve_api_key`` helper."""

    @patch.dict("os.environ", {"LLM_API_KEY": "env-key"}, clear=True)
    def test_llm_api_key_env(self, mock_config):
        assert resolve_api_key(mock_config) == "env-key"

    @patch.dict("os.environ", {"MISTRAL_API_KEY": "mistral-key"}, clear=True)
    def test_mistral_api_key_env_fallback(self, mock_config):
        assert resolve_api_key(mock_config) == "mistral-key"

    @patch.dict("os.environ", {"SOME_API_KEY": "from-env-var"}, clear=True)
    def test_config_env_var_syntax(self, mock_config):
        mock_config.embedding.api_key = "${SOME_API_KEY}"
        assert resolve_api_key(mock_config) == "from-env-var"

    def test_config_literal_api_key(self, mock_config):
        mock_config.embedding.api_key = "literal-key"
        assert resolve_api_key(mock_config) == "literal-key"

    @patch.dict("os.environ", {}, clear=True)
    def test_raises_when_missing(self, mock_config):
        with pytest.raises(ValueError, match="API key not found"):
            resolve_api_key(mock_config)

    @patch.dict("os.environ", {"LLM_API_KEY": "from-llm-env"}, clear=True)
    def test_llm_config_env_var_syntax(self, mock_config):
        mock_config.embedding.api_key = None
        mock_config.llm.api_key = "${LLM_API_KEY}"
        assert resolve_api_key(mock_config) == "from-llm-env"

    def test_llm_config_literal_api_key(self, mock_config):
        mock_config.embedding.api_key = None
        mock_config.llm.api_key = "llm-literal-key"
        assert resolve_api_key(mock_config) == "llm-literal-key"


class TestStructuredLLMClientConfig:
    def test_uses_config_model(self, mock_config):
        client = _make_client(mock_config)
        assert client.config.generation.model == "mistral-small-latest"

    def test_uses_config_temperature(self, mock_config):
        client = _make_client(mock_config)
        assert client.config.generation.temperature == 0.3

    def test_empty_model_settings(self, mock_config):
        client = _make_client(mock_config)
        assert client._model_settings(temperature=None, max_tokens=None) == {}

    def test_model_settings_includes_overrides(self, mock_config):
        client = _make_client(mock_config)
        assert client._model_settings(temperature=0.7, max_tokens=200) == {
            "temperature": 0.7,
            "max_tokens": 200,
        }


# =============================================================================
# NATIVE STRUCTURED OUTPUT
# =============================================================================


class TestNativeStructuredOutput:
    def test_ask_returns_validated_output(self, mock_config, monkeypatch):
        client = _make_client(mock_config)
        expected = AnswerResponse(answer="yes", confidence=0.9, citations=["a"])
        monkeypatch.setattr(FakeAgent, "output", expected)
        with patch("docoracle.api.structured_llm_client.Agent", FakeAgent):
            result = client.ask("Q?", "ctx")

        assert result is expected

    def test_ask_uses_requested_output_model(self, mock_config, monkeypatch):
        client = _make_client(mock_config)
        expected = CustomResponse(summary="short", tags=["x"])
        monkeypatch.setattr(FakeAgent, "output", expected)
        with patch("docoracle.api.structured_llm_client.Agent", FakeAgent):
            result = client.ask("Q?", "ctx", output_model=CustomResponse)

        assert result is expected
        # The provider is told the requested schema via ``output_type``.
        assert FakeAgent.last_init["output_type"] is CustomResponse

    def test_ask_uses_configured_system_prompt_by_default(self, mock_config, monkeypatch):
        client = _make_client(mock_config)
        monkeypatch.setattr(FakeAgent, "output", AnswerResponse(answer="x"))
        with patch("docoracle.api.structured_llm_client.Agent", FakeAgent):
            client.ask("Q?", "ctx")

        assert FakeAgent.last_init["instructions"] == mock_config.prompts.system

    def test_ask_system_override(self, mock_config, monkeypatch):
        client = _make_client(mock_config)
        monkeypatch.setattr(FakeAgent, "output", AnswerResponse(answer="x"))
        with patch("docoracle.api.structured_llm_client.Agent", FakeAgent):
            client.ask("Q?", "ctx", system="You are a pirate.")

        assert FakeAgent.last_init["instructions"] == "You are a pirate."

    def test_ask_prompt_includes_question_and_context(self, mock_config, monkeypatch):
        client = _make_client(mock_config)
        monkeypatch.setattr(FakeAgent, "output", AnswerResponse(answer="x"))
        with patch("docoracle.api.structured_llm_client.Agent", FakeAgent):
            client.ask("What is X?", "the context")

        prompt = FakeAgent.last_run["prompt"]
        assert "What is X?" in prompt
        assert "the context" in prompt

    def test_ask_forwards_temperature(self, mock_config, monkeypatch):
        client = _make_client(mock_config)
        monkeypatch.setattr(FakeAgent, "output", AnswerResponse(answer="x"))
        with patch("docoracle.api.structured_llm_client.Agent", FakeAgent):
            client.ask("Q?", "ctx")

        assert FakeAgent.last_run["model_settings"]["temperature"] == 0.3

    def test_ask_async_returns_output(self, mock_config, monkeypatch):
        client = _make_client(mock_config)
        expected = CustomResponse(summary="async ok")
        monkeypatch.setattr(FakeAgent, "output", expected)
        with patch("docoracle.api.structured_llm_client.Agent", FakeAgent):
            result = asyncio.run(client.ask_async("Q?", "ctx", output_model=CustomResponse))

        assert result is expected

    def test_non_conforming_output_raises(self, mock_config, monkeypatch):
        """No heuristic fallback: a model failure must propagate."""
        client = _make_client(mock_config)
        monkeypatch.setattr(FakeAgent, "error", RuntimeError("model did not conform to schema"))
        with (
            patch("docoracle.api.structured_llm_client.Agent", FakeAgent),
            pytest.raises(RuntimeError, match="did not conform"),
        ):
            client.ask("Q?", "ctx")


# =============================================================================
# STREAMING TESTS
# =============================================================================


class TestStreaming:
    def test_stream_ask_yields_text(self, mock_config):
        from pydantic_ai.messages import PartDeltaEvent, PartStartEvent, TextPart, TextPartDelta

        client = _make_client(mock_config)
        part = TextPart(content="Hello ")
        delta = TextPartDelta(
            content_delta="world",
            provider_name=None,
            provider_details=None,
            part_delta_kind="text",
        )
        events = [
            PartStartEvent(index=0, part=part, previous_part_kind=None, event_kind="part_start"),
            PartDeltaEvent(index=0, delta=delta, event_kind="part_delta"),
        ]
        with patch(
            "docoracle.api.structured_llm_client.model_request_stream_sync",
            return_value=FakeStream(events),
        ):
            chunks = list(client.stream_ask("Q", "ctx"))

        assert "".join(chunks) == "Hello world"

    def test_stream_ask_async_yields_text(self, mock_config):
        from pydantic_ai.messages import PartStartEvent, TextPart

        client = _make_client(mock_config)
        part = TextPart(content="async!")
        events = [
            PartStartEvent(index=0, part=part, previous_part_kind=None, event_kind="part_start"),
        ]
        with patch(
            "docoracle.api.structured_llm_client.model_request_stream",
            return_value=FakeAsyncStream(events),
        ):

            async def collect():
                chunks = []
                async for chunk in client.stream_ask_async("Q", "ctx"):
                    chunks.append(chunk)
                return chunks

            chunks = asyncio.run(collect())

        assert "".join(chunks) == "async!"


class TestClientUsageCollection:
    def test_ask_records_structured_usage(self, mock_config, monkeypatch):
        client = _make_client(mock_config)
        expected = AnswerResponse(answer="yes")
        monkeypatch.setattr(FakeAgent, "output", expected)
        monkeypatch.setattr(
            FakeAgent,
            "usage",
            RequestUsage(input_tokens=20, output_tokens=8, cost=Decimal("0.002")),
        )
        collector = UsageCollector()
        with patch("docoracle.api.structured_llm_client.Agent", FakeAgent):
            client.ask("Q?", "ctx", collector=collector)

        entry = collector.entries[0]
        assert entry.phase == "chat"
        assert entry.model == mock_config.generation.model
        assert entry.input_tokens == 20
        assert entry.output_tokens == 8
        assert entry.requests_count == 1
        assert entry.cost_usd == Decimal("0.002")

    def test_ask_async_records_usage(self, mock_config, monkeypatch):
        client = _make_client(mock_config)
        monkeypatch.setattr(FakeAgent, "output", AnswerResponse(answer="async"))
        monkeypatch.setattr(
            FakeAgent,
            "usage",
            RequestUsage(input_tokens=5, output_tokens=2, cost=Decimal("0.001")),
        )
        collector = UsageCollector()
        with patch("docoracle.api.structured_llm_client.Agent", FakeAgent):
            asyncio.run(client.ask_async("Q?", "ctx", collector=collector))

        assert collector.summary.input_tokens == 5
        assert collector.summary.output_tokens == 2
        assert collector.entries[0].phase == "chat"

    def test_chat_records_usage(self, mock_config):
        from pydantic_ai.messages import TextPart

        client = _make_client(mock_config)
        collector = UsageCollector()
        response = SimpleNamespace(
            parts=[TextPart(content="hello")],
            usage=RequestUsage(input_tokens=7, output_tokens=3, cost=Decimal("0.003")),
        )
        with patch("docoracle.api.structured_llm_client.model_request_sync", return_value=response):
            assert client.chat([{"role": "user", "content": "hi"}], collector=collector) == "hello"

        entry = collector.entries[0]
        assert entry.phase == "chat"
        assert entry.input_tokens == 7
        assert entry.output_tokens == 3
        assert entry.cost_usd == Decimal("0.003")

    def test_chat_async_records_usage(self, mock_config):
        from pydantic_ai.messages import TextPart

        client = _make_client(mock_config)
        collector = UsageCollector()

        async def fake_model_request(**kwargs):
            return SimpleNamespace(
                parts=[TextPart(content="async hello")],
                usage=RequestUsage(input_tokens=4, output_tokens=1, cost=Decimal("0.001")),
            )

        with patch("docoracle.api.structured_llm_client.model_request", fake_model_request):
            text = asyncio.run(
                client.chat_async(
                    [{"role": "user", "content": "hi"}],
                    collector=collector,
                    phase="summarize",
                )
            )
        assert text == "async hello"
        assert collector.entries[0].phase == "summarize"
        assert collector.summary.input_tokens == 4

    def test_embed_records_present_usage(self, mock_config):
        mock_config.llm.api_url = "https://api.mistral.ai/v1"
        client = _make_client(mock_config)
        collector = UsageCollector()
        response = FakeHTTPResponse(
            {"data": [{"embedding": [0.1, 0.2]}], "usage": {"prompt_tokens": 7}}
        )
        with patch("docoracle.api.structured_llm_client.requests.post", return_value=response):
            vectors = client.embed(["hello"], collector=collector)

        assert vectors == [[0.1, 0.2]]
        entry = collector.entries[0]
        assert entry.phase == "embedding"
        assert entry.model == "mistral-embed"
        assert entry.embedding_tokens == 7
        assert entry.requests_count == 1
        assert isinstance(entry.cost_usd, Decimal)
        assert entry.cost_usd > 0

    def test_embed_records_absent_usage(self, mock_config):
        client = _make_client(mock_config)
        collector = UsageCollector()
        response = FakeHTTPResponse({"data": [{"embedding": [0.1]}, {"embedding": [0.2]}]})
        with patch("docoracle.api.structured_llm_client.requests.post", return_value=response):
            vectors = client.embed(["a", "b"], collector=collector)

        assert len(vectors) == 2
        entry = collector.entries[0]
        assert entry.phase == "embedding"
        assert entry.embedding_tokens == 0
        assert entry.cost_usd is None
        assert entry.requests_count == 1

    def test_embed_batch_records_usage(self, mock_config):
        client = _make_client(mock_config)
        collector = UsageCollector()
        response = FakeHTTPResponse(
            {
                "data": [{"embedding": [0.1]}, {"embedding": [0.2]}],
                "usage": {"prompt_tokens": 11},
            }
        )
        with patch("docoracle.api.structured_llm_client.requests.post", return_value=response):
            client.embed_batch(["a", "b"], batch_size=2, collector=collector)

        assert collector.entries[0].embedding_tokens == 11
        assert collector.summary.embedding_tokens == 11

    def test_stream_records_final_usage(self, mock_config):
        from pydantic_ai.messages import PartStartEvent, TextPart

        client = _make_client(mock_config)
        collector = UsageCollector()
        events = [
            PartStartEvent(index=0, part=TextPart(content="hi"), previous_part_kind=None),
        ]
        usage = RequestUsage(input_tokens=8, output_tokens=2, cost=Decimal("0.004"))
        with patch(
            "docoracle.api.structured_llm_client.model_request_stream_sync",
            return_value=FakeStream(events, usage=usage),
        ):
            chunks = list(client.stream_ask("Q", "ctx", collector=collector))

        assert "".join(chunks) == "hi"
        assert collector.entries[0].phase == "chat"
        assert collector.entries[0].input_tokens == 8
        assert collector.entries[0].output_tokens == 2
        assert collector.summary.cost_usd == Decimal("0.004")

    def test_stream_async_records_final_usage(self, mock_config):
        from pydantic_ai.messages import PartStartEvent, TextPart

        client = _make_client(mock_config)
        collector = UsageCollector()
        events = [
            PartStartEvent(index=0, part=TextPart(content="async"), previous_part_kind=None),
        ]
        usage = RequestUsage(input_tokens=6, output_tokens=1, cost=Decimal("0.002"))
        with patch(
            "docoracle.api.structured_llm_client.model_request_stream",
            return_value=FakeAsyncStream(events, usage=usage),
        ):

            async def collect():
                return [
                    chunk
                    async for chunk in client.stream_ask_async("Q", "ctx", collector=collector)
                ]

            chunks = asyncio.run(collect())

        assert "".join(chunks) == "async"
        assert collector.entries[0].input_tokens == 6
        assert collector.summary.cost_usd == Decimal("0.002")


class TestEventToText:
    def test_part_start_with_text(self):
        from pydantic_ai.messages import PartStartEvent, TextPart

        part = TextPart(content="hi")
        event = PartStartEvent(index=0, part=part, previous_part_kind=None, event_kind="part_start")
        assert _event_to_text(event) == "hi"

    def test_part_delta_with_text(self):
        from pydantic_ai.messages import PartDeltaEvent, TextPartDelta

        delta = TextPartDelta(
            content_delta="yo",
            provider_name=None,
            provider_details=None,
            part_delta_kind="text",
        )
        event = PartDeltaEvent(index=0, delta=delta, event_kind="part_delta")
        assert _event_to_text(event) == "yo"

    def test_returns_empty_for_unknown_event(self):
        assert _event_to_text(object()) == ""


# =============================================================================
# QA ENGINE INTEGRATION
# =============================================================================


class FakeEngineLLM:
    """LLM client double capturing the generation call and returning a response."""

    def __init__(self, response: AnswerResponse | None = None, error: Exception | None = None):
        self.response = response or AnswerResponse(answer="default")
        self.error = error
        self.system: str | None = None

    def embed(self, texts, model=None, collector=None):  # noqa: ANN001
        if collector is not None:
            collector.add_usage(
                phase="embedding",
                model=model or "mistral-embed",
                embedding_tokens=7,
                requests_count=1,
                cost_usd=Decimal("0.001"),
            )
        return [[0.0] * 4 for _ in texts]

    def ask(
        self,
        question,
        context,
        output_model=None,
        model=None,
        temperature=None,
        max_tokens=None,
        system=None,
        collector=None,
    ):  # noqa: ANN001
        self.system = system
        if self.error is not None:
            raise self.error
        if collector is not None:
            collector.add_usage(
                phase="chat",
                model=model,
                input_tokens=20,
                output_tokens=5,
                requests_count=1,
                cost_usd=Decimal("0.002"),
            )
        return self.response

    async def ask_async(
        self,
        question,
        context,
        output_model=None,
        model=None,
        temperature=None,
        max_tokens=None,
        system=None,
        collector=None,
    ):  # noqa: ANN001
        return self.ask(
            question, context, output_model, model, temperature, max_tokens, system, collector
        )


def _build_engine(llm_client):
    import uuid

    from docoracle.backends.engine import QAEngine
    from docoracle.core.bm25_index import BM25Index
    from docoracle.core.hybrid_searcher import HybridSearcher
    from docoracle.core.models import Chunk
    from docoracle.core.semantic_index import SemanticIndex

    chunk = Chunk(
        text="alpha bravo charlie",
        chunk_id=str(uuid.uuid4()),
        module="m",
        component="c",
        version="v",
        page_id="p",
    )
    searcher = HybridSearcher(semantic=SemanticIndex(), bm25=BM25Index())
    searcher.add_chunks([chunk], embeddings=[[0.0] * 4])
    return QAEngine(searcher, llm_client, config_path="/nonexistent.yaml")


class TestQAEngineStructuredOutput:
    def test_answer_response_citations_guidance_uses_compact_label_example(self):
        description = AnswerResponse.model_json_schema()["properties"]["citations"]["description"]

        assert "IT > Medien #fotografie" in description
        assert "module:pages:" not in description

    def test_surfaces_confidence_citations_and_reasoning(self):
        response = AnswerResponse(
            answer="yes",
            confidence=0.82,
            citations=["mod:page#sec"],
            reasoning="the docs say so",
        )
        engine = _build_engine(FakeEngineLLM(response))

        result = engine.ask_detailed("alpha", k=1, retrieval="bm25")

        assert result["answer"] == "yes"
        assert result["confidence"] == pytest.approx(0.82)
        assert result["citations"] == ["mod:page#sec"]
        assert result["reasoning"] == "the docs say so"
        assert result["retrieval_mode"] == "bm25"
        assert result["retrieved_count"] == 1

    def test_ask_async_surfaces_fields(self):
        response = AnswerResponse(answer="async", confidence=0.4)
        engine = _build_engine(FakeEngineLLM(response))

        result = asyncio.run(engine.ask_detailed_async("alpha", k=1, retrieval="bm25"))

        assert result["answer"] == "async"
        assert result["confidence"] == pytest.approx(0.4)

    def test_uses_configured_system_prompt(self):
        llm = FakeEngineLLM(AnswerResponse(answer="ok"))
        engine = _build_engine(llm)

        engine.ask_detailed("alpha", k=1, retrieval="bm25")

        assert llm.system == engine.config.prompts.system
        assert llm.system

    def test_non_conforming_output_raises(self):
        engine = _build_engine(FakeEngineLLM(error=RuntimeError("bad schema")))

        with pytest.raises(RuntimeError, match="bad schema"):
            engine.ask_detailed("alpha", k=1, retrieval="bm25")

    def test_hybrid_ask_usage_sums_embedding_and_answer(self):
        engine = _build_engine(FakeEngineLLM(AnswerResponse(answer="ok")))
        result = engine.ask_detailed("alpha", k=1, retrieval="hybrid")
        usage = result["usage"]
        assert usage["embedding_tokens"] == 7
        assert usage["input_tokens"] == 20
        assert usage["output_tokens"] == 5
        assert usage["requests_count"] == 2
        assert usage["cost_usd"] == pytest.approx(0.003)

    def test_semantic_ask_usage_sums_embedding_and_answer(self):
        engine = _build_engine(FakeEngineLLM(AnswerResponse(answer="ok")))
        result = engine.ask_detailed("alpha", k=1, retrieval="semantic")
        usage = result["usage"]
        assert usage["embedding_tokens"] == 7
        assert usage["input_tokens"] == 20
        assert usage["requests_count"] == 2

    def test_bm25_ask_has_no_embedding_usage(self):
        engine = _build_engine(FakeEngineLLM(AnswerResponse(answer="ok")))
        result = engine.ask_detailed("alpha", k=1, retrieval="bm25")
        usage = result["usage"]
        assert usage["embedding_tokens"] == 0
        assert usage["input_tokens"] == 20
        assert usage["requests_count"] == 1


class TestEngineRelatedChunksUsage:
    def test_hybrid_and_semantic_report_embedding_usage(self):
        llm = FakeEngineLLM(AnswerResponse(answer="ok"))
        engine = _build_engine(llm)
        for mode in ("hybrid", "semantic"):
            engine.default_mode = mode
            collector = UsageCollector()
            engine.get_related_chunks("alpha", k=1, collector=collector)
            assert collector.summary.embedding_tokens == 7
            assert collector.summary.requests_count == 1
            assert collector.entries[0].phase == "embedding"

    def test_bm25_reports_zero_usage(self):
        llm = FakeEngineLLM(AnswerResponse(answer="ok"))
        engine = _build_engine(llm)
        engine.default_mode = "bm25"
        collector = UsageCollector()
        engine.get_related_chunks("alpha", k=1, collector=collector)
        assert collector.summary.embedding_tokens == 0
        assert collector.summary.requests_count == 0
        assert collector.summary.cost_usd == Decimal(0)


# =============================================================================
# EMBEDDING REQUESTS
# =============================================================================


class _EmbeddingAPI:
    """Fake ``requests.post`` answering with the scripted statuses, then 200."""

    def __init__(self, *script, rejects: str | None = None, headers=None):
        self.script = list(script)
        self.rejects = rejects
        self.headers = headers or {}
        self.payloads: list[dict] = []

    def __call__(self, url, headers=None, json=None, timeout=None):
        self.payloads.append(json)
        outcome = self.script.pop(0) if self.script else 200
        if isinstance(outcome, Exception):
            raise outcome
        response = requests.Response()
        response.status_code = 422 if self.rejects in json else outcome
        response.headers.update(self.headers)
        texts = json.get("input", json.get("inputs"))
        count = len(texts) if isinstance(texts, list) else 1
        response._content = dumps({"data": [{"embedding": [1.0]}] * count}).encode()
        return response


@pytest.fixture
def embed_api(monkeypatch):
    def install(*script, **kwargs):
        api = _EmbeddingAPI(*script, **kwargs)
        api.sleeps = []
        monkeypatch.setattr("docoracle.api.structured_llm_client.requests.post", api)
        monkeypatch.setattr("docoracle.api.structured_llm_client.time.sleep", api.sleeps.append)
        return api

    return install


class TestEmbeddingRequests:
    def test_batch_uses_standard_input_field(self, mock_config, embed_api):
        api = embed_api()
        assert len(_make_client(mock_config).embed(["a", "b"])) == 2
        assert [set(p) for p in api.payloads] == [{"model", "input"}]

    def test_batch_falls_back_to_inputs_as_a_batch(self, mock_config, embed_api):
        api = embed_api(rejects="input")
        assert len(_make_client(mock_config).embed(["a", "b"])) == 2
        assert [p.get("inputs") for p in api.payloads] == [None, ["a", "b"]]

    @pytest.mark.parametrize("failure", [429, 503, requests.ConnectionError(), requests.Timeout()])
    def test_transient_failures_are_retried_with_backoff(self, mock_config, embed_api, failure):
        api = embed_api(failure, failure)
        assert len(_make_client(mock_config).embed(["a", "b"])) == 2
        assert api.sleeps == [1.0, 2.0]

    def test_retry_after_header_is_honored_and_capped(self, mock_config, embed_api):
        api = embed_api(429, headers={"Retry-After": "7"})
        _make_client(mock_config).embed(["a"])
        assert api.sleeps == [7.0]
        api = embed_api(429, headers={"Retry-After": "9999"})
        _make_client(mock_config).embed(["a"])
        assert api.sleeps == [60.0]

    def test_gives_up_after_limited_attempts(self, mock_config, embed_api):
        api = embed_api(*[429] * 10)
        client = _make_client(mock_config)
        with pytest.raises(requests.HTTPError):
            client.embed(["a", "b"])
        assert len(api.payloads) == 5

    def test_client_errors_are_not_retried(self, mock_config, embed_api):
        api = embed_api(401)
        client = _make_client(mock_config)
        with pytest.raises(requests.HTTPError):
            client.embed(["a", "b"])
        assert len(api.payloads) == 1


class TestChatSettings:
    def test_separate_chat_and_embedding_keys(self, tmp_path):
        config = tmp_path / "config.yaml"
        config.write_text("embedding:\n  api_key: embed-key\nllm:\n  api_key: chat-key\n")
        client = StructuredLLMClient(str(config))
        assert client._headers()["Authorization"] == "Bearer embed-key"
        assert client._resolve_model(None).client.api_key == "chat-key"

    def test_single_key_is_used_for_both(self, mock_config):
        mock_config.embedding.api_key = "only-key"
        assert resolve_api_key(mock_config, chat=True) == "only-key"
        assert resolve_api_key(mock_config) == "only-key"

    def test_configured_timeout_applies_to_chat_requests(self, mock_config):
        mock_config.llm.timeout = 7
        assert _make_client(mock_config)._resolve_model(None).settings == {"timeout": 7}
