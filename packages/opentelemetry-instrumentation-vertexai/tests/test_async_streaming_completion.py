"""Regression: async streaming must record the accumulated completion text.

The sync builder passes the concatenated chunk text to
``handle_streaming_response``. The async builder passed the exhausted async
generator instead, so ``gen_ai.completion.0.content`` was the generator's
``str()`` (``<async_generator object ...>``) and choice events were dropped.
"""

from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)

from opentelemetry.instrumentation.vertexai import (
    _abuild_from_streaming_response,
    _build_from_streaming_response,
)

_COMPLETION = f"{GenAIAttributes.GEN_AI_COMPLETION}.0.content"


def _chunks():
    yield SimpleNamespace(text="Hello ", usage_metadata=None)
    yield SimpleNamespace(text="world", usage_metadata=None)


async def _async_chunks():
    for chunk in _chunks():
        yield chunk


@pytest.fixture
def finished_spans():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer(__name__)

    def _start(name):
        return tracer.start_span(name), exporter

    return _start


def test_sync_streaming_records_accumulated_completion(finished_spans):
    span, exporter = finished_spans("sync")
    chunks = list(_build_from_streaming_response(span, None, _chunks(), "gemini-2.5-flash"))
    assert [chunk.text for chunk in chunks] == ["Hello ", "world"]
    (finished,) = exporter.get_finished_spans()
    assert finished.attributes[_COMPLETION] == "Hello world"


async def test_async_streaming_records_accumulated_completion(finished_spans):
    span, exporter = finished_spans("async")
    received = []
    async for chunk in _abuild_from_streaming_response(span, None, _async_chunks(), "gemini-2.5-flash"):
        received.append(chunk.text)
    assert received == ["Hello ", "world"]
    (finished,) = exporter.get_finished_spans()
    assert finished.attributes[_COMPLETION] == "Hello world"
    assert "async_generator" not in finished.attributes[_COMPLETION]
