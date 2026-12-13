"""Regression: events-mode streaming must not crash the caller.

`use_legacy_attributes=False` emits choice events after the stream is
consumed. The builder used to pass the exhausted generator into
`emit_choice_events`, which reads `.candidates`. That raised
AttributeError out of the user's `for`/`async for` and left the span open.
"""

import asyncio
from unittest.mock import MagicMock

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from opentelemetry.instrumentation.google_generativeai import (
    _abuild_from_streaming_response,
    _build_from_streaming_response,
)
from opentelemetry.instrumentation.google_generativeai.config import Config


class _Part:
    text = "hello"
    inline_data = None
    function_call = None
    function_response = None
    file_data = None
    executable_code = None
    code_execution_result = None


class _Content:
    parts = [_Part()]
    role = "model"


class _Candidate:
    content = _Content()
    finish_reason = "STOP"


class _Chunk:
    def __init__(self, text):
        self.text = text
        self.candidates = [_Candidate()]
        self.usage_metadata = None


def _chunk_stream():
    yield _Chunk("hello")
    yield _Chunk(" world")


async def _async_chunk_stream():
    for chunk in _chunk_stream():
        yield chunk


@pytest.fixture
def span_exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter, provider.get_tracer(__name__)


@pytest.fixture
def events_mode():
    previous = Config.use_legacy_attributes
    Config.use_legacy_attributes = False
    try:
        yield
    finally:
        Config.use_legacy_attributes = previous


def test_sync_streaming_events_mode_yields_chunks_and_ends_span(span_exporter, events_mode):
    exporter, tracer = span_exporter
    event_logger = MagicMock()
    span = tracer.start_span("generate_content")
    source = _chunk_stream()

    chunks = list(
        _build_from_streaming_response(span, source, "gemini-2.5-flash", event_logger, None)
    )

    assert [chunk.text for chunk in chunks] == ["hello", " world"]
    finished = exporter.get_finished_spans()
    assert len(finished) == 1
    assert finished[0].name == "generate_content"
    assert event_logger.emit.called
    choice = event_logger.emit.call_args[0][0]
    assert choice.event_name == "gen_ai.choice"


def test_async_streaming_events_mode_yields_chunks_and_ends_span(span_exporter, events_mode):
    exporter, tracer = span_exporter
    event_logger = MagicMock()
    span = tracer.start_span("generate_content")

    async def consume():
        received = []
        async for chunk in _abuild_from_streaming_response(
            span, _async_chunk_stream(), "gemini-2.5-flash", event_logger, None
        ):
            received.append(chunk.text)
        return received

    assert asyncio.run(consume()) == ["hello", " world"]
    finished = exporter.get_finished_spans()
    assert len(finished) == 1
    assert event_logger.emit.called
    choice = event_logger.emit.call_args[0][0]
    assert choice.event_name == "gen_ai.choice"
