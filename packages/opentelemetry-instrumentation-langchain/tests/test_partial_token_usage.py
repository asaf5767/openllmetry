"""Regression: partial llm_output token_usage must not abandon the LLM span.

on_llm_end added prompt and completion counts even when a field was missing,
then compared the result with `>`. A usage dict that only has total_tokens, or
only one side of the count, raised TypeError inside @dont_throw. The span was
left open and language-model suppression stayed attached for the rest of the
context.
"""

from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from langchain_core.outputs import Generation, LLMResult
from opentelemetry import context as context_api
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import (
    SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY,
    SpanAttributes,
)

from opentelemetry.instrumentation.langchain.callback_handler import (
    TraceloopCallbackHandler,
)


@pytest.fixture
def handler():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    token_histogram = MagicMock()
    callback = TraceloopCallbackHandler(
        tracer=provider.get_tracer(__name__),
        duration_histogram=MagicMock(),
        token_histogram=token_histogram,
    )
    return callback, exporter, token_histogram


@pytest.fixture(autouse=True)
def restore_otel_context():
    restore_token = context_api.attach(context_api.get_current())
    yield
    context_api.detach(restore_token)


def _finish(handler, token_usage):
    run_id = uuid4()
    handler.on_llm_start({"name": "FakeLLM"}, ["hello"], run_id=run_id)
    handler.on_llm_end(
        LLMResult(
            generations=[[Generation(text="hi")]],
            llm_output={"token_usage": token_usage},
        ),
        run_id=run_id,
    )
    return run_id


def test_total_tokens_only_ends_span_and_clears_suppression(handler):
    callback, exporter, token_histogram = handler
    _finish(callback, {"total_tokens": 42})

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS] == 42
    assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS not in spans[0].attributes
    assert GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS not in spans[0].attributes
    token_histogram.record.assert_not_called()
    assert context_api.get_value(SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY) is not True
    assert callback.spans == {}


def test_input_tokens_only_ends_span_and_records_input(handler):
    callback, exporter, token_histogram = handler
    _finish(callback, {"input_tokens": 10})

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 10
    assert GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS not in spans[0].attributes
    assert SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS not in spans[0].attributes
    token_histogram.record.assert_called_once()
    assert token_histogram.record.call_args.args[0] == 10
    assert context_api.get_value(SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY) is not True
    assert callback.spans == {}


def test_prompt_and_completion_without_total_still_sum(handler):
    callback, exporter, token_histogram = handler
    _finish(callback, {"prompt_tokens": 3, "completion_tokens": 4})

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 3
    assert spans[0].attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 4
    assert spans[0].attributes[SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS] == 7
    assert token_histogram.record.call_count == 2
    assert context_api.get_value(SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY) is not True
