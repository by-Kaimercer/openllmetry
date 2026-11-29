from types import SimpleNamespace

import pytest
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes
from opentelemetry.trace.status import StatusCode
from pinecone import Pinecone


def get_inference_api(inference):
    return getattr(inference, "inference_api", None) or inference._Inference__inference_api


def set_inference_response(inference, method, response):
    api = get_inference_api(inference)
    setattr(api, method, lambda **kwargs: response)


def test_pinecone_embed_creates_genai_span(traces_exporter):
    response = SimpleNamespace(
        model="multilingual-e5-large",
        data=[SimpleNamespace(values=[0.1, 0.2, 0.3])],
        usage=SimpleNamespace(total_tokens=6),
    )
    pc = Pinecone(api_key="test-key")
    set_inference_response(pc.inference, "embed", response)

    result = pc.inference.embed("multilingual-e5-large", inputs=["A test document"])

    assert result.data[0].values == [0.1, 0.2, 0.3]
    spans = traces_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "pinecone.inference.embed"
    assert (
        span.attributes[gen_ai_attributes.GEN_AI_OPERATION_NAME]
        == gen_ai_attributes.GenAiOperationNameValues.EMBEDDINGS.value
    )
    assert span.attributes[gen_ai_attributes.GEN_AI_PROVIDER_NAME] == "pinecone"
    assert span.attributes[gen_ai_attributes.GEN_AI_REQUEST_MODEL] == "multilingual-e5-large"
    assert span.attributes[gen_ai_attributes.GEN_AI_RESPONSE_MODEL] == "multilingual-e5-large"
    assert span.attributes[gen_ai_attributes.GEN_AI_USAGE_INPUT_TOKENS] == 6


def test_pinecone_rerank_creates_genai_span(traces_exporter):
    response = SimpleNamespace(
        model="bge-reranker-v2-m3",
        data=[SimpleNamespace(index=1, score=0.9, document=SimpleNamespace(text="Relevant"))],
        usage=SimpleNamespace(rerank_units=1),
    )
    pc = Pinecone(api_key="test-key")
    set_inference_response(pc.inference, "rerank", response)

    result = pc.inference.rerank(
        model="bge-reranker-v2-m3",
        query="Find the relevant document",
        documents=["Irrelevant", "Relevant"],
        top_n=1,
    )

    assert result.data[0].index == 1
    spans = traces_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "pinecone.inference.rerank"
    assert span.attributes[gen_ai_attributes.GEN_AI_OPERATION_NAME] == "rerank"
    assert span.attributes[gen_ai_attributes.GEN_AI_PROVIDER_NAME] == "pinecone"
    assert span.attributes[gen_ai_attributes.GEN_AI_REQUEST_MODEL] == "bge-reranker-v2-m3"
    assert span.attributes[gen_ai_attributes.GEN_AI_RESPONSE_MODEL] == "bge-reranker-v2-m3"


def test_pinecone_inference_error_sets_span_status(traces_exporter):
    pc = Pinecone(api_key="test-key")
    api = get_inference_api(pc.inference)

    def fail(**kwargs):
        raise ValueError("Inference unavailable")

    api.embed = fail

    with pytest.raises(ValueError, match="Inference unavailable"):
        pc.inference.embed(model="multilingual-e5-large", inputs=["A test document"])

    spans = traces_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "pinecone.inference.embed"
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "ValueError"
