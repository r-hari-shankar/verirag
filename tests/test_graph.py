"""Behavioural tests for the LangGraph workflow using scripted LLM replies."""

from conftest import ScriptedLLM, make_docs

from server.agent import NodeDeps, build_graph
from server.agent.nodes import parse_json_loose


def run_graph(responses, retriever=None, web=None):
    llm = ScriptedLLM(responses=list(responses))
    deps = NodeDeps(
        llm=llm,
        retriever=retriever or (lambda q: make_docs(2)),
        web_search=web or (lambda q: make_docs(1, prefix="web")),
        index_summary=lambda: "test documents",
    )
    return build_graph(deps).invoke({"question": "What is VeriRAG?"})


def trace_nodes(result):
    return [e["node"] for e in result["trace"]]


def test_direct_route_skips_retrieval():
    result = run_graph([
        '{"route": "direct", "reason": "greeting"}',
        "Hi there! Upload a document to get started.",
    ])
    assert result["route"] == "direct"
    assert result["generation"].startswith("Hi there")
    assert trace_nodes(result) == ["route_question", "generate_direct"]


def test_happy_path_through_vectorstore():
    result = run_graph([
        '{"route": "vectorstore", "reason": "covered by docs"}',
        '{"relevant": true}',   # doc grader x2
        '{"relevant": true}',
        "VeriRAG is a self-correcting RAG agent [1].",
        '{"grounded": true}',
        '{"useful": true}',
    ])
    assert result["generation"].startswith("VeriRAG is")
    assert len(result["citations"]) == 2
    assert result["web_fallback_used"] is False
    assert trace_nodes(result) == [
        "route_question", "retrieve", "grade_documents", "generate", "grade_generation"]


def test_irrelevant_docs_trigger_query_rewrite():
    result = run_graph([
        '{"route": "vectorstore"}',
        '{"relevant": false}',  # round 1: both chunks rejected
        '{"relevant": false}',
        '{"rewritten": "VeriRAG architecture overview"}',
        '{"relevant": true}',   # round 2: both accepted
        '{"relevant": true}',
        "It is an agentic RAG system [1].",
        '{"grounded": true}',
        '{"useful": true}',
    ])
    nodes = trace_nodes(result)
    assert nodes.count("rewrite_query") == 1
    assert nodes.count("retrieve") == 2
    assert result["retries"] == 1
    # Final answer must be generated for the ORIGINAL question.
    assert result["original_question"] == "What is VeriRAG?"


def test_web_fallback_after_rewrites_exhausted():
    result = run_graph([
        '{"route": "vectorstore"}',
        # 3 retrieval rounds x 2 chunks, all rejected
        '{"relevant": false}', '{"relevant": false}',
        '{"rewritten": "attempt two"}',
        '{"relevant": false}', '{"relevant": false}',
        '{"rewritten": "attempt three"}',
        '{"relevant": false}', '{"relevant": false}',
        "Based on the web, VeriRAG is ... [1]",
        '{"grounded": true}',
        '{"useful": true}',
    ])
    assert result["web_fallback_used"] is True
    assert "web_search" in trace_nodes(result)
    assert result["citations"][0]["source"] == "web-0.md"


def test_hallucination_triggers_bounded_regeneration():
    result = run_graph([
        '{"route": "vectorstore"}',
        '{"relevant": true}', '{"relevant": true}',
        "A made-up answer.",
        '{"grounded": false}',          # self-check rejects draft 1
        "A grounded answer [1].",       # regeneration
        '{"grounded": true}',
        '{"useful": true}',
    ])
    nodes = trace_nodes(result)
    assert nodes.count("generate") == 2
    assert result["generation"] == "A grounded answer [1]."
    assert result["regen_attempts"] == 1


def test_empty_retrieval_and_empty_web_gives_honest_refusal():
    result = run_graph(
        [
            '{"route": "vectorstore"}',
            '{"rewritten": "retry one"}',
            '{"rewritten": "retry two"}',
            '{"useful": true}',
        ],
        retriever=lambda q: [],
        web=lambda q: [],
    )
    assert "won't guess" in result["generation"]
    assert result["citations"] == []


def test_parse_json_loose_handles_fences_and_prose():
    assert parse_json_loose('Sure! ```json\n{"route": "direct"}\n```')["route"] == "direct"
    assert parse_json_loose('{"relevant": false} trailing words') == {"relevant": False}
    assert parse_json_loose("no json here") == {}
