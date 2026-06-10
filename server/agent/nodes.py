"""Node implementations for the self-correcting RAG workflow.

Nodes are plain functions closed over their dependencies (LLM, retriever,
web search) via NodeDeps, which keeps the graph fully testable with fake
models and stub retrievers — no network or API key required in tests.
"""

import json
import re
from dataclasses import dataclass
from typing import Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage

from . import prompts
from .state import AgentState, RetrievedDoc

MAX_REWRITES = 2
MAX_REGENS = 1


@dataclass
class NodeDeps:
    llm: BaseChatModel
    retriever: Callable[[str], list[RetrievedDoc]]
    web_search: Callable[[str], list[RetrievedDoc]]
    index_summary: Callable[[], str]


def parse_json_loose(text: str) -> dict:
    """Extract the first JSON object from an LLM reply.

    Providers (and especially smaller models) often wrap JSON in prose or
    code fences; this keeps grading robust without provider-specific
    structured-output bindings.
    """
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def _ask(llm: BaseChatModel, prompt: str) -> str:
    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content if isinstance(response.content, str) else str(response.content)


def _format_context(documents: list[RetrievedDoc]) -> str:
    return "\n\n".join(
        f"[{i + 1}] (source: {doc['source']})\n{doc['content']}"
        for i, doc in enumerate(documents)
    )


def make_nodes(deps: NodeDeps) -> dict[str, Callable[[AgentState], dict]]:
    """Build all node functions bound to the given dependencies."""

    def route_question(state: AgentState) -> dict:
        question = state["question"]
        reply = _ask(deps.llm, prompts.ROUTER_PROMPT.format(
            question=question, index_summary=deps.index_summary()))
        parsed = parse_json_loose(reply)
        route = parsed.get("route", "vectorstore")
        if route not in ("vectorstore", "web_search", "direct"):
            route = "vectorstore"
        return {
            "route": route,
            "original_question": question,
            "retries": 0,
            "regen_attempts": 0,
            "web_fallback_used": False,
            "trace": [{
                "node": "route_question",
                "summary": f"Routed to {route}",
                "detail": {"route": route, "reason": parsed.get("reason", "")},
            }],
        }

    def retrieve(state: AgentState) -> dict:
        docs = deps.retriever(state["question"])
        return {
            "documents": docs,
            "trace": [{
                "node": "retrieve",
                "summary": f"Retrieved {len(docs)} chunks from vector store",
                "detail": {
                    "query": state["question"],
                    "sources": [d["source"] for d in docs],
                },
            }],
        }

    def grade_documents(state: AgentState) -> dict:
        relevant: list[RetrievedDoc] = []
        for doc in state.get("documents", []):
            reply = _ask(deps.llm, prompts.DOC_GRADER_PROMPT.format(
                question=state["question"], document=doc["content"][:2000]))
            # Fail open: an unparseable grade keeps the document rather
            # than silently starving the generator of context.
            if parse_json_loose(reply).get("relevant", True):
                relevant.append(doc)
        total = len(state.get("documents", []))
        return {
            "documents": relevant,
            "trace": [{
                "node": "grade_documents",
                "summary": f"{len(relevant)}/{total} chunks judged relevant",
                "detail": {"kept_sources": [d["source"] for d in relevant]},
            }],
        }

    def rewrite_query(state: AgentState) -> dict:
        reply = _ask(deps.llm, prompts.REWRITER_PROMPT.format(question=state["question"]))
        rewritten = parse_json_loose(reply).get("rewritten") or state["question"]
        return {
            "question": rewritten,
            "retries": state.get("retries", 0) + 1,
            "trace": [{
                "node": "rewrite_query",
                "summary": "Rewrote query and retrying retrieval",
                "detail": {"from": state["question"], "to": rewritten,
                           "attempt": state.get("retries", 0) + 1},
            }],
        }

    def web_search(state: AgentState) -> dict:
        docs = deps.web_search(state["question"])
        return {
            "documents": docs,
            "web_fallback_used": True,
            "trace": [{
                "node": "web_search",
                "summary": f"Web search returned {len(docs)} results",
                "detail": {"query": state["question"],
                           "sources": [d["source"] for d in docs]},
            }],
        }

    def generate(state: AgentState) -> dict:
        docs = state.get("documents", [])
        question = state.get("original_question") or state["question"]
        if docs:
            answer = _ask(deps.llm, prompts.GENERATOR_PROMPT.format(
                context=_format_context(docs), question=question))
        else:
            answer = ("I couldn't find supporting material for that question in the "
                      "indexed documents or on the web, so I won't guess.")
        citations = [{"id": i + 1, "source": d["source"],
                      "snippet": d["content"][:200]} for i, d in enumerate(docs)]
        return {
            "generation": answer,
            "citations": citations,
            "trace": [{
                "node": "generate",
                "summary": f"Drafted answer from {len(docs)} context blocks",
                "detail": {"citations": [c["source"] for c in citations]},
            }],
        }

    def generate_direct(state: AgentState) -> dict:
        answer = _ask(deps.llm, prompts.DIRECT_PROMPT.format(question=state["question"]))
        return {
            "generation": answer,
            "citations": [],
            "documents": [],
            "trace": [{
                "node": "generate_direct",
                "summary": "Answered directly without retrieval",
                "detail": {},
            }],
        }

    def grade_generation(state: AgentState) -> dict:
        """Self-check: groundedness against context, then usefulness."""
        docs = state.get("documents", [])
        generation = state.get("generation", "")
        grounded = True
        if docs:
            reply = _ask(deps.llm, prompts.HALLUCINATION_GRADER_PROMPT.format(
                context=_format_context(docs), generation=generation))
            grounded = bool(parse_json_loose(reply).get("grounded", True))
        useful = True
        if grounded:
            question = state.get("original_question") or state["question"]
            reply = _ask(deps.llm, prompts.ANSWER_GRADER_PROMPT.format(
                question=question, generation=generation))
            useful = bool(parse_json_loose(reply).get("useful", True))
        verdict = ("grounded and useful" if grounded and useful
                   else "not grounded in context" if not grounded
                   else "does not address the question")
        update: dict = {
            "trace": [{
                "node": "grade_generation",
                "summary": f"Self-check: {verdict}",
                "detail": {"grounded": grounded, "useful": useful},
            }],
        }
        if not grounded:
            update["regen_attempts"] = state.get("regen_attempts", 0) + 1
        update["grounded"] = grounded
        update["useful"] = useful
        return update

    return {
        "route_question": route_question,
        "retrieve": retrieve,
        "grade_documents": grade_documents,
        "rewrite_query": rewrite_query,
        "web_search": web_search,
        "generate": generate,
        "generate_direct": generate_direct,
        "grade_generation": grade_generation,
    }
