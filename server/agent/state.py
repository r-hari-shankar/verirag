"""Shared state that flows through the LangGraph workflow.

Every node receives the current state and returns a partial update.
`trace` uses an additive reducer so each node can append observability
events without clobbering earlier entries.
"""

import operator
from typing import Annotated, TypedDict


class RetrievedDoc(TypedDict):
    content: str
    source: str
    score: float | None


class TraceEvent(TypedDict):
    node: str
    summary: str
    detail: dict


class AgentState(TypedDict, total=False):
    # The (possibly rewritten) question currently being worked on.
    question: str
    # The user's original phrasing, kept for final answer generation.
    original_question: str
    # Router decision: "vectorstore" | "web_search" | "direct".
    route: str
    documents: list[RetrievedDoc]
    generation: str
    # Number of query-rewrite cycles consumed so far.
    retries: int
    # Number of regeneration attempts after a failed groundedness check.
    regen_attempts: int
    web_fallback_used: bool
    # Self-check verdicts from grade_generation, read by conditional edges.
    grounded: bool
    useful: bool
    citations: list[dict]
    trace: Annotated[list[TraceEvent], operator.add]
