"""LangGraph workflow assembly.

Topology (a CRAG-style self-correcting RAG agent):

                      ┌──────────────────┐
                      │  route_question  │
                      └────────┬─────────┘
            direct ┌───────────┼────────────┐ web_search
                   ▼           ▼ vectorstore▼
          generate_direct   retrieve ◄──┐  web_search
                   │           │        │      │
                   │           ▼        │      │
                   │     grade_documents│      │
                   │           │        │      │
                   │   relevant│  none &│none & retries
                   │           │  retries left  exhausted
                   │           │        │      │
                   │           ▼   rewrite_query
                   │        generate ◄─────────┘
                   │           │ ▲
                   │           ▼ │ not grounded (bounded retry)
                   │     grade_generation
                   │           │ grounded+useful / budget exhausted
                   ▼           ▼
                  END         END
"""

from langgraph.graph import END, StateGraph

from .nodes import MAX_REGENS, MAX_REWRITES, NodeDeps, make_nodes
from .state import AgentState


def decide_after_grading(state: AgentState) -> str:
    if state.get("documents"):
        return "generate"
    if state.get("retries", 0) < MAX_REWRITES:
        return "rewrite_query"
    if not state.get("web_fallback_used"):
        return "web_search"
    return "generate"


def decide_after_generation(state: AgentState) -> str:
    if not state.get("grounded", True) and state.get("regen_attempts", 0) <= MAX_REGENS:
        return "generate"  # regenerate against the same context
    if state.get("grounded", True) and not state.get("useful", True) \
            and state.get("retries", 0) < MAX_REWRITES:
        return "rewrite_query"  # the context itself was probably wrong
    return "end"


def build_graph(deps: NodeDeps):
    nodes = make_nodes(deps)
    graph = StateGraph(AgentState)
    for name, fn in nodes.items():
        graph.add_node(name, fn)

    graph.set_entry_point("route_question")
    graph.add_conditional_edges(
        "route_question",
        lambda state: state["route"],
        {"vectorstore": "retrieve", "web_search": "web_search", "direct": "generate_direct"},
    )
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents",
        decide_after_grading,
        {"generate": "generate", "rewrite_query": "rewrite_query", "web_search": "web_search"},
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("web_search", "generate")
    graph.add_edge("generate", "grade_generation")
    graph.add_conditional_edges(
        "grade_generation",
        decide_after_generation,
        {"generate": "generate", "rewrite_query": "rewrite_query", "end": END},
    )
    graph.add_edge("generate_direct", END)
    return graph.compile()
