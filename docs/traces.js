// Recorded agent traces for demo mode. Each trace mirrors the exact SSE
// event format emitted by POST /api/chat/stream on the real backend.
const DEMO_TRACES = [
  {
    question: "What retry budgets does VeriRAG use in its correction loops?",
    events: [
      { type: "trace", event: { node: "route_question", summary: "Routed to vectorstore", detail: { route: "vectorstore", reason: "Question is about the indexed VeriRAG design docs." } } },
      { type: "trace", event: { node: "retrieve", summary: "Retrieved 4 chunks from vector store", detail: { sources: ["architecture.md", "architecture.md", "design-notes.md", "readme.md"] } } },
      { type: "trace", event: { node: "grade_documents", summary: "3/4 chunks judged relevant", detail: { kept_sources: ["architecture.md", "architecture.md", "design-notes.md"] } } },
      { type: "trace", event: { node: "generate", summary: "Drafted answer from 3 context blocks", detail: {} } },
      { type: "trace", event: { node: "grade_generation", summary: "Self-check: grounded and useful", detail: { grounded: true, useful: true } } },
      { type: "final",
        answer: "VeriRAG bounds both self-correction loops with explicit budgets stored in graph state: the query-rewrite loop allows at most 2 rewrites (MAX_REWRITES) before falling back to web search [1], and the regeneration loop allows 1 retry (MAX_REGENS) when the hallucination grader rejects a draft [2]. Once both budgets are exhausted the agent returns its best grounded answer or an honest refusal rather than looping forever [3].",
        citations: [
          { id: 1, source: "architecture.md", snippet: "The rewrite loop is capped at MAX_REWRITES = 2 attempts…" },
          { id: 2, source: "architecture.md", snippet: "A failed groundedness check triggers at most MAX_REGENS = 1 regeneration…" },
          { id: 3, source: "design-notes.md", snippet: "Termination is guaranteed because every loop carries a budget in state…" },
        ] },
    ],
  },
  {
    question: "How does the agent recover when retrieval returns junk?",
    events: [
      { type: "trace", event: { node: "route_question", summary: "Routed to vectorstore", detail: { route: "vectorstore", reason: "Likely covered by the indexed documents." } } },
      { type: "trace", event: { node: "retrieve", summary: "Retrieved 4 chunks from vector store", detail: { query: "recover retrieval junk" } } },
      { type: "trace", event: { node: "grade_documents", summary: "0/4 chunks judged relevant", detail: { kept_sources: [] } } },
      { type: "trace", event: { node: "rewrite_query", summary: "Rewrote query and retrying retrieval", detail: { from: "How does the agent recover when retrieval returns junk?", to: "corrective RAG query rewriting irrelevant retrieval recovery", attempt: 1 } } },
      { type: "trace", event: { node: "retrieve", summary: "Retrieved 4 chunks from vector store", detail: { query: "corrective RAG query rewriting irrelevant retrieval recovery" } } },
      { type: "trace", event: { node: "grade_documents", summary: "4/4 chunks judged relevant", detail: { kept_sources: ["architecture.md", "design-notes.md"] } } },
      { type: "trace", event: { node: "generate", summary: "Drafted answer from 4 context blocks", detail: {} } },
      { type: "trace", event: { node: "grade_generation", summary: "Self-check: grounded and useful", detail: { grounded: true, useful: true } } },
      { type: "final",
        answer: "When the document grader rejects every retrieved chunk, the agent doesn't answer from bad context — it enters the corrective loop: an LLM rewrites the query to resolve vague references and add synonyms, then retrieval runs again [1]. You can see that happen in this very trace: the first retrieval scored 0/4 relevant, the rewritten query then scored 4/4 [2]. If rewrites are exhausted, the agent falls back to keyless web search before generating [3].",
        citations: [
          { id: 1, source: "architecture.md", snippet: "rewrite_query resolves vague references and expands synonyms before re-retrieval…" },
          { id: 2, source: "design-notes.md", snippet: "Grading every chunk individually lets the graph measure retrieval quality…" },
          { id: 3, source: "architecture.md", snippet: "DuckDuckGo fallback requires no API key and feeds the same generate node…" },
        ] },
    ],
  },
  {
    question: "What's the latest stable release of LangGraph?",
    events: [
      { type: "trace", event: { node: "route_question", summary: "Routed to web_search", detail: { route: "web_search", reason: "Needs fresh, real-time information not in the indexed docs." } } },
      { type: "trace", event: { node: "web_search", summary: "Web search returned 4 results", detail: { query: "latest stable release LangGraph" } } },
      { type: "trace", event: { node: "generate", summary: "Drafted answer from 4 context blocks", detail: {} } },
      { type: "trace", event: { node: "grade_generation", summary: "Self-check: grounded and useful", detail: { grounded: true, useful: true } } },
      { type: "final",
        answer: "The router classified this as a question needing fresh information, so it skipped the vector store entirely and went straight to web search [1]. In a live deployment the answer here would cite current DuckDuckGo results; this demo replays a recorded trace, so check langchain-ai/langgraph on GitHub for the actual latest release [2].",
        citations: [
          { id: 1, source: "https://github.com/langchain-ai/langgraph/releases", snippet: "Releases · langchain-ai/langgraph…" },
          { id: 2, source: "https://pypi.org/project/langgraph/", snippet: "langgraph · PyPI…" },
        ] },
    ],
  },
  {
    question: "Hey! What can you do?",
    events: [
      { type: "trace", event: { node: "route_question", summary: "Routed to direct", detail: { route: "direct", reason: "Small talk — no retrieval needed." } } },
      { type: "trace", event: { node: "generate_direct", summary: "Answered directly without retrieval", detail: {} } },
      { type: "final",
        answer: "Hi! I'm a self-correcting research assistant. Upload PDFs or notes and I'll answer questions about them with citations — grading my own retrievals and double-checking my answers against the evidence before you see them. Notice how this greeting skipped retrieval entirely: the router sent it straight to a direct reply.",
        citations: [] },
    ],
  },
];
