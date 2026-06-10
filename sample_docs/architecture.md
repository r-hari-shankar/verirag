# VeriRAG Architecture

VeriRAG is a self-correcting, agentic retrieval-augmented generation (RAG)
system implemented as a LangGraph state machine. Unlike a classic RAG
pipeline — retrieve, stuff, generate — every stage of VeriRAG is gated by an
LLM judgment, and weak results trigger corrective action instead of flowing
silently into the answer.

## Routing

An LLM router classifies each incoming question into one of three routes:
`vectorstore` for questions answerable from the indexed documents,
`web_search` for questions that need fresh or external information, and
`direct` for small talk that needs no retrieval at all. Routing keeps
latency and cost proportional to what the question actually requires.

## Corrective retrieval loop

After vector search (ChromaDB with local ONNX MiniLM embeddings), each
retrieved chunk is graded individually for relevance to the question. If no
chunk survives grading, the agent rewrites the query — resolving vague
references and expanding synonyms — and retries retrieval. The rewrite loop
is capped at MAX_REWRITES = 2 attempts. When the budget is exhausted and the
store still yields nothing relevant, the agent falls back to keyless
DuckDuckGo web search, which feeds the same generate node.

## Groundedness gate

The generator must answer using only the supplied context and cite sources
inline. Its draft then passes through two graders: a hallucination grader
that verifies every claim against the retrieved context, and an answer
grader that checks the draft actually addresses the original question. A
failed groundedness check triggers at most MAX_REGENS = 1 regeneration
against the same context; a grounded-but-unhelpful answer re-enters the
query rewrite loop if budget remains.

## State and observability

All decisions — route, retries, regeneration attempts, web fallback — live
in typed graph state. Every node appends structured trace events to an
additive `trace` channel, which the API streams to clients over
server-sent events. The frontend renders these events as a live view of
the agent's reasoning.
