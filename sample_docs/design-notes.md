# Design Notes

## Why bounded loops

Termination is guaranteed because every loop carries a budget in state:
`retries` for query rewrites and `regen_attempts` for regenerations. Agents
that self-correct without budgets can oscillate forever between graders that
disagree; carrying the budget in graph state makes the policy explicit,
testable, and visible in traces.

## Why grade chunks individually

Grading every chunk individually lets the graph measure retrieval quality
directly (e.g. "1/4 relevant") instead of guessing from the final answer.
It also means partial retrieval failure degrades gracefully: the generator
receives only the chunks that passed, not the noise.

## Why dependency injection

The graph builder takes its LLM, retriever, and web-search function as
injected dependencies. Production wires in a real chat model and ChromaDB;
tests wire in a scripted fake LLM and stub retrievers. Every branch of the
graph — happy path, rewrite loop, web fallback, hallucination regeneration,
honest refusal — is covered by deterministic unit tests that run in
milliseconds with no API key.

## Why local embeddings

Ingestion and search use ChromaDB's built-in ONNX MiniLM embedding function,
which runs locally on CPU. The retrieval half of the system therefore works
with zero API cost and no vendor coupling; only generation and grading need
an LLM key, and the provider is auto-detected from the environment
(Anthropic, Groq, or OpenAI) through a single init_chat_model call.

## Honest refusal

If both the vector store and web search come up empty, the generator does
not guess: it states that no supporting material was found. A wrong answer
with confident tone is the worst outcome for a research assistant.
