# VeriRAG 🔎 — Self-Correcting Agentic RAG Assistant

[![CI](https://github.com/r-hari-shankar/verirag/actions/workflows/ci.yml/badge.svg)](https://github.com/r-hari-shankar/verirag/actions/workflows/ci.yml)
**Live demo:** https://r-hari-shankar.github.io/verirag/

VeriRAG is a research assistant that **checks its own work**. Instead of the
classic retrieve → stuff → generate pipeline, every stage is an LLM-gated
decision in a **LangGraph state machine**: questions are routed, retrieved
chunks are graded, weak queries are rewritten, the web is searched as a
fallback, and every draft answer must pass a hallucination check before the
user sees it.

Built with **LangGraph · LangChain · ChromaDB · FastAPI**, with a static
frontend that visualizes the agent's trace in real time.

## The agent graph

```mermaid
flowchart TD
    Q([question]) --> R{Router}
    R -- vectorstore --> RET[Retrieve<br/>ChromaDB + ONNX MiniLM]
    R -- web_search --> WS[Web search<br/>DuckDuckGo, keyless]
    R -- direct --> D[Direct answer] --> E([END])
    RET --> G{Grade each chunk}
    G -- "relevant docs" --> GEN[Generate<br/>cited answer]
    G -- "all irrelevant<br/>(≤2 rewrites)" --> RW[Rewrite query] --> RET
    G -- "rewrites exhausted" --> WS
    WS --> GEN
    GEN --> SC{Self-check:<br/>grounded? useful?}
    SC -- "not grounded (≤1 retry)" --> GEN
    SC -- "not useful" --> RW
    SC -- "✓ grounded + useful" --> E
```

Both correction loops carry explicit budgets in graph state
(`MAX_REWRITES = 2`, `MAX_REGENS = 1`), so the agent **always terminates**
with either a grounded, cited answer or an honest refusal.

## What makes it interesting

| Decision | Why |
|---|---|
| **Dependency-injected graph** | The graph builder takes the LLM, retriever, and web search as injected functions ([server/agent/nodes.py](server/agent/nodes.py)). Tests wire in a scripted fake LLM and assert on the *exact path* the agent takes — every branch is covered in milliseconds, no API key. |
| **Local, zero-cost retrieval** | Embeddings run locally (ChromaDB's ONNX MiniLM), so ingestion + search cost nothing and need no key. An in-memory BM25 store kicks in automatically if native wheels are unavailable. |
| **Provider-agnostic LLM** | One `init_chat_model` call; the provider (Anthropic / Groq / OpenAI) is auto-detected from whichever env key exists. |
| **Observable by design** | Every node appends structured trace events to an additive state channel; the API streams them over SSE and the frontend renders the agent's reasoning live. |
| **Lenient JSON grading** | Grader prompts demand strict JSON, parsed leniently (`parse_json_loose`) with fail-open defaults — robust across providers and small models without provider-specific structured-output APIs. |
| **Honest refusal** | If both the vector store and web search come up empty, the agent says so instead of guessing. |

## Run it locally

```bash
git clone https://github.com/r-hari-shankar/verirag && cd verirag
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt

# set ONE key (Groq is free: console.groq.com)
export GROQ_API_KEY=...        # or ANTHROPIC_API_KEY / OPENAI_API_KEY

.venv/bin/uvicorn server.main:app --port 8000
```

Then open the [live frontend](https://r-hari-shankar.github.io/verirag/),
switch to **Live backend**, and point it at `http://localhost:8000` — or use
the API directly:

```bash
# index the sample docs
curl -X POST localhost:8000/api/ingest -F "file=@sample_docs/architecture.md"

# ask a question and watch the agent trace
curl -X POST localhost:8000/api/chat -H 'Content-Type: application/json' \
     -d '{"question": "How does VeriRAG avoid infinite correction loops?"}' | jq
```

### Docker / Render

```bash
docker build -t verirag . && docker run -p 8000:8000 -e GROQ_API_KEY=... verirag
```

Or deploy the included [render.yaml](render.yaml) blueprint on Render's free
tier — set one API key env var and you have a public backend.

## Tests

```bash
.venv/bin/pytest tests/ -v
```

12 deterministic tests cover the happy path, the query-rewrite loop, web
fallback after exhausted rewrites, hallucination-triggered regeneration,
honest refusal on empty evidence, lenient JSON parsing, chunking, BM25
fallback ranking, and the API surface — all with a scripted fake LLM
([tests/conftest.py](tests/conftest.py)), so CI needs no secrets.

## Project layout

```
server/
  agent/
    state.py      # typed graph state (additive trace channel, loop budgets)
    prompts.py    # router / grader / rewriter / generator prompts
    nodes.py      # node implementations, dependency-injected
    graph.py      # LangGraph topology + conditional-edge policies
  retrieval.py    # ingestion, chunking, ChromaDB + BM25 fallback stores
  websearch.py    # keyless DuckDuckGo fallback
  config.py       # provider auto-detection
  main.py         # FastAPI app (REST + SSE streaming)
docs/             # static frontend (GitHub Pages): landing + live trace demo
tests/            # scripted-LLM behavioural tests
```

## Architecture notes

- **Why LangGraph over a chain?** The control flow is cyclic (rewrite and
  regenerate loops) and conditional (router, grading verdicts). That's a
  state machine, not a pipeline — LangGraph makes the topology explicit,
  bounded, and unit-testable.
- **Why grade chunks individually?** It turns retrieval quality into a
  measurable signal ("1/4 relevant") that drives control flow, instead of
  letting noise flow silently into generation.
- **Why budgets in state?** Self-correcting agents without explicit budgets
  can oscillate between disagreeing graders. Carrying `retries` and
  `regen_attempts` in typed state makes termination provable and testable.

## License

MIT
