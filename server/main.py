"""FastAPI app exposing the agentic RAG workflow.

Endpoints:
  GET  /api/health        — liveness + which LLM (if any) is configured
  GET  /api/stats         — indexed chunk count and sources
  POST /api/ingest        — upload a PDF/markdown/text file
  POST /api/ingest/text   — index raw pasted text
  POST /api/chat          — run the agent, return answer + full trace
  POST /api/chat/stream   — same, but streams trace events over SSE
"""

import json
import logging
import os

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .agent import NodeDeps, build_graph
from .config import create_llm, settings
from .retrieval import TOP_K, chunk_text, create_store, extract_text
from .websearch import search_web

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="VeriRAG", version="1.0.0",
              description="Self-correcting agentic RAG assistant (LangGraph + LangChain)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
    allow_methods=["*"],
    allow_headers=["*"],
)

store = create_store(os.getenv("CHROMA_DIR") or None)
llm = create_llm()


def _index_summary() -> str:
    sources = store.sources()
    return "; ".join(sources) if sources else "(no documents indexed yet)"


graph = build_graph(NodeDeps(
    llm=llm,
    retriever=lambda q: store.search(q, k=TOP_K),
    web_search=search_web,
    index_summary=_index_summary,
)) if llm else None


class ChatRequest(BaseModel):
    question: str


class TextIngestRequest(BaseModel):
    text: str
    source: str = "pasted-text"


def _require_llm():
    if graph is None:
        raise HTTPException(
            status_code=503,
            detail="No LLM API key configured. Set ANTHROPIC_API_KEY, "
                   "GROQ_API_KEY, or OPENAI_API_KEY and restart.",
        )


@app.get("/api/health")
def health():
    detected = settings.detect_model()
    return {
        "status": "ok",
        "llm": f"{detected[0]}:{detected[1]}" if detected else None,
        "store": type(store).__name__,
    }


@app.get("/api/stats")
def stats():
    return {"chunks": store.count(), "sources": store.sources()}


@app.post("/api/ingest")
async def ingest(file: UploadFile):
    payload = await file.read()
    if len(payload) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large (max 10 MB)")
    text = extract_text(file.filename or "upload", payload)
    chunks = chunk_text(text, source=file.filename or "upload")
    if not chunks:
        raise HTTPException(status_code=422, detail="No extractable text found")
    store.add(chunks)
    return {"source": file.filename, "chunks_added": len(chunks), "total_chunks": store.count()}


@app.post("/api/ingest/text")
def ingest_text(req: TextIngestRequest):
    chunks = chunk_text(req.text, source=req.source)
    if not chunks:
        raise HTTPException(status_code=422, detail="No extractable text found")
    store.add(chunks)
    return {"source": req.source, "chunks_added": len(chunks), "total_chunks": store.count()}


@app.post("/api/chat")
def chat(req: ChatRequest):
    _require_llm()
    result = graph.invoke({"question": req.question})
    return {
        "answer": result.get("generation", ""),
        "citations": result.get("citations", []),
        "trace": result.get("trace", []),
        "route": result.get("route"),
        "web_fallback_used": result.get("web_fallback_used", False),
    }


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    """Stream each node's trace events as they happen (SSE)."""
    _require_llm()

    def event_source():
        final: dict = {}
        for update in graph.stream({"question": req.question}, stream_mode="updates"):
            for node, payload in update.items():
                final.update({k: v for k, v in payload.items() if k != "trace"})
                for event in payload.get("trace", []):
                    yield f"data: {json.dumps({'type': 'trace', 'event': event})}\n\n"
        done = {
            "type": "final",
            "answer": final.get("generation", ""),
            "citations": final.get("citations", []),
        }
        yield f"data: {json.dumps(done)}\n\n"

    return StreamingResponse(event_source(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})
