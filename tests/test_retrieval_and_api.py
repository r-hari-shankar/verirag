"""Tests for chunking, the BM25 fallback store, and the FastAPI surface."""

import conftest  # noqa: F401  (sets sys.path)
import pytest

from server.retrieval import BM25Store, chunk_text


def test_chunk_text_splits_and_tags_source():
    text = "Paragraph one about embeddings.\n\n" + ("Filler sentence. " * 200)
    chunks = chunk_text(text, source="notes.md")
    assert len(chunks) > 1
    assert all(c["source"] == "notes.md" for c in chunks)
    assert all(len(c["content"]) <= 1000 for c in chunks)


def test_bm25_store_ranks_lexical_matches():
    store = BM25Store()
    store.add(chunk_text("LangGraph builds stateful agent workflows as graphs.", "a.md"))
    store.add(chunk_text("Bananas are rich in potassium and easy to peel.", "b.md"))
    results = store.search("how do agent workflows work in LangGraph?")
    assert results, "expected at least one hit"
    assert results[0]["source"] == "a.md"
    assert store.count() == 2
    assert store.sources() == ["a.md", "b.md"]


@pytest.fixture()
def client(monkeypatch, tmp_path):
    # Ensure no real provider gets configured, then build a fresh app.
    # chdir to an empty dir so a developer's local .env is not picked up.
    monkeypatch.chdir(tmp_path)
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(key, raising=False)
    import importlib

    import server.config
    import server.main
    importlib.reload(server.config)
    module = importlib.reload(server.main)
    from fastapi.testclient import TestClient

    return TestClient(module.app)


def test_health_reports_missing_llm(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["llm"] is None


def test_ingest_text_then_stats(client):
    r = client.post("/api/ingest/text",
                    json={"text": "VeriRAG is a self-correcting RAG agent.",
                          "source": "readme.md"})
    assert r.status_code == 200
    assert r.json()["chunks_added"] >= 1
    stats = client.get("/api/stats").json()
    assert "readme.md" in stats["sources"]


def test_chat_without_llm_returns_503(client):
    r = client.post("/api/chat", json={"question": "hello"})
    assert r.status_code == 503
    assert "API key" in r.json()["detail"]
