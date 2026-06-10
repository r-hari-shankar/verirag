"""Document ingestion and retrieval.

Primary store: ChromaDB with FastEmbed (local ONNX MiniLM embeddings —
no API key, no GPU). If those native dependencies are unavailable on the
host, falls back transparently to an in-memory BM25 index so the agent
stays fully functional.
"""

import io
import logging
import re
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .agent.state import RetrievedDoc

logger = logging.getLogger(__name__)

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 4


def extract_text(filename: str, payload: bytes) -> str:
    """Extract plain text from an uploaded file (PDF, md, txt)."""
    if filename.lower().endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(payload))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return payload.decode("utf-8", errors="replace")


def chunk_text(text: str, source: str) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [
        {"id": str(uuid.uuid4()), "content": chunk, "source": source}
        for chunk in splitter.split_text(text)
        if chunk.strip()
    ]


class ChromaStore:
    """Vector store backed by ChromaDB + FastEmbed ONNX embeddings."""

    def __init__(self, persist_dir: str | None = None):
        import chromadb
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        self._client = (chromadb.PersistentClient(path=persist_dir)
                        if persist_dir else chromadb.EphemeralClient())
        self._embed = ONNXMiniLM_L6_V2()
        self._collection = self._client.get_or_create_collection(
            "documents", embedding_function=self._embed)

    def add(self, chunks: list[dict]) -> None:
        if not chunks:
            return
        self._collection.add(
            ids=[c["id"] for c in chunks],
            documents=[c["content"] for c in chunks],
            metadatas=[{"source": c["source"]} for c in chunks],
        )

    def search(self, query: str, k: int = TOP_K) -> list[RetrievedDoc]:
        if self._collection.count() == 0:
            return []
        result = self._collection.query(query_texts=[query], n_results=min(k, self._collection.count()))
        docs: list[RetrievedDoc] = []
        for content, meta, dist in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0]):
            docs.append({"content": content, "source": meta["source"],
                         "score": round(1.0 - dist / 2.0, 3)})
        return docs

    def sources(self) -> list[str]:
        metas = self._collection.get(include=["metadatas"])["metadatas"] or []
        return sorted({m["source"] for m in metas})

    def count(self) -> int:
        return self._collection.count()


class BM25Store:
    """Dependency-light fallback: lexical BM25 over in-memory chunks."""

    def __init__(self):
        self._chunks: list[dict] = []
        self._index = None

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def add(self, chunks: list[dict]) -> None:
        from rank_bm25 import BM25Okapi

        self._chunks.extend(chunks)
        if self._chunks:
            self._index = BM25Okapi([self._tokenize(c["content"]) for c in self._chunks])

    def search(self, query: str, k: int = TOP_K) -> list[RetrievedDoc]:
        if not self._index:
            return []
        scores = self._index.get_scores(self._tokenize(query))
        ranked = sorted(zip(scores, self._chunks), key=lambda p: p[0], reverse=True)[:k]
        hits = [{"content": c["content"], "source": c["source"], "score": round(float(s), 3)}
                for s, c in ranked if s > 0]
        if hits:
            return hits
        # On tiny corpora BM25 IDF can be zero for every term (e.g. a term in
        # 1 of 2 docs), flattening all scores; rank by raw token overlap instead.
        query_tokens = set(self._tokenize(query))
        overlap = [(len(query_tokens & set(self._tokenize(c["content"]))), c)
                   for c in self._chunks]
        overlap.sort(key=lambda p: p[0], reverse=True)
        return [{"content": c["content"], "source": c["source"], "score": float(n)}
                for n, c in overlap[:k] if n > 0]

    def sources(self) -> list[str]:
        return sorted({c["source"] for c in self._chunks})

    def count(self) -> int:
        return len(self._chunks)


def create_store(persist_dir: str | None = None):
    try:
        store = ChromaStore(persist_dir)
        logger.info("Using ChromaDB + FastEmbed vector store")
        return store
    except Exception as exc:  # pragma: no cover - host-dependent
        logger.warning("Chroma unavailable (%s); falling back to BM25", exc)
        return BM25Store()
