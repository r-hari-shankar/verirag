"""Prompt templates for every node in the workflow.

All grader prompts demand a single strict JSON object. Lenient JSON
extraction in nodes.py keeps this portable across providers (and across
fake models in tests) without depending on provider-specific
structured-output APIs.
"""

ROUTER_PROMPT = """You are a query router for a document research assistant.

The assistant has a vector store containing the user's uploaded documents
on these topics:
{index_summary}

Classify the question into exactly one route:
- "vectorstore": the question is likely answerable from the indexed documents.
- "web_search": the question needs fresh, real-time, or external public information.
- "direct": small talk, greetings, or general knowledge that needs no retrieval.

Question: {question}

Respond with ONLY a JSON object: {{"route": "<vectorstore|web_search|direct>", "reason": "<one short sentence>"}}"""

DOC_GRADER_PROMPT = """You are grading whether a retrieved document chunk is relevant to a question.

Question: {question}

Document chunk:
---
{document}
---

A chunk is relevant if it contains keywords or semantic meaning that helps answer the question.
Respond with ONLY a JSON object: {{"relevant": true/false}}"""

REWRITER_PROMPT = """You are a query rewriter. The previous search for the question below \
returned irrelevant documents. Rewrite it into a better search query: \
resolve vague references, add likely synonyms, and focus on the underlying intent.

Original question: {question}

Respond with ONLY a JSON object: {{"rewritten": "<improved query>"}}"""

GENERATOR_PROMPT = """You are a precise research assistant. Answer the question using ONLY \
the provided context. Cite sources inline as [1], [2] matching the numbered context blocks. \
If the context is insufficient, say what is missing instead of guessing.

Context:
{context}

Question: {question}

Answer:"""

DIRECT_PROMPT = """You are a friendly research assistant for a document Q&A system. \
Answer the question conversationally and briefly. If the user seems to want information \
from documents, suggest they upload documents first.

Question: {question}

Answer:"""

HALLUCINATION_GRADER_PROMPT = """You are grading whether an answer is grounded in the provided context.

Context:
---
{context}
---

Answer:
---
{generation}
---

The answer is grounded if every factual claim it makes is supported by the context.
Respond with ONLY a JSON object: {{"grounded": true/false}}"""

ANSWER_GRADER_PROMPT = """You are grading whether an answer actually addresses the question.

Question: {question}

Answer:
---
{generation}
---

Respond with ONLY a JSON object: {{"useful": true/false}}"""
