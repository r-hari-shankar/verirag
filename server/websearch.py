"""Keyless web search fallback via DuckDuckGo (ddgs).

Failures degrade to an empty result list — the graph treats that as
"no context found" and answers honestly instead of crashing.
"""

import logging

from .agent.state import RetrievedDoc

logger = logging.getLogger(__name__)


def search_web(query: str, max_results: int = 4) -> list[RetrievedDoc]:
    try:
        from ddgs import DDGS

        with DDGS() as ddgs:
            hits = list(ddgs.text(query, max_results=max_results))
        return [
            {"content": h.get("body", ""), "source": h.get("href", "web"), "score": None}
            for h in hits if h.get("body")
        ]
    except Exception as exc:
        logger.warning("Web search failed: %s", exc)
        return []
