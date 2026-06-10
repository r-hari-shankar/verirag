"""Test fixtures: a scripted fake LLM and stub retrievers.

The graph's control flow (routing, corrective loops, fallbacks) is fully
deterministic given the LLM's replies, so scripting those replies lets us
assert on the exact path taken — no API key, no network.
"""

import sys
from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class ScriptedLLM(BaseChatModel):
    """Returns queued responses in order; fails loudly if over-consumed."""

    responses: list[str]
    _calls: list[str] = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if not self.responses:
            raise AssertionError(
                f"ScriptedLLM exhausted after {len(self._calls)} calls; "
                f"last prompt was: {messages[-1].content[:200]}")
        self._calls.append(str(messages[-1].content))
        reply = self.responses.pop(0)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])


def make_docs(n: int, prefix: str = "doc") -> list[dict]:
    return [{"content": f"{prefix} content {i}", "source": f"{prefix}-{i}.md", "score": 0.9}
            for i in range(n)]
