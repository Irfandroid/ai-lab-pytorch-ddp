"""A scripted chat model that satisfies LangChain/LangGraph's interface.

Tests use it to drive real graphs without a network call. Production swaps in
any chat model; the graph does not change.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


def _as_text(messages: list[BaseMessage]) -> str:
    return "\n".join(str(message.content) for message in messages)


class ScriptedChatModel(BaseChatModel):
    """Plays a list of turns. A turn is {"content": ...} or {"tool": ..., "args": ...}."""

    script: list[dict[str, Any]] = Field(default_factory=list)
    index: int = 0
    seen: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):  # same object keeps the script index
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        transcript = _as_text(messages)
        self.seen.append(transcript)
        if any(isinstance(m, HumanMessage) for m in messages):
            pass
        step = self.script[min(self.index, len(self.script) - 1)] if self.script else {"content": "ok"}
        self.index += 1
        if "tool" in step:
            message = AIMessage(
                content="",
                tool_calls=[{"name": step["tool"], "args": step.get("args", {}),
                             "id": f"call_{self.index}", "type": "tool_call"}],
            )
        else:
            content = step.get("content", "")
            message = AIMessage(content=json.dumps(content) if isinstance(content, dict) else content)
        return ChatResult(generations=[ChatGeneration(message=message)])


def system_prompt(messages: list[BaseMessage]) -> str:
    return next((str(m.content) for m in messages if isinstance(m, SystemMessage)), "")
