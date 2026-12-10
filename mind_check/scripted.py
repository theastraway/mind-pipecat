"""A scripted Pipecat LLM service: decides tool calls with fixed rules, so the check costs nothing.

It is a real ``pipecat.services.llm_service.LLMService``. Pipecat's own function
calling runs the tools and the assistant aggregator feeds the results back, so
everything between the model and MIND is the production path.
"""

from __future__ import annotations

import uuid
from typing import Any

from pipecat.frames.frames import (
    Frame,
    FunctionCallFromLLM,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings

from mind_pipecat.memory import CONTEXT_HEADER, RECALL_HEADER

from . import rules


def _turn(messages: list[Any]) -> tuple[str, list[dict[str, Any]]]:
    """(text of every system/developer message, tool results after the last user message)."""
    system, idx = "", -1
    plain = [m for m in messages if isinstance(m, dict) and not isinstance(m, LLMSpecificMessage)]
    for i, m in enumerate(plain):
        if m.get("role") in ("system", "developer") and isinstance(m.get("content"), str):
            system += m["content"] + "\n"
        elif m.get("role") == "user":
            idx = i
    return system, [m for m in plain[idx + 1:] if m.get("role") == "tool"]


class ScriptedLLMService(LLMService):
    """role "writer": call remember_fact once, then confirm.
    role "reader": call recall once, then answer with the color found next to the marker.

    It records what the model saw: ``saw_context`` (session-start MIND context)
    and ``recall_text`` (the per-turn recall message), plus every tool result.
    """

    def __init__(self, role: str, *, marker: str, color: str | None = None, **kwargs: Any) -> None:
        kwargs.setdefault("settings", LLMSettings(
            model=f"scripted-{role}", system_instruction=None, temperature=None, max_tokens=None,
            top_p=None, top_k=None, frequency_penalty=None, presence_penalty=None, seed=None,
            filter_incomplete_user_turns=None, user_turn_completion_config=None,
        ))
        super().__init__(**kwargs)
        self.role, self.marker, self.color = role, marker, color
        self.saw_context = False
        self.recall_text = ""
        self.tool_results: list[dict[str, str]] = []
        self.calls: list[dict[str, Any]] = []
        self.final = ""

    def decide(self, context: LLMContext) -> tuple[str, Any]:
        system, tools = _turn(context.get_messages())
        self.saw_context = self.saw_context or CONTEXT_HEADER in system
        if RECALL_HEADER in system:
            self.recall_text = system[system.find(RECALL_HEADER):]
        if tools:
            self.tool_results = [{"tool_call_id": t.get("tool_call_id", ""), "content": str(t.get("content", ""))}
                                 for t in tools]
        if self.role == "writer":
            if not tools:
                return "remember_fact", {
                    "title": rules.memory_title(self.marker),
                    "fact": rules.memory_content(self.marker, self.color or ""),
                }
            return "text", "Saved. I'll remember that."
        if not tools:
            return "recall", {"question": f"favorite color for marker {self.marker}"}
        color = rules.find_color_near_marker("\n".join(t["content"] for t in self.tool_results), self.marker)
        if color:
            return "text", f"The favorite color for marker {self.marker} is {color}."
        return "text", "I don't remember that."

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return
        await self.push_frame(LLMFullResponseStartFrame())
        kind, payload = self.decide(frame.context)
        if kind == "text":
            self.final = payload
            await self.push_frame(LLMTextFrame(payload))
        else:
            self.calls.append({"tool": kind, "args": payload})
            await self.run_function_calls([FunctionCallFromLLM(
                function_name=kind,
                tool_call_id=f"call_{uuid.uuid4().hex[:12]}",
                arguments=payload,
                context=frame.context,
            )])
        await self.push_frame(LLMFullResponseEndFrame())
